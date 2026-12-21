//! Batched k-NN using PackedV4 filtering for unit vectors on a cube-map grid.
//!
//! This module is an internal performance component. The only consumer in this crate is the
//! directed live-dedup backend, so we keep the implementation focused on that use-case.

mod scratch;
mod telemetry;

use super::CubeMapGrid;
use crate::packed_layout::PackedSlotLayout;
use crate::policy::PackedNeighborPolicy;

pub(crate) use scratch::PackedKnnCellScratch;
pub(crate) use scratch::{PreparedPackedGroup, PreparedPackedGroupStatus};
pub(crate) use telemetry::PackedKnnTelemetry;

#[derive(Debug, Clone, Copy)]
pub(crate) struct PackedGroupInput<'a> {
    cell: usize,
    query_bin: u8,
    query_slot_start: u32,
    query_count: usize,
    #[cfg_attr(not(debug_assertions), allow(dead_code))]
    query_local_start: u32,
    layout: PackedSlotLayout<'a>,
}

impl<'a> PackedGroupInput<'a> {
    #[inline]
    pub(crate) fn new(
        cell: usize,
        query_bin: u8,
        query_slot_start: u32,
        query_count: usize,
        query_local_start: u32,
        layout: PackedSlotLayout<'a>,
    ) -> Self {
        Self {
            cell,
            query_bin,
            query_slot_start,
            query_count,
            query_local_start,
            layout,
        }
    }

    #[inline]
    pub(crate) fn cell(self) -> usize {
        self.cell
    }

    #[inline]
    pub(crate) fn query_bin(self) -> u8 {
        self.query_bin
    }

    #[inline]
    pub(crate) fn query_count(self) -> usize {
        self.query_count
    }

    #[inline]
    pub(crate) fn query_slot_start(self) -> u32 {
        self.query_slot_start
    }

    #[inline]
    #[cfg(debug_assertions)]
    pub(crate) fn query_slots(self) -> core::ops::Range<u32> {
        self.query_slot_start..self.query_slot_start + self.query_count as u32
    }

    #[inline]
    #[cfg_attr(not(debug_assertions), allow(dead_code))]
    pub(crate) fn query_local(self, query_index: usize) -> u32 {
        self.query_local_start + query_index as u32
    }

    #[inline]
    pub(crate) fn layout(self) -> PackedSlotLayout<'a> {
        self.layout
    }

    #[cfg(debug_assertions)]
    pub(crate) fn debug_assert_matches_grid(self, grid: &CubeMapGrid) {
        // Regression check: cell-major bin construction guarantees complete
        // cells with contiguous, layout-matched slots and locals.
        let start = grid.cell_offsets()[self.cell] as usize;
        let end = grid.cell_offsets()[self.cell + 1] as usize;
        debug_assert_eq!(
            self.query_count,
            end - start,
            "directed packed group must cover the full center cell"
        );
        debug_assert!(
            self.query_slots()
                .enumerate()
                .all(|(offset, slot)| slot as usize == start + offset),
            "directed packed group queries must be the center cell in slot order"
        );
        debug_assert!(
            (0..self.query_count)
                .all(|offset| self.query_local(offset) == self.query_local_start + offset as u32),
            "directed packed group locals must be contiguous in slot order"
        );
        debug_assert!(
            self.query_slots().enumerate().all(|(offset, slot)| {
                let (bin, local) = self.layout.bin_local(slot);
                bin == self.query_bin && local == self.query_local(offset)
            }),
            "directed packed group (slot -> bin,local) mapping must match query inputs"
        );
    }

    #[cfg(not(debug_assertions))]
    #[inline]
    pub(crate) fn debug_assert_matches_grid(self, _grid: &CubeMapGrid) {}
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackedStage {
    Chunk0,
    Tail,
}

#[derive(Debug, Clone, Copy)]
struct PackedChunk {
    n: usize,
    first_dist_sq: f32,
    unseen_bound: f32,
    keys_start: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PackedNeighborBatchSource {
    Chunk0,
    Tail,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct PackedNeighborBatch {
    pub(crate) n: usize,
    pub(crate) first_dist_sq: f32,
    pub(crate) unseen_bound: f32,
    pub(crate) source: PackedNeighborBatchSource,
    keys_start: usize,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum PackedNeighborFrontier {
    ExactBatch(PackedNeighborBatch),
    UnknownButBounded { dist_sq_lower_bound: f32 },
    Exhausted,
}

#[derive(Debug, Clone)]
enum CachedFrontier {
    ExactBatch(PackedNeighborBatch),
    UnknownButBounded { dist_sq_lower_bound: f32 },
    Exhausted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PackedQueryStage {
    Chunk0,
    Tail,
    Exhausted,
}

pub(crate) struct PackedQuery<'a, 'p, 'g> {
    prepared: &'a mut PreparedPackedGroup<'p, 'g>,
    telemetry: &'a mut PackedKnnTelemetry,
    query_index: usize,
    policy: PackedNeighborPolicy,
    stage: PackedQueryStage,
    cached_frontier: Option<CachedFrontier>,
    tail_used: bool,
    safe_exhausted: bool,
    #[cfg(feature = "telemetry")]
    exact_batches_emitted_in_stage: usize,
}

impl<'a, 'p, 'g> PackedQuery<'a, 'p, 'g> {
    pub(crate) fn new(
        prepared: &'a mut PreparedPackedGroup<'p, 'g>,
        telemetry: &'a mut PackedKnnTelemetry,
        query_index: usize,
        policy: PackedNeighborPolicy,
    ) -> Self {
        Self {
            prepared,
            telemetry,
            query_index,
            policy,
            stage: PackedQueryStage::Chunk0,
            cached_frontier: None,
            tail_used: false,
            safe_exhausted: false,
            #[cfg(feature = "telemetry")]
            exact_batches_emitted_in_stage: 0,
        }
    }

    /// Borrow the exact keys retained in packed scratch for the cached frontier.
    pub(crate) fn exact_keys(&self) -> &[u64] {
        let CachedFrontier::ExactBatch(batch) = self
            .cached_frontier
            .as_ref()
            .expect("exact keys require a cached packed frontier")
        else {
            panic!("exact keys require an exact packed frontier");
        };
        let stage = match batch.source {
            PackedNeighborBatchSource::Chunk0 => PackedStage::Chunk0,
            PackedNeighborBatchSource::Tail => PackedStage::Tail,
        };
        self.prepared
            .current_keys(self.query_index, stage, batch.keys_start, batch.n)
    }

    /// Return the current packed frontier.
    ///
    /// Exact keys remain in packed scratch and can be borrowed with
    /// [`Self::exact_keys`] until [`Self::advance_frontier`] is called.
    pub(crate) fn frontier(&mut self) -> PackedNeighborFrontier {
        if let Some(cached) = &self.cached_frontier {
            match cached {
                CachedFrontier::ExactBatch(batch) => {
                    return PackedNeighborFrontier::ExactBatch(*batch);
                }
                CachedFrontier::UnknownButBounded {
                    dist_sq_lower_bound,
                } => {
                    return PackedNeighborFrontier::UnknownButBounded {
                        dist_sq_lower_bound: *dist_sq_lower_bound,
                    };
                }
                CachedFrontier::Exhausted => {
                    return PackedNeighborFrontier::Exhausted;
                }
            }
        }

        let (stage, source, k) = match self.stage {
            PackedQueryStage::Chunk0 => (
                PackedStage::Chunk0,
                PackedNeighborBatchSource::Chunk0,
                self.policy.chunk0_size(),
            ),
            PackedQueryStage::Tail => (
                PackedStage::Tail,
                PackedNeighborBatchSource::Tail,
                self.policy.chunk_size(),
            ),
            PackedQueryStage::Exhausted => {
                self.cached_frontier = Some(CachedFrontier::Exhausted);
                return PackedNeighborFrontier::Exhausted;
            }
        };

        if let Some(chunk) = self.prepared.next_chunk(self.query_index, stage, k) {
            let batch = PackedNeighborBatch {
                n: chunk.n,
                first_dist_sq: chunk.first_dist_sq,
                unseen_bound: chunk.unseen_bound,
                source,
                keys_start: chunk.keys_start,
            };
            #[cfg(feature = "telemetry")]
            {
                let first = self.exact_batches_emitted_in_stage == 0;
                self.telemetry
                    .record_exact_batch_emitted(source, first, chunk.n);
                self.exact_batches_emitted_in_stage += 1;
            }
            self.cached_frontier = Some(CachedFrontier::ExactBatch(batch));
            return PackedNeighborFrontier::ExactBatch(batch);
        }

        let dist_sq_lower_bound = if self.stage == PackedQueryStage::Chunk0
            && self.prepared.tail_possible(self.query_index)
        {
            self.prepared.tail_upper_bound(self.query_index)
        } else {
            self.prepared.resume_security(self.query_index)
        };
        self.cached_frontier = Some(CachedFrontier::UnknownButBounded {
            dist_sq_lower_bound,
        });
        PackedNeighborFrontier::UnknownButBounded {
            dist_sq_lower_bound,
        }
    }

    /// All keys emitted by the stage ending at the cached bounded frontier.
    /// Read before advancing: tail materialization reuses this allocation.
    pub(crate) fn completed_keys(&self) -> &[u64] {
        assert!(matches!(
            self.cached_frontier,
            Some(CachedFrontier::UnknownButBounded { .. })
        ));
        let stage = match self.stage {
            PackedQueryStage::Chunk0 => PackedStage::Chunk0,
            PackedQueryStage::Tail => PackedStage::Tail,
            PackedQueryStage::Exhausted => unreachable!(),
        };
        self.prepared.completed_keys(self.query_index, stage)
    }

    /// Consume the cached frontier. Any exact-key borrow must end before this call.
    pub(crate) fn advance_frontier(&mut self, grid: &CubeMapGrid) {
        let cached = self.cached_frontier.take();
        match cached {
            Some(CachedFrontier::ExactBatch(_)) => {}
            Some(CachedFrontier::UnknownButBounded { .. }) => self.advance_stage(grid),
            Some(CachedFrontier::Exhausted) | None => {}
        }
    }

    fn advance_stage(&mut self, grid: &CubeMapGrid) {
        if self.stage == PackedQueryStage::Chunk0 && self.prepared.tail_possible(self.query_index) {
            self.prepared
                .ensure_tail_directed_for(self.query_index, grid, self.telemetry);
            self.stage = PackedQueryStage::Tail;
            self.tail_used = true;
            #[cfg(feature = "telemetry")]
            {
                self.exact_batches_emitted_in_stage = 0;
            }
            return;
        }

        self.safe_exhausted = true;
        self.stage = PackedQueryStage::Exhausted;
    }

    #[inline]
    pub(crate) fn tail_used(&self) -> bool {
        self.tail_used
    }

    #[inline]
    pub(crate) fn safe_exhausted(&self) -> bool {
        self.safe_exhausted
    }

    #[inline]
    pub(crate) fn is_exhausted(&self) -> bool {
        self.stage == PackedQueryStage::Exhausted
    }
}
