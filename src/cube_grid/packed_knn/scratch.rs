//! Packed-kNN scratch + implementation.

mod emit;
mod helpers;
mod prepare;
#[cfg(test)]
mod tests;

use super::super::CubeMapGrid;
use super::{PackedChunk, PackedGroupInput, PackedKnnTelemetry, PackedStage};

// Hard cap on total candidates in a 3x3 neighborhood to avoid pathological allocations.
const MAX_CANDIDATES_HARD: usize = 65_536;
// Bound aggregate per-group work and retained key storage, not just the 3x3
// candidate population. Over-budget groups use the resumable shell fallback.
const MAX_AGGREGATE_CANDIDATE_WORK: usize = 1 << 20;

/// Reusable scratch buffers for packed per-cell group queries.
pub(crate) struct PackedKnnCellScratch {
    cell_ranges: Vec<PackedCellRange>,
    next_group_gen: u32,
    /// Per-query key storage: chunk-zero keys during preparation/initial emission,
    /// then reused for a lazily requested tail after chunk zero is exhausted.
    query_keys: Vec<Vec<u64>>,
    chunk0_pos: Vec<usize>,
    tail_pos: Vec<usize>,
    tail_possible: Vec<bool>,
    tail_ready_gen: Vec<u32>,
    center_tail_counts: Vec<usize>,
    security_thresholds: Vec<f32>,
    thresholds: Vec<f32>,
    /// Per-query completeness floor of the packed center coverage: the squared chord
    /// below which the packed stages have NOT certified completeness. Equals
    /// `security_thresholds[qi]` on the normal full-cell scan; lowered to the
    /// dense band bound (`r² < security`) for band-pruned dense queries,
    /// where the shell takeover covers everything below it.
    center_bound: Vec<f32>,
    /// Whether query `qi` took the dense band path (center covered only to
    /// `center_bound[qi]`, with the takeover handling the rest).
    band_mode: Vec<bool>,
    /// Reusable scratch for the dense band's gathered candidate slots.
    band_scratch: Vec<u32>,
    hi_budget: usize,
    hi_min_queries: usize,
}

#[derive(Debug, Clone, Copy)]
struct PackedCellRange {
    soa_start: usize,
    soa_end: usize,
}

pub(crate) struct PreparedPackedGroup<'a, 'g> {
    scratch: &'a mut PackedKnnCellScratch,
    group: PackedGroupInput<'g>,
    group_gen: u32,
    tail_built_any: bool,
}

pub(crate) enum PreparedPackedGroupStatus<'a, 'g> {
    Ready(PreparedPackedGroup<'a, 'g>),
    SlowPath,
}

impl<'a, 'g> PreparedPackedGroup<'a, 'g> {
    #[inline]
    #[cfg(test)]
    pub(crate) fn security(&self, qi: usize) -> f32 {
        self.scratch.security(qi)
    }

    #[inline]
    pub(super) fn next_chunk(
        &mut self,
        qi: usize,
        stage: PackedStage,
        k: usize,
    ) -> Option<PackedChunk> {
        self.scratch.next_chunk(qi, self.group_gen, stage, k)
    }

    #[inline]
    pub(super) fn current_keys(
        &self,
        qi: usize,
        stage: PackedStage,
        start: usize,
        n: usize,
    ) -> &[u64] {
        self.scratch.current_keys(qi, stage, start, n)
    }

    pub(super) fn completed_keys(&self, qi: usize, stage: PackedStage) -> &[u64] {
        let keys = &self.scratch.query_keys[qi];
        let pos = match stage {
            PackedStage::Chunk0 => self.scratch.chunk0_pos[qi],
            PackedStage::Tail => self.scratch.tail_pos[qi],
        };
        assert_eq!(pos, keys.len(), "history requires exhausted packed stage");
        keys
    }

    #[inline]
    pub(super) fn ensure_tail_directed_for(
        &mut self,
        qi: usize,
        grid: &CubeMapGrid,
        telemetry: &mut PackedKnnTelemetry,
    ) {
        self.scratch.ensure_tail_directed_for(
            qi,
            self.group,
            self.group_gen,
            &mut self.tail_built_any,
            grid,
            telemetry,
        );
    }

    #[inline]
    pub(super) fn resume_security(&self, qi: usize) -> f32 {
        self.scratch.resume_security(qi)
    }

    #[inline]
    pub(super) fn tail_possible(&self, qi: usize) -> bool {
        self.scratch.tail_possible(qi)
    }

    #[inline]
    pub(super) fn tail_upper_bound(&self, qi: usize) -> f32 {
        self.scratch.tail_upper_bound(qi)
    }

    #[cfg(feature = "telemetry")]
    pub(crate) fn record_tail_usage(&self, telemetry: &mut PackedKnnTelemetry) {
        let mut unused_center_keys = 0usize;
        let mut unused_chunk0_keys = 0usize;
        for qi in 0..self.group.query_count() {
            if self.scratch.tail_ready_gen.get(qi).copied().unwrap_or(0) != self.group_gen {
                unused_center_keys += self
                    .scratch
                    .center_tail_counts
                    .get(qi)
                    .copied()
                    .unwrap_or(0);
                unused_chunk0_keys += self.scratch.query_keys[qi]
                    .len()
                    .saturating_sub(self.scratch.chunk0_pos[qi]);
            }
        }
        telemetry.add_unused_center_tail_keys(unused_center_keys);
        telemetry.add_unused_chunk0_keys(unused_chunk0_keys);
    }
}

impl PackedKnnCellScratch {
    #[cfg(test)]
    pub(crate) fn new() -> Self {
        Self::new_with_hi_policy(crate::policy::PACKED_HI_BUDGET, usize::MAX)
    }

    pub(crate) fn new_with_hi_policy(hi_budget: usize, hi_min_queries: usize) -> Self {
        Self {
            cell_ranges: Vec::with_capacity(9),
            next_group_gen: 1,
            query_keys: Vec::new(),
            chunk0_pos: Vec::new(),
            tail_pos: Vec::new(),
            tail_possible: Vec::new(),
            tail_ready_gen: Vec::new(),
            center_tail_counts: Vec::new(),
            security_thresholds: Vec::new(),
            thresholds: Vec::new(),
            center_bound: Vec::new(),
            band_mode: Vec::new(),
            band_scratch: Vec::new(),
            hi_budget,
            hi_min_queries,
        }
    }

    pub(crate) fn set_hi_policy(&mut self, hi_budget: usize, hi_min_queries: usize) {
        self.hi_budget = hi_budget;
        self.hi_min_queries = hi_min_queries;
    }

    #[inline]
    #[cfg(test)]
    pub(crate) fn security(&self, qi: usize) -> f32 {
        self.security_thresholds[qi]
    }

    #[inline]
    pub(super) fn resume_security(&self, qi: usize) -> f32 {
        if self.band_mode.get(qi).copied().unwrap_or(false) {
            return self.center_bound[qi];
        }
        self.security_thresholds[qi]
    }

    #[inline]
    pub(super) fn tail_possible(&self, qi: usize) -> bool {
        self.tail_possible.get(qi).copied().unwrap_or(false)
    }

    #[inline]
    pub(super) fn tail_upper_bound(&self, qi: usize) -> f32 {
        self.thresholds[qi]
    }
}
