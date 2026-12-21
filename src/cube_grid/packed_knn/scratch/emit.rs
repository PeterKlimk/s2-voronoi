use super::helpers::{key_to_dist_sq, sort_keys_u64};
use super::*;
use crate::fp;

impl PackedKnnCellScratch {
    // Tail candidates were already partitioned into (hi, tail, unsafe) buckets
    // during `prepare_group_directed`; bin/local decoding lives there, so no
    // layout context is needed here.
    pub(super) fn ensure_tail_directed_for(
        &mut self,
        qi: usize,
        group: PackedGroupInput<'_>,
        group_gen: u32,
        tail_built_any: &mut bool,
        grid: &CubeMapGrid,
        telemetry: &mut PackedKnnTelemetry,
    ) {
        let Some(gen) = self.tail_ready_gen.get(qi).copied() else {
            return;
        };
        if gen == group_gen {
            return;
        }
        telemetry.inc_tail_requested_queries();
        if !*tail_built_any {
            *tail_built_any = true;
            telemetry.inc_tail_builds();
        }
        self.tail_ready_gen[qi] = group_gen;

        // Materialize the directed center-tail suffix only for a query that
        // actually requests it, then append the ring-tail candidates. The
        // prepare pass counted these candidates for telemetry but deliberately
        // avoided retaining the overwhelmingly-unused keys.
        self.tail_pos[qi] = 0;
        debug_assert!(self.tail_possible.get(qi).copied().unwrap_or(false));
        let query_count = group.query_count();
        debug_assert!(qi < query_count);
        let query_slot = group.query_slot_start() + qi as u32;
        let query_slot_usize = query_slot as usize;
        let qx_s = grid.cell_points_x[query_slot_usize];
        let qy_s = grid.cell_points_y[query_slot_usize];
        let qz_s = grid.cell_points_z[query_slot_usize];
        let security_threshold = self.security_thresholds[qi];
        let threshold = self.thresholds[qi];
        debug_assert_eq!(
            self.chunk0_pos[qi],
            self.query_keys[qi].len(),
            "tail materialization requires an exhausted chunk-zero stream"
        );
        let tail_keys = &mut self.query_keys[qi];
        tail_keys.clear();
        let old_len = 0;
        let PackedCellRange {
            soa_start: center_start,
            soa_end: center_end,
        } = self.cell_ranges[0];
        let center_pos = query_slot_usize - center_start;
        let suffix_start = query_slot_usize + 1;
        let xs = &grid.cell_points_x[suffix_start..center_end];
        let ys = &grid.cell_points_y[suffix_start..center_end];
        let zs = &grid.cell_points_z[suffix_start..center_end];
        let full_chunks = xs.len() / 8;
        let (x_chunks, _) = xs.as_chunks::<8>();
        let (y_chunks, _) = ys.as_chunks::<8>();
        let (z_chunks, _) = zs.as_chunks::<8>();
        for chunk in 0..full_chunks {
            let candidates = fp::PointChunk8::from_array_refs(
                &x_chunks[chunk],
                &y_chunks[chunk],
                &z_chunks[chunk],
            );
            let dists = candidates.dist_sqs(qx_s, qy_s, qz_s);
            let mut tail_bits = dists.mask_lt(security_threshold) & !dists.mask_lt(threshold);
            if tail_bits == 0 {
                continue;
            }
            let dists_arr = dists.to_array();
            while tail_bits != 0 {
                let lane = tail_bits.trailing_zeros() as usize;
                let slot_pos = suffix_start + chunk * 8 + lane;
                tail_keys.push(super::helpers::make_dist_key(
                    dists_arr[lane],
                    slot_pos as u32,
                ));
                tail_bits &= tail_bits - 1;
            }
        }
        for i in (full_chunks * 8)..xs.len() {
            let dist_sq = fp::dist_sq3_f32(xs[i], ys[i], zs[i], qx_s, qy_s, qz_s);
            if dist_sq < security_threshold && dist_sq >= threshold {
                tail_keys.push(super::helpers::make_dist_key(
                    dist_sq,
                    (suffix_start + i) as u32,
                ));
            }
        }
        telemetry.add_center_tail_dot_evaluations(center_end - center_start - center_pos - 1);
        let ring_old_len = tail_keys.len();
        let mut ring_dot_evaluations = 0usize;
        for r in &self.cell_ranges[1..] {
            let soa_start = r.soa_start;
            let soa_end = r.soa_end;
            let range_len = soa_end - soa_start;
            ring_dot_evaluations += range_len;
            let xs = &grid.cell_points_x[soa_start..soa_end];
            let ys = &grid.cell_points_y[soa_start..soa_end];
            let zs = &grid.cell_points_z[soa_start..soa_end];

            let full_chunks = range_len / 8;
            let (x_chunks, _) = xs.as_chunks::<8>();
            let (y_chunks, _) = ys.as_chunks::<8>();
            let (z_chunks, _) = zs.as_chunks::<8>();
            for chunk in 0..full_chunks {
                let i = chunk * 8;
                let candidates = fp::PointChunk8::from_array_refs(
                    &x_chunks[chunk],
                    &y_chunks[chunk],
                    &z_chunks[chunk],
                );
                let dists = candidates.dist_sqs(qx_s, qy_s, qz_s);

                let safe_bits = dists.mask_lt(security_threshold);
                let hi_bits = dists.mask_lt(threshold);

                let mut tail_bits = safe_bits & !hi_bits;
                if tail_bits == 0 {
                    continue;
                }

                let dists_arr = dists.to_array();
                while tail_bits != 0 {
                    let lane = tail_bits.trailing_zeros() as usize;
                    let slot = (soa_start + i + lane) as u32;
                    debug_assert_ne!(slot, query_slot);
                    let dist_sq = dists_arr[lane];
                    tail_keys.push(super::helpers::make_dist_key(dist_sq, slot));
                    tail_bits &= tail_bits - 1;
                }
            }

            let rem = range_len % 8;
            if rem != 0 {
                if full_chunks == 0 {
                    for i in 0..range_len {
                        let slot = (soa_start + i) as u32;
                        debug_assert_ne!(slot, query_slot);
                        let dist_sq = fp::dist_sq3_f32(xs[i], ys[i], zs[i], qx_s, qy_s, qz_s);
                        if dist_sq < security_threshold && dist_sq >= threshold {
                            tail_keys.push(super::helpers::make_dist_key(dist_sq, slot));
                        }
                    }
                    continue;
                }

                // Reuse the final eight stored points and mask away the
                // overlapping full-chunk lanes. This preserves suffix order
                // without assembling a padded temporary chunk.
                let i = range_len - 8;
                let candidates = fp::PointChunk8::from_array_refs(
                    xs[i..].try_into().unwrap(),
                    ys[i..].try_into().unwrap(),
                    zs[i..].try_into().unwrap(),
                );
                let dists = candidates.dist_sqs(qx_s, qy_s, qz_s);
                let valid_bits = (0xffu32 << (8 - rem)) & 0xff;
                let mut tail_bits =
                    dists.mask_lt(security_threshold) & !dists.mask_lt(threshold) & valid_bits;
                if tail_bits != 0 {
                    let dists_arr = dists.to_array();
                    while tail_bits != 0 {
                        let lane = tail_bits.trailing_zeros() as usize;
                        let slot = (soa_start + i + lane) as u32;
                        debug_assert_ne!(slot, query_slot);
                        tail_keys.push(super::helpers::make_dist_key(dists_arr[lane], slot));
                        tail_bits &= tail_bits - 1;
                    }
                }
            }
        }
        let added = tail_keys.len() - old_len;
        let ring_added = tail_keys.len() - ring_old_len;
        telemetry.add_ring_tail_rescan(ring_added == 0, ring_dot_evaluations);
        let tail_empty = tail_keys.is_empty();
        let capacity = self.query_keys[..query_count]
            .iter()
            .map(Vec::capacity)
            .sum::<usize>();
        telemetry.observe_key_storage(added, capacity);

        if tail_empty {
            self.tail_possible[qi] = false;
        }
    }

    pub(super) fn current_keys(
        &self,
        qi: usize,
        stage: PackedStage,
        start: usize,
        n: usize,
    ) -> &[u64] {
        let keys = match stage {
            PackedStage::Chunk0 | PackedStage::Tail => &self.query_keys[qi],
        };
        &keys[start..start + n]
    }

    pub(super) fn next_chunk(
        &mut self,
        qi: usize,
        group_gen: u32,
        stage: PackedStage,
        k: usize,
    ) -> Option<PackedChunk> {
        if k == 0 {
            return None;
        }
        let security_threshold = *self.security_thresholds.get(qi)?;
        debug_assert!(qi < self.query_keys.len());
        debug_assert!(qi < self.chunk0_pos.len());
        debug_assert!(qi < self.tail_pos.len());
        debug_assert!(qi < self.tail_possible.len());
        debug_assert!(qi < self.thresholds.len());
        let coverage_bound = if self.band_mode.get(qi).copied().unwrap_or(false) {
            debug_assert!(qi < self.center_bound.len());
            // SAFETY: `band_mode` is populated in lockstep with
            // `center_bound`, so a present true entry proves this index.
            unsafe { *self.center_bound.get_unchecked(qi) }
        } else {
            security_threshold
        };

        let n_target = k;

        match stage {
            PackedStage::Chunk0 => {
                // SAFETY: preparation sizes these per-query arrays together;
                // the successful `security_thresholds` lookup above proves
                // that `qi` belongs to the prepared group.
                let run = emit_run::<true>(
                    unsafe { self.query_keys.get_unchecked_mut(qi) },
                    unsafe { self.chunk0_pos.get_unchecked_mut(qi) },
                    n_target,
                )?;
                let tail_possible = unsafe { *self.tail_possible.get_unchecked(qi) };
                let post_chunk_bound = if tail_possible {
                    unsafe { *self.thresholds.get_unchecked(qi) }
                } else {
                    coverage_bound
                };
                let unseen_bound = if run.has_more {
                    run.last_dist_sq.min(post_chunk_bound)
                } else if tail_possible {
                    post_chunk_bound
                } else {
                    coverage_bound
                };
                Some(PackedChunk {
                    n: run.n,
                    first_dist_sq: run.first_dist_sq,
                    unseen_bound,
                    keys_start: run.keys_start,
                })
            }
            PackedStage::Tail => {
                debug_assert!(
                    self.tail_ready_gen.get(qi).copied().unwrap_or(0) == group_gen,
                    "tail stage requested before ensure_tail"
                );
                // SAFETY: these arrays share the prepared-group sizing
                // invariant established above.
                let run = emit_run::<false>(
                    unsafe { self.query_keys.get_unchecked_mut(qi) },
                    unsafe { self.tail_pos.get_unchecked_mut(qi) },
                    n_target,
                )?;
                let unseen_bound = if run.has_more {
                    run.last_dist_sq.min(coverage_bound)
                } else {
                    coverage_bound
                };
                Some(PackedChunk {
                    n: run.n,
                    first_dist_sq: run.first_dist_sq,
                    unseen_bound,
                    keys_start: run.keys_start,
                })
            }
        }
    }
}

/// One emitted run of `emit_run`; the caller maps `has_more` to its stage's
/// unseen-dist_sq bound (Chunk0 falls through to tail/coverage bounds, Tail to
/// the coverage bound).
struct EmittedRun {
    n: usize,
    first_dist_sq: f32,
    last_dist_sq: f32,
    has_more: bool,
    keys_start: usize,
}

/// The partition→sort→retain→advance sequence shared by the Chunk0
/// (small/large remainder) and Tail paths: take the top `n_target` of
/// `keys[*pos..]`, sort them ascending, retain that exact range for the consumer,
/// and advance the cursor past what was emitted.
///
/// `WHOLE_SORT_SMALL` (the Chunk0 small-remainder path): when the remainder
/// is within 2× of `n_target`, skip the partition and sort it whole. This
/// must scale with `n_target` — k can shrink after the first packed chunk,
/// and partitioning is what keeps small-k asks from sorting large remainders
/// (e.g. k=8). Const-generic with inline visibility so each call site can keep
/// its specialized pre-extraction codegen. See
/// `docs/performance.md#source-pinned-performance-decisions`.
#[inline]
fn emit_run<const WHOLE_SORT_SMALL: bool>(
    keys: &mut [u64],
    pos: &mut usize,
    n_target: usize,
) -> Option<EmittedRun> {
    let total = keys.len();
    let start = *pos;
    if start >= total {
        return None;
    }
    let remaining = &mut keys[start..];

    let n = if WHOLE_SORT_SMALL && n_target >= 8 && (9..=16).contains(&remaining.len()) {
        use crate::generated::sort_nets::{
            sort10_exact, sort11_exact, sort12_exact, sort13_exact, sort14_exact, sort15_exact,
            sort16_exact, sort9_exact,
        };
        // SAFETY: the matched slice length proves every exact network's extent.
        unsafe {
            match remaining.len() {
                9 => sort9_exact(remaining.as_mut_ptr()),
                10 => sort10_exact(remaining.as_mut_ptr()),
                11 => sort11_exact(remaining.as_mut_ptr()),
                12 => sort12_exact(remaining.as_mut_ptr()),
                13 => sort13_exact(remaining.as_mut_ptr()),
                14 => sort14_exact(remaining.as_mut_ptr()),
                15 => sort15_exact(remaining.as_mut_ptr()),
                16 => sort16_exact(remaining.as_mut_ptr()),
                _ => unreachable!(),
            }
        }
        remaining.len().min(n_target)
    } else if WHOLE_SORT_SMALL && remaining.len() <= 2 * n_target {
        sort_keys_u64(remaining);
        remaining.len().min(n_target)
    } else {
        let n = n_target.min(remaining.len());
        if remaining.len() > n {
            remaining.select_nth_unstable(n - 1);
        }
        sort_keys_u64(&mut remaining[..n]);
        n
    };
    let keys_start = start;
    let first_dist_sq = key_to_dist_sq(remaining[0]);
    let last_dist_sq = key_to_dist_sq(remaining[n - 1]);
    *pos = start + n;
    Some(EmittedRun {
        n,
        first_dist_sq,
        last_dist_sq,
        has_more: *pos < total,
        keys_start,
    })
}
