use crate::cube_grid::{
    DirectedNeighborBatch, DirectedNeighborBatchSource, DirectedNeighborFrontier,
    DirectedNeighborStream, NeighborKey,
};

/// Combine the smallest known distance in an exact batch remainder with the bound for
/// everything after that batch. Neither set is allowed to disappear from the
/// termination certificate, regardless of how the batch was produced.
// This sits inside the per-generator frontier loop; outlining it was visible
// in retired-instruction and branch counters.
#[inline(always)]
pub(super) fn complete_exact_bound(batch_remainder_bound: f32, unseen_bound: f32) -> f32 {
    batch_remainder_bound.min(unseen_bound)
}

#[inline(always)]
fn exact_frontier_bound(batch: DirectedNeighborBatch) -> f32 {
    complete_exact_bound(batch.first_dist_sq, batch.unseen_bound)
}

#[inline(always)]
pub(super) fn probe_frontier<'a, 'm, 'p, 'g>(
    stream: &mut DirectedNeighborStream<'a, 'm, 'p, 'g>,
    frontier_keys: &mut Vec<NeighborKey>,
    used_knn: &mut bool,
    knn_stage: &mut crate::telemetry::KnnCellStage,
) -> DirectedNeighborFrontier {
    let takeover_before = stream.is_takeover_stage();
    let frontier = stream.frontier(frontier_keys);
    let frontier_is_takeover = match frontier {
        DirectedNeighborFrontier::ExactBatch(batch) => {
            batch.source == DirectedNeighborBatchSource::ShellExpand
        }
        DirectedNeighborFrontier::UnknownButBounded { .. }
        | DirectedNeighborFrontier::Exhausted => takeover_before,
    };
    if frontier_is_takeover {
        *used_knn = true;
        *knn_stage = crate::telemetry::KnnCellStage::ShellExpand;
    }
    frontier
}

#[inline]
pub(super) fn maybe_terminate_or_advance_frontier<'a, 'm, 'p, 'g>(
    stream: &mut DirectedNeighborStream<'a, 'm, 'p, 'g>,
    frontier_keys: &mut Vec<NeighborKey>,
    builder: &mut crate::knn_clipping::topo2d::Topo2DBuilder,
    attempted_neighbors: &mut super::AttemptedNeighbors,
    counters: &mut super::BuildCounters,
) -> bool {
    let frontier = probe_frontier(
        stream,
        frontier_keys,
        &mut counters.used_knn,
        &mut counters.knn_stage,
    );

    match frontier {
        DirectedNeighborFrontier::ExactBatch(batch) => {
            // Termination before consuming a batch must bound everything
            // unseen: the batch itself plus what lies beyond it.
            let bound = exact_frontier_bound(batch);
            if builder.can_terminate(bound) {
                counters
                    .telemetry_detail
                    .record_packed_batch_usage(batch.source, batch.n, 0);
                #[cfg(test)]
                counters.record_termination_checkpoint(match batch.source {
                    DirectedNeighborBatchSource::ShellExpand => super::TerminationCheckpoint::Shell,
                    DirectedNeighborBatchSource::PackedChunk0
                    | DirectedNeighborBatchSource::PackedTail => {
                        super::TerminationCheckpoint::PackedPreBatch
                    }
                });
                return true;
            }
            false
        }
        DirectedNeighborFrontier::UnknownButBounded {
            dist_sq_lower_bound,
        } => {
            if builder.can_terminate(dist_sq_lower_bound) {
                #[cfg(test)]
                counters
                    .record_termination_checkpoint(super::TerminationCheckpoint::PackedPostBatch);
                true
            } else {
                attempted_neighbors.record_packed_stage(stream);
                stream.advance_frontier();
                false
            }
        }
        DirectedNeighborFrontier::Exhausted => true,
    }
}

#[cfg(test)]
mod tests {
    use super::{complete_exact_bound, exact_frontier_bound};
    use crate::cube_grid::{DirectedNeighborBatch, DirectedNeighborBatchSource};

    #[test]
    fn packed_exact_bounds_keep_the_post_batch_certificate() {
        for source in [
            DirectedNeighborBatchSource::PackedChunk0,
            DirectedNeighborBatchSource::PackedTail,
        ] {
            for (first_dist_sq, unseen_bound) in [(0.25, 0.75), (0.75, 0.75), (0.75, 0.25)] {
                let batch = DirectedNeighborBatch {
                    n: 2,
                    first_dist_sq,
                    unseen_bound,
                    source,
                };

                assert_eq!(exact_frontier_bound(batch), first_dist_sq.min(unseen_bound));
            }
        }

        // The same composition is used after consuming a packed prefix, where
        // the known remainder is represented by next_dist_sq instead of first_dist_sq.
        for (next_dist_sq, unseen_bound) in [(0.5, 0.75), (0.75, 0.75), (0.75, 0.5)] {
            assert_eq!(
                complete_exact_bound(next_dist_sq, unseen_bound),
                next_dist_sq.min(unseen_bound)
            );
        }
    }
}
