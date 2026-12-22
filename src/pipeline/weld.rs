//! Welding of near-coincident generators.

use glam::Vec3;

/// How welding maps the input to the generators that are built.
pub(crate) struct MergeResult {
    /// Number of generators left.
    pub effective_points: usize,
    /// By original index, the index among those left.
    pub original_to_effective: Vec<u32>,
}

/// Weld the classes connected by `pairs` among `n` points.
///
/// The representative is the smallest original index, and representatives keep
/// their relative order. Also returns `kept[orig]`: whether `orig` represents
/// its class.
pub(crate) fn merge_result_from_pairs(n: usize, pairs: &[(u32, u32)]) -> (MergeResult, Vec<bool>) {
    let mut classes = super::union_find::SparseUnionFind::new();
    for &(a, b) in pairs {
        classes.union_keep_min(a, b);
    }
    let mut kept = vec![true; n];
    let mut original_to_effective = vec![0; n];
    let (mut from, mut dropped) = (0, 0);
    for id in classes.linked_ids() {
        let representative = classes.find(id);
        for i in from..id {
            original_to_effective[i as usize] = i - dropped;
        }
        kept[id as usize] = false;
        original_to_effective[id as usize] = original_to_effective[representative as usize];
        dropped += 1;
        from = id + 1;
    }
    for i in from..n as u32 {
        original_to_effective[i as usize] = i - dropped;
    }
    let result = MergeResult {
        effective_points: n - dropped as usize,
        original_to_effective,
    };
    (result, kept)
}

/// Number of points equal to an earlier one.
pub(super) fn count_duplicates(points: &[Vec3]) -> usize {
    let mut seen = rustc_hash::FxHashSet::default();
    let bits = |p: &Vec3| p.to_array().map(|x| (x + 0.0).to_bits());
    points.iter().filter(|p| !seen.insert(bits(p))).count()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn classes_are_transitive_and_keep_their_smallest_index() {
        // {1, 3, 6} through a chain that is linked last to first, and {4, 5}.
        let (merge, kept) = merge_result_from_pairs(8, &[(6, 3), (5, 4), (3, 1), (1, 6)]);
        assert_eq!(merge.effective_points, 5);
        assert_eq!(merge.original_to_effective, [0, 1, 2, 1, 3, 3, 1, 4]);
        assert_eq!(kept, [true, true, true, false, true, false, false, true]);
    }

    #[test]
    fn no_pairs_is_the_identity() {
        let (merge, kept) = merge_result_from_pairs(3, &[]);
        assert_eq!(merge.original_to_effective, [0, 1, 2]);
        assert_eq!((merge.effective_points, kept), (3, vec![true; 3]));
    }

    #[test]
    fn duplicates_ignore_the_sign_of_zero() {
        let points = [Vec3::X, Vec3::Y, Vec3::new(1.0, -0.0, 0.0), Vec3::X];
        assert_eq!(count_duplicates(&points), 2);
    }
}
