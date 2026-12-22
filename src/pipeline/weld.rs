//! Welding of near-coincident generators.

use glam::Vec3;

/// Which generators welding removed. Usually very few, so this does not hold an
/// entry for every point.
pub(crate) struct MergeResult {
    /// Original indices of the removed ones, ascending.
    dropped: Vec<u32>,
    /// By position in `dropped`, the original index that represents each.
    representatives: Vec<u32>,
}

impl MergeResult {
    /// Weld the classes connected by `pairs`. The representative is the
    /// smallest original index.
    pub(crate) fn from_pairs(pairs: &[(u32, u32)]) -> Self {
        let mut classes = super::union_find::SparseUnionFind::new();
        for &(a, b) in pairs {
            classes.union_keep_min(a, b);
        }
        let dropped = classes.linked_ids();
        let representatives = dropped.iter().map(|&id| classes.find(id)).collect();
        Self {
            dropped,
            representatives,
        }
    }

    /// Original indices of the removed generators, ascending.
    pub(crate) fn dropped(&self) -> &[u32] {
        &self.dropped
    }

    /// The original index that represents `original`.
    #[inline]
    pub(crate) fn representative(&self, original: u32) -> u32 {
        match self.dropped.binary_search(&original) {
            Ok(k) => self.representatives[k],
            Err(_) => original,
        }
    }

    /// The index of `original`'s representative among the generators left,
    /// which keep their relative order.
    #[inline]
    pub(crate) fn effective(&self, original: u32) -> u32 {
        let kept = self.representative(original);
        kept - self.dropped.partition_point(|&d| d < kept) as u32
    }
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
        let merge = MergeResult::from_pairs(&[(6, 3), (5, 4), (3, 1), (1, 6)]);
        assert_eq!(merge.dropped(), [3, 5, 6]);
        let map = |f: &dyn Fn(u32) -> u32| (0..8).map(f).collect::<Vec<_>>();
        assert_eq!(map(&|i| merge.effective(i)), [0, 1, 2, 1, 3, 3, 1, 4]);
        assert_eq!(map(&|i| merge.representative(i)), [0, 1, 2, 1, 4, 4, 1, 7]);
    }

    #[test]
    fn duplicates_ignore_the_sign_of_zero() {
        let points = [Vec3::X, Vec3::Y, Vec3::new(1.0, -0.0, 0.0), Vec3::X];
        assert_eq!(count_duplicates(&points), 2);
    }
}
