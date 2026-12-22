//! Disjoint-set (union-find) with path compression.

/// Sparse disjoint-set over a large implicit id space: ids not present in the
/// map are their own roots, so construction is O(1) regardless of the universe
/// size. The smallest id of a set represents it.
///
/// Lookups never iterate the map, so map ordering cannot leak into results.
#[derive(Debug, Default)]
pub(crate) struct SparseUnionFind {
    /// Parents; a missing key is its own.
    parents: rustc_hash::FxHashMap<u32, u32>,
}

impl SparseUnionFind {
    pub(crate) fn new() -> Self {
        Self::default()
    }

    pub(crate) fn find(&mut self, x: u32) -> u32 {
        let mut root = x;
        while let Some(&parent) = self.parents.get(&root) {
            root = parent;
        }
        let mut at = x;
        while at != root {
            at = self
                .parents
                .insert(at, root)
                .expect("on the path to the root");
        }
        root
    }

    /// All ids that are not their own representative, in order.
    pub(crate) fn linked_ids(&self) -> Vec<u32> {
        let mut ids: Vec<u32> = self.parents.keys().copied().collect();
        ids.sort_unstable();
        ids
    }

    pub(crate) fn union_keep_min(&mut self, a: u32, b: u32) {
        let (a, b) = (self.find(a), self.find(b));
        if a != b {
            self.parents.insert(a.max(b), a.min(b));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_smallest_id_represents_its_set() {
        let mut sets = SparseUnionFind::new();
        for (a, b) in [(8, 3), (7, 8), (8, 7), (20, 30)] {
            sets.union_keep_min(a, b);
        }
        assert_eq!(
            [3, 7, 8, 20, 30, 99].map(|x| sets.find(x)),
            [3, 3, 3, 20, 20, 99]
        );
        assert_eq!(sets.linked_ids(), [7, 8, 30]);
    }

    /// Linking from the far end builds the deepest possible tree.
    #[test]
    fn long_chains_do_not_exhaust_the_stack() {
        let mut sets = SparseUnionFind::new();
        for i in (0..1_000_000).rev() {
            sets.union_keep_min(i, i + 1);
        }
        assert_eq!(sets.find(1_000_000), 0);
    }
}
