//! Sequential stand-ins for the parts of rayon the builder uses, so that it is
//! written once and still compiles without the `parallel` feature.

pub(crate) fn current_num_threads() -> usize {
    1
}

pub(crate) trait IntoParallelIterator: IntoIterator + Sized {
    fn into_par_iter(self) -> Self::IntoIter {
        self.into_iter()
    }
}
impl<I: IntoIterator> IntoParallelIterator for I {}

pub(crate) trait ParallelSlice<T> {
    fn par_iter(&self) -> std::slice::Iter<'_, T>;
    fn par_chunks(&self, size: usize) -> std::slice::Chunks<'_, T>;
    fn par_chunks_mut(&mut self, size: usize) -> std::slice::ChunksMut<'_, T>;
    fn par_sort_unstable(&mut self)
    where
        T: Ord;
}
impl<T> ParallelSlice<T> for [T] {
    fn par_iter(&self) -> std::slice::Iter<'_, T> {
        self.iter()
    }
    fn par_chunks(&self, size: usize) -> std::slice::Chunks<'_, T> {
        self.chunks(size)
    }
    fn par_chunks_mut(&mut self, size: usize) -> std::slice::ChunksMut<'_, T> {
        self.chunks_mut(size)
    }
    fn par_sort_unstable(&mut self)
    where
        T: Ord,
    {
        self.sort_unstable();
    }
}

pub(crate) trait ParallelIterator: Iterator + Sized {
    fn with_min_len(self, _: usize) -> Self {
        self
    }
    fn with_max_len(self, _: usize) -> Self {
        self
    }
    fn collect_into_vec(self, out: &mut Vec<Self::Item>) {
        out.clear();
        out.extend(self);
    }
}
impl<I: Iterator> ParallelIterator for I {}
