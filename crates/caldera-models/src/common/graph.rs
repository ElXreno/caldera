use crate::ModelError;
use caldera_cuda::{CapturedGraph, CuStream, CudaError, CudaRuntimeRef, SegmentedCudaGraph};
use std::collections::HashMap;
use std::hash::Hash;

pub struct ModelGraphCache<K: Eq + Hash> {
    graphs: HashMap<K, SegmentedCudaGraph>,
    hits: u64,
    misses: u64,
    invalidations: u64,
    enabled: bool,
}

impl<K: Eq + Hash> Default for ModelGraphCache<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<K: Eq + Hash> ModelGraphCache<K> {
    pub fn new() -> Self {
        Self {
            graphs: HashMap::new(),
            hits: 0,
            misses: 0,
            invalidations: 0,
            enabled: true,
        }
    }

    pub fn with_capacity(capacity: usize) -> Self {
        Self {
            graphs: HashMap::with_capacity(capacity),
            hits: 0,
            misses: 0,
            invalidations: 0,
            enabled: true,
        }
    }

    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    pub fn set_enabled(&mut self, enabled: bool) {
        self.enabled = enabled;
        if !enabled {
            self.invalidate_all();
        }
    }

    pub fn len(&self) -> usize {
        self.graphs.len()
    }

    pub fn is_empty(&self) -> bool {
        self.graphs.is_empty()
    }

    pub fn contains(&self, key: &K) -> bool {
        self.graphs.contains_key(key)
    }

    pub fn hits(&self) -> u64 {
        self.hits
    }

    pub fn misses(&self) -> u64 {
        self.misses
    }

    pub fn invalidations(&self) -> u64 {
        self.invalidations
    }

    pub fn stats(&self) -> (u64, u64) {
        (self.hits, self.misses)
    }

    pub fn reset_stats(&mut self) {
        self.hits = 0;
        self.misses = 0;
        self.invalidations = 0;
    }

    pub fn invalidate_all(&mut self) {
        if !self.graphs.is_empty() {
            self.graphs.clear();
            self.invalidations = self.invalidations.saturating_add(1);
        }
    }

    pub fn remove(&mut self, key: &K) -> Option<SegmentedCudaGraph> {
        self.graphs.remove(key)
    }

    pub fn peek(&self, key: &K) -> Option<&SegmentedCudaGraph> {
        self.graphs.get(key)
    }

    pub fn get(&mut self, key: &K) -> Option<&SegmentedCudaGraph> {
        if self.graphs.contains_key(key) {
            self.hits = self.hits.saturating_add(1);
            self.graphs.get(key)
        } else {
            self.misses = self.misses.saturating_add(1);
            None
        }
    }

    pub fn insert(&mut self, key: K, graph: SegmentedCudaGraph) {
        self.graphs.insert(key, graph);
    }

    pub fn get_or_capture<F>(&mut self, key: K, build: F) -> Result<&SegmentedCudaGraph, ModelError>
    where
        F: FnOnce() -> Result<SegmentedCudaGraph, ModelError>,
    {
        if self.graphs.contains_key(&key) {
            self.hits = self.hits.saturating_add(1);
            return Ok(self.graphs.get(&key).expect("checked above"));
        }
        self.misses = self.misses.saturating_add(1);
        let built = build()?;
        Ok(self.graphs.entry(key).or_insert(built))
    }

    pub fn get_or_capture_single<F>(
        &mut self,
        rt: impl CudaRuntimeRef,
        stream: CuStream,
        mode: i32,
        key: K,
        record_fn: F,
    ) -> Result<&SegmentedCudaGraph, ModelError>
    where
        F: FnOnce(CuStream) -> Result<(), CudaError>,
    {
        self.get_or_capture(key, || {
            let seg = CapturedGraph::capture(rt, stream, mode, record_fn)?;
            let mut graph = SegmentedCudaGraph::new();
            graph.push_segment(seg);
            Ok(graph)
        })
    }
}
