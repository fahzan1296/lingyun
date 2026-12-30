use std::collections::{HashSet, VecDeque};

/// Fixed-RAM O(1) Zobrist hash deduplicator using a bounded FIFO ring + HashSet.
///
/// Prevents duplicate opening/transposition FENs from bloating shards or wasting training compute.
pub struct RingDedupSet {
    capacity: usize,
    set: HashSet<u64>,
    order: VecDeque<u64>,
}

impl RingDedupSet {
    pub fn new(capacity: usize) -> Self {
        let cap = capacity.max(1024);
        Self {
            capacity: cap,
            set: HashSet::with_capacity(cap),
            order: VecDeque::with_capacity(cap),
        }
    }

    /// Returns `true` if `key` was newly inserted, `false` if already seen recently.
    pub fn insert_if_new(&mut self, key: u64) -> bool {
        if self.set.contains(&key) {
            return false;
        }
        if self.order.len() >= self.capacity
            && let Some(evicted) = self.order.pop_front()
        {
            self.set.remove(&evicted);
        }
        self.set.insert(key);
        self.order.push_back(key);
        true
    }

    pub fn len(&self) -> usize {
        self.set.len()
    }

    pub fn is_empty(&self) -> bool {
        self.set.is_empty()
    }
}
