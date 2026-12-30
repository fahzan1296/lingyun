use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

#[repr(align(64))]
struct CachePadded<T>(T);

/// Single-Producer Single-Consumer (SPSC) lock-free ring buffer with power-of-two capacity
/// and cache-line-isolated head/tail indices.
pub struct SpscRingBuffer<T: Copy + Default> {
    mask: usize,
    buf: Box<[UnsafeCell<T>]>,
    head: CachePadded<AtomicUsize>, // producer write index
    tail: CachePadded<AtomicUsize>, // consumer read index
    dropped: CachePadded<AtomicU64>,
}

// SAFETY: SPSC protocol guarantees only the single producer writes to `head` slot
// and only the single consumer reads from `tail` slot, synchronized via Acquire/Release.
unsafe impl<T: Copy + Default + Send> Sync for SpscRingBuffer<T> {}
unsafe impl<T: Copy + Default + Send> Send for SpscRingBuffer<T> {}

impl<T: Copy + Default> SpscRingBuffer<T> {
    pub fn with_capacity_pow2(capacity: usize) -> Self {
        assert!(
            capacity.is_power_of_two() && capacity >= 2,
            "ring buffer capacity must be a power of two >= 2"
        );
        let mut vec = Vec::with_capacity(capacity);
        for _ in 0..capacity {
            vec.push(UnsafeCell::new(T::default()));
        }
        Self {
            mask: capacity - 1,
            buf: vec.into_boxed_slice(),
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            dropped: CachePadded(AtomicU64::new(0)),
        }
    }

    /// Non-blocking push on the training hot path. Returns `false` if full (drops frame, never blocks).
    #[inline]
    pub fn try_push(&self, item: T) -> bool {
        let head = self.head.0.load(Ordering::Relaxed);
        let next_head = head.wrapping_add(1);
        let tail = self.tail.0.load(Ordering::Acquire);
        if next_head.wrapping_sub(tail) > self.mask {
            self.dropped.0.fetch_add(1, Ordering::Relaxed);
            return false;
        }
        // SAFETY: slot `head & mask` is exclusively owned by producer until `head` advances.
        unsafe {
            *self.buf[head & self.mask].get() = item;
        }
        self.head.0.store(next_head, Ordering::Release);
        true
    }

    /// Drains up to `max_items` frames in a single batch on the consumer thread.
    pub fn drain_batch(&self, out: &mut Vec<T>, max_items: usize) -> usize {
        let mut tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        let avail = head.wrapping_sub(tail).min(max_items);
        if avail == 0 {
            return 0;
        }
        for _ in 0..avail {
            // SAFETY: slot `tail & mask` was published by producer with Release ordering.
            let item = unsafe { *self.buf[tail & self.mask].get() };
            out.push(item);
            tail = tail.wrapping_add(1);
        }
        self.tail.0.store(tail, Ordering::Release);
        avail
    }

    #[inline]
    pub fn dropped_count(&self) -> u64 {
        self.dropped.0.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn len(&self) -> usize {
        let head = self.head.0.load(Ordering::Acquire);
        let tail = self.tail.0.load(Ordering::Acquire);
        head.wrapping_sub(tail)
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}
