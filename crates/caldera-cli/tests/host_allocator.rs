#![forbid(unsafe_code)]

use caldera_hal::{
    EvictionTier, HostAllocator, HostEvictionCallback, HostMemoryBroker, HostMemoryBrokerConfig,
    host_allocator_options, host_allocator_stats, purge_host_allocator, read_process_rss_bytes,
};
use std::sync::Arc;
use std::sync::atomic::{AtomicUsize, Ordering};

#[global_allocator]
static GLOBAL_ALLOCATOR: HostAllocator = HostAllocator;

struct CountingVmmClient {
    bytes: AtomicUsize,
}

impl HostEvictionCallback for CountingVmmClient {
    fn current_bytes(&self) -> usize {
        self.bytes.load(Ordering::Acquire)
    }

    fn evict_bytes(&self, target_bytes: usize) -> usize {
        let cur = self.bytes.load(Ordering::Acquire);
        let take = cur.min(target_bytes);
        self.bytes.store(cur - take, Ordering::Release);
        take
    }
}

#[test]
fn jemalloc_conf_is_active_and_purge_reclaims_cross_thread_rss() {
    let opts = host_allocator_options().expect("jemalloc options available on linux");
    assert_eq!(opts.narenas, 8);
    assert_eq!(opts.dirty_decay_ms, 1000);
    assert_eq!(opts.muzzy_decay_ms, 0);

    let _ = purge_host_allocator();
    let base_rss = read_process_rss_bytes();
    let base_stats = host_allocator_stats().expect("jemalloc stats enabled");

    let handles: Vec<_> = (0..4usize)
        .map(|tid| {
            std::thread::spawn(move || {
                let mut bufs: Vec<Vec<u8>> = Vec::with_capacity(8);
                for i in 0..8usize {
                    let mut v = vec![0u8; 2 << 20];
                    for chunk in v.chunks_mut(4096) {
                        chunk[0] = ((tid * 13 + i + 1) & 0xff) as u8;
                    }
                    bufs.push(v);
                }
                bufs
            })
        })
        .collect();
    let mut all_bufs: Vec<Vec<u8>> = Vec::new();
    for h in handles {
        all_bufs.extend(h.join().unwrap());
    }

    let peak_rss = read_process_rss_bytes();
    let peak_stats = host_allocator_stats().expect("jemalloc stats enabled");
    assert!(
        peak_rss >= base_rss + (48 << 20),
        "expected peak rss growth >= 48 MiB, base={base_rss} peak={peak_rss}"
    );
    assert!(
        peak_stats.allocated >= base_stats.allocated + (56 << 20),
        "expected allocated growth >= 56 MiB, base={} peak={}",
        base_stats.allocated,
        peak_stats.allocated
    );

    drop(all_bufs);
    let _ = purge_host_allocator();

    let after_rss = read_process_rss_bytes();
    let after_stats = host_allocator_stats().expect("jemalloc stats enabled");
    assert!(
        peak_rss.saturating_sub(after_rss) >= (48 << 20),
        "expected purge to reclaim >= 48 MiB RSS, peak={peak_rss} after={after_rss}"
    );
    assert!(
        peak_stats.resident.saturating_sub(after_stats.resident) >= (48 << 20),
        "expected jemalloc resident drop >= 48 MiB, peak={} after={}",
        peak_stats.resident,
        after_stats.resident
    );

    let broker = HostMemoryBroker::new(HostMemoryBrokerConfig::manual());
    let vmm = Arc::new(CountingVmmClient {
        bytes: AtomicUsize::new(256 << 20),
    });
    let _id = broker.register_client(EvictionTier::HostExpertVmm, "vmm", vmm.clone());

    let mut dirty: Vec<Vec<u8>> = Vec::with_capacity(24);
    for i in 0..24u8 {
        let mut v = vec![0u8; 2 << 20];
        for chunk in v.chunks_mut(4096) {
            chunk[0] = i.wrapping_add(0x5A);
        }
        dirty.push(v);
    }
    drop(dirty);

    let freed = broker.evict_for_pressure(32 << 20);
    assert!(freed >= (32 << 20));
    assert_eq!(
        vmm.current_bytes(),
        256 << 20,
        "allocator purge should satisfy pressure before shrinking HostExpertVmm"
    );
}
