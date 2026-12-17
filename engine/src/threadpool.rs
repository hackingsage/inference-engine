//! A persistent, spin-waiting thread pool for the forward pass (book: "Kernel Engineering").
//!
//! rayon is a general-purpose work-stealing pool: idle workers go to sleep in the OS, and every
//! parallel region pays to wake them up and to wait for the last one. A decode step has ~120 regions
//! of ~20-50 us each, so that fixed cost matters. llama.cpp's answer, copied here:
//!
//! - the threads are created once and never leave the pool;
//! - between regions they *spin* on an atomic "epoch" counter instead of sleeping, so starting a
//!   region is one atomic store that every worker sees within ~100 ns;
//! - tasks are handed out with one atomic counter (`fetch_add`), so fast cores simply take more;
//! - the region ends when every worker has checked in (a spin barrier).
//!
//! Spinning burns CPU, so a worker that sees no work for SPIN goes to sleep (`thread::park`)
//! and the next region wakes it. `IE_POOL=rayon` switches every call site back to rayon.

use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicUsize, Ordering::*};
use std::sync::{Mutex, OnceLock};
use std::thread::{self, Thread};
use std::time::{Duration, Instant};

use rayon::prelude::*;

/// How long an idle worker spins before parking. Long enough to bridge the gap between two
/// tokens (sampling, detokenizing), short enough not to cook an idle laptop.
const SPIN: Duration = Duration::from_millis(2);

/// One atomic per cache line, so workers hammering `next` don't slow down readers of `epoch`.
#[repr(align(64))]
struct Padded<T>(T);

/// A region: `f(i)` for every i in 0..n. Lives on the caller's stack for the region's duration.
struct Job<'a> {
    f: &'a (dyn Fn(usize) + Sync),
    n: usize,
}

struct Shared {
    epoch: Padded<AtomicUsize>,
    job: Padded<AtomicPtr<Job<'static>>>,
    next: Padded<AtomicUsize>,
    remaining: Padded<AtomicUsize>,
    sleeping: Padded<AtomicUsize>,
}

pub struct Pool {
    shared: &'static Shared,
    workers: Vec<Thread>,
    /// One region at a time. A second caller (e.g. parallel tests) falls back to rayon.
    busy: Mutex<()>,
}

// ANCHOR: run_tasks
fn run_tasks(sh: &Shared, job: &Job) {
    loop {
        let i = sh.next.0.fetch_add(1, Relaxed);
        if i >= job.n {
            return;
        }
        (job.f)(i);
    }
}
// ANCHOR_END: run_tasks

// ANCHOR: worker
fn worker(sh: &'static Shared, core: Option<usize>) {
    if let Some(c) = core {
        topology::pin_current_thread(c);
    }
    let mut seen = 0;
    loop {
        // Wait for a new epoch: spin first (fast wake-up), park if nothing comes for a while.
        let t0 = Instant::now();
        let mut spins = 0u32;
        loop {
            let e = sh.epoch.0.load(Acquire);
            if e != seen {
                seen = e;
                break;
            }
            std::hint::spin_loop();
            spins = spins.wrapping_add(1);
            if spins % 1024 == 0 && t0.elapsed() > SPIN {
                // Announce we're about to sleep, *then* re-check: the caller bumps the epoch and
                // then reads `sleeping`, so at least one of us sees the other (SeqCst on both).
                sh.sleeping.0.fetch_add(1, SeqCst);
                while sh.epoch.0.load(SeqCst) == seen {
                    thread::park();
                }
                sh.sleeping.0.fetch_sub(1, SeqCst);
            }
        }
        // shortcut: a panicking task kills this worker and the next region spins forever; fine for
        // kernels that don't panic, add catch_unwind if tasks ever run user code.
        let job = unsafe { &*sh.job.0.load(Acquire) };
        run_tasks(sh, job);
        sh.remaining.0.fetch_sub(1, Release);
    }
}
// ANCHOR_END: worker

impl Pool {
    fn new(threads: usize, cores: Option<Vec<usize>>) -> Pool {
        let shared: &'static Shared = Box::leak(Box::new(Shared {
            epoch: Padded(AtomicUsize::new(0)),
            job: Padded(AtomicPtr::new(std::ptr::null_mut())),
            next: Padded(AtomicUsize::new(0)),
            remaining: Padded(AtomicUsize::new(0)),
            sleeping: Padded(AtomicUsize::new(0)),
        }));
        if let Some(c) = &cores {
            topology::pin_current_thread(c[0]); // the caller is worker 0
        }
        let workers = (1..threads)
            .map(|w| {
                let core = cores.as_ref().map(|c| c[w]);
                thread::Builder::new().name(format!("ie-worker-{w}")).spawn(move || worker(shared, core)).unwrap().thread().clone()
            })
            .collect();
        Pool { shared, workers, busy: Mutex::new(()) }
    }

    // ANCHOR: run
    /// Run `f(i)` for every i in 0..n on all pool threads (the caller included); returns when all
    /// are done. `f` may borrow from the caller's stack: we don't return until no worker can touch it.
    pub fn run(&self, n: usize, f: &(dyn Fn(usize) + Sync)) {
        let Ok(_guard) = self.busy.try_lock() else {
            return (0..n).into_par_iter().for_each(f);
        };
        let sh = self.shared;
        let job = Job { f, n };
        // Erase the lifetime: sound because we wait below until every worker has finished with it.
        sh.job.0.store(&job as *const Job as *mut Job<'static>, Relaxed);
        sh.next.0.store(0, Relaxed);
        sh.remaining.0.store(self.workers.len(), Relaxed);
        sh.epoch.0.fetch_add(1, SeqCst); // publishes the three stores above ("go!")
        if sh.sleeping.0.load(SeqCst) > 0 {
            self.workers.iter().for_each(Thread::unpark);
        }
        run_tasks(sh, &job); // the caller works too, instead of waiting idle
        while sh.remaining.0.load(Acquire) != 0 {
            std::hint::spin_loop(); // the barrier
        }
    }
    // ANCHOR_END: run
}

/// The process-wide pools: as many threads as rayon's (so `--threads N` applies to all backends).
/// The pinned one fixes thread i to the i-th CPU of `topology::preferred_order()`.
pub fn pool(pinned: bool) -> &'static Pool {
    static P: [OnceLock<Pool>; 2] = [OnceLock::new(), OnceLock::new()];
    P[pinned as usize].get_or_init(|| {
        let n = rayon::current_num_threads();
        let cores = if pinned { Some(topology::preferred_order()).filter(|c| c.len() >= n) } else { None };
        Pool::new(n, cores)
    })
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Rayon = 1,
    Spin = 2,
    SpinPinned = 3,
}

/// 0 = not decided yet (read IE_POOL=rayon|spin|pinned on first use). Atomic so
/// `engine bench --ab ...` can switch backends between measurements in one process.
static BACKEND: AtomicU8 = AtomicU8::new(0);

pub fn backend() -> Backend {
    match BACKEND.load(Relaxed) {
        1 => Backend::Rayon,
        2 => Backend::Spin,
        3 => Backend::SpinPinned,
        _ => {
            let b = match std::env::var("IE_POOL").as_deref() {
                Ok("rayon") => Backend::Rayon,
                Ok("pinned") => Backend::SpinPinned,
                _ => Backend::Spin,
            };
            set_backend(b);
            b
        }
    }
}

pub fn set_backend(b: Backend) {
    BACKEND.store(b as u8, Relaxed);
}

pub fn spinning() -> bool {
    backend() != Backend::Rayon
}

/// `f(i)` for i in 0..n on the selected backend.
pub fn run(n: usize, f: &(dyn Fn(usize) + Sync)) {
    match backend() {
        Backend::Rayon => (0..n).into_par_iter().for_each(f),
        b => pool(b == Backend::SpinPinned).run(n, f),
    }
}

/// A raw pointer that may cross threads. Every user hands out *disjoint* ranges (one per task index).
pub struct SharedMut<T>(*mut T, usize);
unsafe impl<T: Send> Sync for SharedMut<T> {}
impl<T> SharedMut<T> {
    pub fn new(s: &mut [T]) -> Self {
        SharedMut(s.as_mut_ptr(), s.len())
    }
    /// # Safety
    /// No two live slices may overlap (each task touches only its own range).
    #[allow(clippy::mut_from_ref)]
    pub unsafe fn slice(&self, start: usize, len: usize) -> &mut [T] {
        assert!(start + len <= self.1);
        unsafe { std::slice::from_raw_parts_mut(self.0.add(start), len) }
    }
}

/// Like `a.par_chunks_mut(ca).zip(b.par_chunks_mut(cb)).enumerate().for_each(f)`, on the selected backend.
pub fn for_each_chunk2<A: Send, B: Send>(a: &mut [A], ca: usize, b: &mut [B], cb: usize, f: impl Fn(usize, &mut [A], &mut [B]) + Sync) {
    let n = a.len().div_ceil(ca).min(b.len().div_ceil(cb));
    let (la, lb) = (a.len(), b.len());
    let (pa, pb) = (SharedMut::new(a), SharedMut::new(b));
    run(n, &|i| {
        let (sa, sb) = (i * ca, i * cb);
        // Safe: task i gets chunk i of each slice, and each i is handed out exactly once.
        unsafe { f(i, pa.slice(sa, ca.min(la - sa)), pb.slice(sb, cb.min(lb - sb))) }
    });
}

/// Like `a.par_chunks_mut(ca).enumerate().for_each(f)`, on the selected backend.
pub fn for_each_chunk<A: Send>(a: &mut [A], ca: usize, f: impl Fn(usize, &mut [A]) + Sync) {
    let la = a.len();
    let pa = SharedMut::new(a);
    run(la.div_ceil(ca), &|i| unsafe { f(i, pa.slice(i * ca, ca.min(la - i * ca))) });
}

// ANCHOR: topology
/// Which logical CPU is which kind of core. Windows only (elsewhere: no pinning, OS decides).
pub mod topology {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
    pub enum Kind {
        /// Performance core (highest EfficiencyClass).
        P,
        /// Efficiency core that shares the main L3.
        E,
        /// Low-power E-core: no share of the main L3 (Meteor Lake's SoC tile). Slowest of all.
        LowPower,
    }

    /// (logical CPU index, kind, is the first hyper-thread of its core).
    #[cfg(windows)]
    pub fn cpus() -> Vec<(usize, Kind, bool)> {
        #[repr(C)]
        struct GroupAffinity {
            mask: usize,
            group: u16,
            _r: [u16; 3],
        }
        unsafe extern "system" {
            fn GetLogicalProcessorInformationEx(rel: u32, buf: *mut u8, len: *mut u32) -> i32;
        }
        // Fetch all records (RelationAll = 0xffff): a size query first, then the real call.
        let mut len = 0u32;
        unsafe { GetLogicalProcessorInformationEx(0xffff, std::ptr::null_mut(), &mut len) };
        let mut buf = vec![0u8; len as usize];
        if unsafe { GetLogicalProcessorInformationEx(0xffff, buf.as_mut_ptr(), &mut len) } == 0 {
            return Vec::new();
        }
        let (mut cores, mut l3_mask, mut max_class) = (Vec::new(), 0usize, 0u8);
        let mut off = 0;
        while off + 8 <= buf.len() {
            let rel = u32::from_le_bytes(buf[off..off + 4].try_into().unwrap());
            let size = u32::from_le_bytes(buf[off + 4..off + 8].try_into().unwrap()) as usize;
            let body = &buf[off + 8..off + size];
            // Layouts: PROCESSOR_RELATIONSHIP and CACHE_RELATIONSHIP (winnt.h). Group 0 only:
            // shortcut: machines with > 64 logical CPUs have several groups; we ignore the others.
            let ga = |at: usize| unsafe { std::ptr::read_unaligned(body[at..].as_ptr() as *const GroupAffinity) };
            match rel {
                0 => {
                    let (class, mask) = (body[1], ga(24));
                    max_class = max_class.max(class);
                    if mask.group == 0 {
                        cores.push((class, mask.mask));
                    }
                }
                2 if body[0] == 3 => {
                    let m = ga(32);
                    if m.group == 0 {
                        l3_mask |= m.mask;
                    }
                }
                _ => {}
            }
            off += size;
        }
        let mut out = Vec::new();
        for (class, mask) in cores {
            let kind = if class == max_class && max_class > 0 {
                Kind::P
            } else if mask & l3_mask != 0 {
                Kind::E
            } else {
                Kind::LowPower
            };
            for (k, cpu) in (0..usize::BITS as usize).filter(|b| mask >> b & 1 == 1).enumerate() {
                out.push((cpu, kind, k == 0));
            }
        }
        out
    }

    #[cfg(not(windows))]
    pub fn cpus() -> Vec<(usize, Kind, bool)> {
        Vec::new()
    }

    /// Order to fill: one thread per P-core, then E-cores, then P-core second hyper-threads,
    /// then low-power cores last. `--threads N` takes the first N.
    pub fn preferred_order() -> Vec<usize> {
        let mut c = cpus();
        c.sort_by_key(|&(cpu, kind, first)| match (kind, first) {
            (Kind::P, true) => (0, cpu),
            (Kind::E, _) => (1, cpu),
            (Kind::P, false) => (2, cpu),
            (Kind::LowPower, _) => (3, cpu),
        });
        c.into_iter().map(|(cpu, _, _)| cpu).collect()
    }

    #[cfg(windows)]
    pub fn pin_current_thread(cpu: usize) {
        unsafe extern "system" {
            fn GetCurrentThread() -> isize;
            fn SetThreadAffinityMask(thread: isize, mask: usize) -> usize;
        }
        unsafe { SetThreadAffinityMask(GetCurrentThread(), 1 << cpu) };
    }

    #[cfg(not(windows))]
    pub fn pin_current_thread(_cpu: usize) {}
}
// ANCHOR_END: topology

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pool_runs_every_task_exactly_once() {
        let pool = Pool::new(4, None);
        for n in [0, 1, 3, 100, 1000] {
            let hits: Vec<AtomicUsize> = (0..n).map(|_| AtomicUsize::new(0)).collect();
            pool.run(n, &|i| {
                hits[i].fetch_add(1, Relaxed);
            });
            assert!(hits.iter().all(|h| h.load(Relaxed) == 1), "n = {n}");
        }
        // After workers have parked, a new region must still wake them and complete.
        thread::sleep(SPIN * 3);
        let sum = AtomicUsize::new(0);
        pool.run(64, &|i| {
            sum.fetch_add(i, Relaxed);
        });
        assert_eq!(sum.load(Relaxed), 64 * 63 / 2);
    }

    #[test]
    fn chunk_helpers_cover_ragged_tails() {
        let (mut a, mut b) = (vec![0u32; 10], vec![0u32; 7]);
        for_each_chunk2(&mut a, 4, &mut b, 3, |i, x, y| {
            x.iter_mut().for_each(|v| *v = i as u32 + 1);
            y.iter_mut().for_each(|v| *v = i as u32 + 1);
        });
        assert_eq!(a, [1, 1, 1, 1, 2, 2, 2, 2, 3, 3]);
        assert_eq!(b, [1, 1, 1, 2, 2, 2, 3]);
    }

    #[test]
    fn topology_is_consistent() {
        let c = topology::cpus();
        if cfg!(windows) {
            assert!(!c.is_empty());
            let order = topology::preferred_order();
            assert_eq!(order.len(), c.len());
        }
        eprintln!("{c:?}");
    }
}
