#include "threadpool.h"

#include <algorithm>

#if defined(__APPLE__)
#include <pthread/qos.h>
#endif

namespace {

inline void cpu_relax() {
#if defined(__aarch64__)
    asm volatile("yield");
#elif defined(__x86_64__)
    asm volatile("pause");
#endif
}

// How long an idle worker spins before sleeping. ~100k iterations is on the order of
// 100 microseconds: longer than the gap between ops in a forward pass, much shorter
// than the gap between user requests.
constexpr int kSpinIters = 100000;

void prefer_performance_cores() {
#if defined(__APPLE__)
    // Ask macOS to schedule this thread like interactive work (P-cores when available).
    pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
#endif
}

}  // namespace

// All cores, efficiency cores included. Measured on an M4 (4P + 6E), --bench medians:
//   threads  prefill  decode
//      4      1050    130.6   (P-cores only)
//      6      1277    149.3
//     10      1504    143.1
// Prefill is compute-bound and scales with every core. Decode is memory-bound: it needs
// more cores than the P-cluster to saturate DRAM, then flattens as each parallel op
// waits on its slowest (efficiency-core) participant. All cores is best overall and
// portable; --threads overrides it.
int ThreadPool::default_threads() { return int(std::max(1u, std::thread::hardware_concurrency())); }

ThreadPool::ThreadPool(int n_threads) {
    prefer_performance_cores();
    for (int i = 1; i < std::max(1, n_threads); ++i) workers_.emplace_back([this] { worker_loop(); });
}

ThreadPool::~ThreadPool() {
    {
        std::lock_guard<std::mutex> lk(mu_);
        stop_.store(true);
        epoch_.fetch_add(1);
    }
    cv_.notify_all();
    for (auto& t : workers_) t.join();
}

void ThreadPool::run_tasks() {
    const int n = n_tasks_;
    for (int t = next_.fetch_add(1, std::memory_order_relaxed); t < n;
         t = next_.fetch_add(1, std::memory_order_relaxed)) {
        (*job_)(t);
    }
}

void ThreadPool::worker_loop() {
    prefer_performance_cores();
    uint64_t seen = 0;
    for (;;) {
        // Wait for a new job: spin first, then sleep.
        int spins = 0;
        while (epoch_.load(std::memory_order_acquire) == seen) {
            if (++spins < kSpinIters) {
                cpu_relax();
            } else {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [&] { return epoch_.load(std::memory_order_acquire) != seen; });
            }
        }
        seen = epoch_.load(std::memory_order_acquire);
        if (stop_.load()) return;
        run_tasks();
        active_.fetch_sub(1, std::memory_order_acq_rel);
    }
}

void ThreadPool::parallel_for(int n_tasks, const std::function<void(int)>& fn) {
    if (n_tasks <= 0) return;
    if (workers_.empty() || n_tasks == 1) {
        for (int t = 0; t < n_tasks; ++t) fn(t);
        return;
    }
    job_ = &fn;
    n_tasks_ = n_tasks;
    next_.store(0, std::memory_order_relaxed);
    active_.store(int(workers_.size()), std::memory_order_relaxed);
    {
        // Publishing under the mutex means a worker that is about to sleep cannot miss it.
        std::lock_guard<std::mutex> lk(mu_);
        epoch_.fetch_add(1, std::memory_order_release);
    }
    cv_.notify_all();

    run_tasks();  // the caller works too
    // Every worker must check in before job_ goes out of scope.
    while (active_.load(std::memory_order_acquire) != 0) cpu_relax();
}
