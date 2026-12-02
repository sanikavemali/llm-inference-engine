#pragma once

// Persistent thread pool for fine-grained parallel loops.
//
// Decode calls ~100 small parallel ops per token, each tens of microseconds long.
// Creating threads per op, or waking sleeping threads through the OS each time,
// would cost a large share of that. So workers live for the pool's lifetime and,
// after finishing a job, spin briefly waiting for the next one before falling back
// to a condition variable (so an idle pool does not burn CPU).
//
// parallel_for(n, fn) runs fn(0) .. fn(n-1) across all threads, including the
// caller. Tasks are handed out one at a time from an atomic counter, so faster
// cores simply take more tasks (dynamic load balancing).

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

class ThreadPool {
public:
    explicit ThreadPool(int n_threads);  // total threads, including the calling thread
    ~ThreadPool();
    ThreadPool(const ThreadPool&) = delete;
    ThreadPool& operator=(const ThreadPool&) = delete;

    int size() const { return int(workers_.size()) + 1; }

    // Runs fn(t) for every t in [0, n_tasks). Blocks until all tasks finish.
    // Not reentrant: fn must not call parallel_for on the same pool.
    void parallel_for(int n_tasks, const std::function<void(int)>& fn);

    // All hardware threads (see threadpool.cpp for the measurements behind this choice).
    static int default_threads();

private:
    void worker_loop();
    void run_tasks();

    std::vector<std::thread> workers_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::atomic<uint64_t> epoch_{0};   // incremented once per job
    std::atomic<int> next_{0};         // next task index to hand out
    std::atomic<int> active_{0};       // workers that have not finished the current job
    std::atomic<bool> stop_{false};
    const std::function<void(int)>* job_ = nullptr;
    int n_tasks_ = 0;
};
