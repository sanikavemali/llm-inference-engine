#pragma once

// Minimal per-op wall-clock profiler for the benchmark.
//
//   { PROF_SCOPE(Matmul); matmul(...); }   // adds the block's time to the Matmul bucket
//
// Recording is per thread and off by default: only a thread that called
// prof::enable(true) records. The benchmark enables it on the main thread, so
// worker threads inside a parallel op never touch the (non-atomic) totals, and
// every number is main-thread wall time. When disabled, a scope costs one
// thread-local bool check.
//
// Softmax is timed inside attention, so it is a SUBSET of Attention, not an
// addition to it. (When attention runs multithreaded, softmax executes on worker
// threads and is not recorded separately.)

#include <chrono>

namespace prof {

enum Op { Embed, Layernorm, Matmul, Attention, Softmax, Gelu, Residual, Logits, kNumOps };

inline const char* const kNames[kNumOps] = {"embed",   "layernorm", "matmul",   "attention",
                                            "softmax", "gelu",      "residual", "logits"};

inline double g_seconds[kNumOps] = {};
inline long g_calls[kNumOps] = {};
inline thread_local bool t_enabled = false;

inline void enable(bool on) { t_enabled = on; }  // affects only the calling thread
inline void reset() {
    for (int i = 0; i < kNumOps; ++i) {
        g_seconds[i] = 0;
        g_calls[i] = 0;
    }
}

class Scope {
public:
    explicit Scope(Op op) : op_(op), on_(t_enabled) {
        if (on_) t0_ = std::chrono::steady_clock::now();
    }
    ~Scope() {
        if (on_) {
            g_seconds[op_] += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0_).count();
            ++g_calls[op_];
        }
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

private:
    Op op_;
    bool on_;
    std::chrono::steady_clock::time_point t0_;
};

}  // namespace prof

#define PROF_CAT2(a, b) a##b
#define PROF_CAT(a, b) PROF_CAT2(a, b)
#define PROF_SCOPE(op) ::prof::Scope PROF_CAT(prof_scope_, __LINE__)(::prof::op)
