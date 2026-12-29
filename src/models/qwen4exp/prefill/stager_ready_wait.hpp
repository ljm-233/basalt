#pragma once

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>

namespace basalt::prefill {

inline constexpr int kStagerReadyUnready = 0;
inline constexpr int kStagerReadyReady = 1;
inline constexpr int kStagerReadyWaiter = 2;

// Producer: fast path is CAS 0->1 release without a lock. Only a registered waiter (2) takes
// the independent mutex, publishes 1, and notifies. Default-off stores 1 exactly as before.
inline void stager_ready_publish(std::atomic<int>& state, std::mutex& mu, std::condition_variable& cv,
                                 bool enabled) {
    if (!enabled) {
        state.store(kStagerReadyReady, std::memory_order_release);
        return;
    }
    int expected = kStagerReadyUnready;
    if (state.compare_exchange_strong(expected, kStagerReadyReady, std::memory_order_release,
                                      std::memory_order_acquire))
        return;
    if (expected == kStagerReadyWaiter) {
        std::lock_guard<std::mutex> lk(mu);
        state.store(kStagerReadyReady, std::memory_order_release);
        cv.notify_all();
    }
}

// Shared production waiter. StatusFn returns 0 while valid, nonzero error/cancel code to return.
// enabled=false mirrors the old yield loop; enabled=true spins up to ~8us, then registers as
// state 2 under mu and waits on cv with a 1ms timed fallback for external stop without notify.
// Single registered-waiter contract: the only current Stager::wait call site is the single
// issuer/consumer in prefill/stream.cpp; multiple simultaneous waiters are not claimed/optimized.
template <typename StatusFn>
int stager_ready_wait(std::atomic<int>& state, std::mutex& mu, std::condition_variable& cv,
                      bool enabled, StatusFn&& status_fn) {
    if (!enabled) {
        for (;;) {
            const int e = status_fn();
            if (e != 0) return e;
            if (state.load(std::memory_order_acquire) == kStagerReadyReady) {
                const int e2 = status_fn();
                return e2 != 0 ? e2 : 0;
            }
            std::this_thread::yield();
        }
    }
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(8);
    for (;;) {
        const int e = status_fn();
        if (e != 0) return e;
        if (state.load(std::memory_order_acquire) == kStagerReadyReady) {
            const int e2 = status_fn();
            return e2 != 0 ? e2 : 0;
        }
        if (std::chrono::steady_clock::now() >= deadline) break;
        std::this_thread::yield();
    }
    std::unique_lock<std::mutex> lk(mu);
    bool owns_waiter = false;
    for (;;) {
        const int e = status_fn();
        if (e != 0) {
            if (owns_waiter && state.load(std::memory_order_acquire) == kStagerReadyWaiter)
                state.store(kStagerReadyUnready, std::memory_order_release);
            return e;
        }
        const int s = state.load(std::memory_order_acquire);
        if (s == kStagerReadyReady) {
            const int e2 = status_fn();
            return e2 != 0 ? e2 : 0;
        }
        if (s == kStagerReadyUnready) {
            int expected = kStagerReadyUnready;
            if (state.compare_exchange_strong(expected, kStagerReadyWaiter, std::memory_order_acq_rel,
                                              std::memory_order_acquire))
                owns_waiter = true;
            continue;
        }
        // s == kStagerReadyWaiter: either this waiter or an unsupported second waiter; wait without touching ownership.
        cv.wait_for(lk, std::chrono::milliseconds(1), [&] {
            return state.load(std::memory_order_acquire) == kStagerReadyReady || status_fn() != 0;
        });
    }
}

}  // namespace basalt::prefill
