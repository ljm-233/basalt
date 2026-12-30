#pragma once
#include <atomic>
#include <cstdint>
#include <thread>

namespace basalt::prefill {
inline void wait_ring_slot(const std::atomic<int>& issued, const std::atomic<bool>& abort,
                           std::atomic<uint64_t>& epoch, int through, bool park) {
    for (;;) {
        const uint64_t seen = park ? epoch.load(std::memory_order_acquire) : 0;
        if (abort.load(std::memory_order_acquire) || issued.load(std::memory_order_acquire) > through) return;
        if (park) epoch.wait(seen, std::memory_order_acquire);
        else std::this_thread::yield();
    }
}
inline void wake_ring_slot(std::atomic<uint64_t>& epoch) {
    epoch.fetch_add(1, std::memory_order_release);
    epoch.notify_all();
}
} // namespace basalt::prefill
