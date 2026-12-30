#pragma once
#include "basalt/core/diag.hpp"
#include "basalt/log.hpp"
#include <atomic>
#include <chrono>
#include <cstdint>

namespace basalt::core {
// Optional allocation-boundary telemetry, not a resource admission gate.
// No device query, retries, error-slot clearing, pointer or tensor data.
inline bool alloc_receipt_enabled() noexcept {
    try { return exp_flag("alloc_receipt", 0) == 1; } catch (...) { return false; }
}
inline bool alloc_receipt_slot(bool failed) noexcept {
    static std::atomic<unsigned> counts[2]{};
    auto& c = counts[failed ? 1 : 0];
    unsigned n = c.load(std::memory_order_relaxed);
    while (n < 64)
        if (c.compare_exchange_weak(n, n + 1, std::memory_order_relaxed)) return true;
    return false;
}
inline int64_t alloc_receipt_now() noexcept {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}
template<class F>
auto allocation_receipt(const char* site, const char* api, uint64_t bytes, unsigned flags, F&& call) {
    if (!alloc_receipt_enabled()) return call();
    const int64_t start = alloc_receipt_now();
    const auto result = call();
    const int64_t end = alloc_receipt_now();
    if (alloc_receipt_slot(static_cast<int>(result) != 0)) {
        try {
            basalt::log::info("basalt alloc receipt",
                "site=%s api=%s bytes=%llu flags=%u rc=%d start_ns=%lld end_ns=%lld",
                site, api, (unsigned long long) bytes, flags, (int) result,
                (long long) start, (long long) end);
        } catch (...) {} // diagnostics cannot replace the allocation result
    }
    return result;
}
} // namespace basalt::core
