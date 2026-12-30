#pragma once
#include <atomic>
#include <cstdint>
#include <algorithm>

namespace basalt::core {
struct CpuWarmDiag {
    bool enabled = false;
    // Start/placement are host-only, read after idle_stop. The parallel worker counters are relaxed.
    uint64_t starts = 0, file_samples = 0, file_resident_min = 0, file_resident_max = 0, complement_ready = 0;
    std::atomic<uint64_t> scoring{0}, selected{0}, no_choice{0}, nonnull{0}, null{0}, read_jobs{0}, read_bytes{0};

    void start(bool file, uint64_t bytes, bool complement) {
        if (!enabled) return;
        ++starts;
        if (!file) return;
        file_resident_min = file_samples ? std::min(file_resident_min, bytes) : bytes;
        file_resident_max = std::max(file_resident_max, bytes);
        ++file_samples;
        if (complement) ++complement_ready;
    }
    void score() { if (enabled) scoring.fetch_add(1, std::memory_order_relaxed); }
    void select(bool choice, bool has_blob) {
        if (!enabled) return;
        if (!choice) { no_choice.fetch_add(1, std::memory_order_relaxed); return; }
        selected.fetch_add(1, std::memory_order_relaxed);
        (has_blob ? nonnull : null).fetch_add(1, std::memory_order_relaxed);
    }
    void read(uint64_t bytes) {
        if (!enabled) return;
        read_jobs.fetch_add(1, std::memory_order_relaxed);
        read_bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
    static constexpr uint64_t bytes_touched(size_t n) { return n < 8 ? 0 : 8 * (1 + (n - 8) / 64); }
};
} // namespace basalt::core
