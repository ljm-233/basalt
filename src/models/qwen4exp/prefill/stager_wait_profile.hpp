#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <string>

#if defined(__linux__)
#include <time.h>
#endif

namespace basalt::prefill {

enum class StagerWaitKind : size_t { Ring = 0, DmaEvent, Ready, Finish, Count };
enum class StagerProducerKind : size_t { Pread = 0, HostMemcpy, Willneed, SubmitGap, Count };

inline constexpr int kStagerIoThreadsDefault = 16;
inline constexpr int kStagerIoThreadsMax = 64;
inline int resolve_stager_io_threads(double asked, int initial_workers) noexcept {
    const int fallback = std::max(kStagerIoThreadsDefault, initial_workers);
    if (!std::isfinite(asked) || asked != std::floor(asked) || asked < initial_workers ||
        asked > kStagerIoThreadsMax)
        return fallback;
    return (int) asked;
}

// Default-off, lock-free aggregation of one stage wait episode into thread CPU and wall time.
// A disabled profile never samples a clock; the caller keeps its old loop in the disabled branch.
struct StagerWaitProfile {
    struct Stat {
        std::atomic<uint64_t> count{0};
        std::atomic<uint64_t> wall_ns{0};
        std::atomic<uint64_t> cpu_ns{0};
        std::atomic<uint64_t> cpu_unavailable{0};
    };
    static constexpr size_t kKinds = (size_t) StagerWaitKind::Count;
    struct ProducerStat {
        std::atomic<uint64_t> count{0};       // episodes: read_file jobs / memcpy calls / willneed calls / submit-gap jobs
        std::atomic<uint64_t> calls{0};        // pread syscalls
        std::atomic<uint64_t> bytes{0};        // returned bytes for pread; copied bytes for host memcpy
        std::atomic<uint64_t> failures{0};     // failed pread calls (non-EINTR)
        std::atomic<uint64_t> fallback{0};     // file jobs that fell back to mapping memcpy
        std::atomic<uint64_t> wall_ns{0};
        std::atomic<uint64_t> cpu_ns{0};
        std::atomic<uint64_t> cpu_unavailable{0};
    };
    static constexpr size_t kProducerKinds = (size_t) StagerProducerKind::Count;
    mutable std::array<Stat, kKinds> stats{};
    mutable std::array<ProducerStat, kProducerKinds> producer{};
    mutable std::atomic<uint64_t> coalesce_eligible_jobs{0};
    mutable std::atomic<uint64_t> coalesce_jobs{0};
    mutable std::atomic<uint64_t> preadv_calls{0};
    mutable std::atomic<uint64_t> preadv_bytes{0};
    bool enabled = false;
    bool coalesce_enabled = false;

    static uint64_t wall_now() noexcept {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    static bool cpu_now(uint64_t& ns) noexcept {
#if defined(__linux__)
        timespec ts{};
        if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts) != 0 || ts.tv_sec < 0 || ts.tv_nsec < 0) return false;
        ns = (uint64_t) ts.tv_sec * 1000000000ull + (uint64_t) ts.tv_nsec;
        return true;
#else
        (void) ns;
        return false;
#endif
    }
    void record(StagerWaitKind kind, uint64_t wall_ns, bool cpu_ok, uint64_t cpu_ns) const noexcept {
        Stat& s = stats[(size_t) kind];
        s.count.fetch_add(1, std::memory_order_relaxed);
        s.wall_ns.fetch_add(wall_ns, std::memory_order_relaxed);
        if (cpu_ok) s.cpu_ns.fetch_add(cpu_ns, std::memory_order_relaxed);
        else s.cpu_unavailable.fetch_add(1, std::memory_order_relaxed);
    }
    void note_pread_call(uint64_t returned, bool failed) const noexcept {
        ProducerStat& s = producer[(size_t) StagerProducerKind::Pread];
        s.calls.fetch_add(1, std::memory_order_relaxed);
        if (returned) s.bytes.fetch_add(returned, std::memory_order_relaxed);
        if (failed) s.failures.fetch_add(1, std::memory_order_relaxed);
    }
    void note_fallback(StagerProducerKind kind, uint64_t bytes) const noexcept {
        ProducerStat& s = producer[(size_t) kind];
        s.fallback.fetch_add(1, std::memory_order_relaxed);
        if (bytes) s.bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
    void record_producer(StagerProducerKind kind, uint64_t wall_ns, bool cpu_ok, uint64_t cpu_ns,
                         uint64_t count = 1, uint64_t bytes = 0) const noexcept {
        ProducerStat& s = producer[(size_t) kind];
        s.count.fetch_add(count, std::memory_order_relaxed);
        s.wall_ns.fetch_add(wall_ns, std::memory_order_relaxed);
        if (bytes) s.bytes.fetch_add(bytes, std::memory_order_relaxed);
        if (cpu_ok) s.cpu_ns.fetch_add(cpu_ns, std::memory_order_relaxed);
        else s.cpu_unavailable.fetch_add(count, std::memory_order_relaxed);
    }
    void record_submit_gap(uint64_t wall_ns) const noexcept {
        ProducerStat& s = producer[(size_t) StagerProducerKind::SubmitGap];
        s.count.fetch_add(1, std::memory_order_relaxed);
        s.wall_ns.fetch_add(wall_ns, std::memory_order_relaxed);
    }
    void note_coalesce_eligible() const noexcept {
        coalesce_eligible_jobs.fetch_add(1, std::memory_order_relaxed);
    }
    void note_coalesce_job() const noexcept {
        coalesce_jobs.fetch_add(1, std::memory_order_relaxed);
    }
    void note_preadv_calls(uint64_t calls, uint64_t bytes) const noexcept {
        if (calls) preadv_calls.fetch_add(calls, std::memory_order_relaxed);
        if (bytes) preadv_bytes.fetch_add(bytes, std::memory_order_relaxed);
    }
    std::string format() const {
        if (!enabled) return {};
        static const char* const names[kKinds] = {"ring", "dma_event", "ready", "finish"};
        std::string out;
        auto cpu_text = [](char* buf, size_t cap, uint64_t n, uint64_t wall, uint64_t cpu, uint64_t unknown) {
            if (n == 0) std::snprintf(buf, cap, "count:0");
            else if (unknown == 0)
                std::snprintf(buf, cap, "count:%llu wall_ms:%.3f cpu_ms:%.3f",
                              (unsigned long long) n, (double) wall / 1e6, (double) cpu / 1e6);
            else if (unknown >= n)
                std::snprintf(buf, cap, "count:%llu wall_ms:%.3f cpu:unknown",
                              (unsigned long long) n, (double) wall / 1e6);
            else
                std::snprintf(buf, cap, "count:%llu wall_ms:%.3f cpu_ms:%.3f cpu_unavailable:%llu",
                              (unsigned long long) n, (double) wall / 1e6, (double) cpu / 1e6,
                              (unsigned long long) unknown);
        };
        for (size_t i = 0; i < kKinds; ++i) {
            const Stat& s = stats[i];
            char body[220], buf[280];
            cpu_text(body, sizeof body, s.count.load(std::memory_order_relaxed), s.wall_ns.load(std::memory_order_relaxed),
                     s.cpu_ns.load(std::memory_order_relaxed), s.cpu_unavailable.load(std::memory_order_relaxed));
            std::snprintf(buf, sizeof buf, "%s=%s", names[i], body);
            if (!out.empty()) out += ' ';
            out += buf;
        }
        static const char* const pnames[kProducerKinds] = {"pread", "host_memcpy", "willneed", "submit_gap"};
        for (size_t i = 0; i < kProducerKinds; ++i) {
            const ProducerStat& s = producer[i];
            const uint64_t n = s.count.load(std::memory_order_relaxed);
            const uint64_t wall = s.wall_ns.load(std::memory_order_relaxed);
            const uint64_t cpu = s.cpu_ns.load(std::memory_order_relaxed);
            const uint64_t unknown = s.cpu_unavailable.load(std::memory_order_relaxed);
            const uint64_t calls = s.calls.load(std::memory_order_relaxed);
            const uint64_t bytes = s.bytes.load(std::memory_order_relaxed);
            const uint64_t failures = s.failures.load(std::memory_order_relaxed);
            const uint64_t fallback = s.fallback.load(std::memory_order_relaxed);
            char buf[300];
            if (i == (size_t) StagerProducerKind::SubmitGap) {
                const double avg = n ? (double) wall / (double) n / 1e6 : 0.0;
                std::snprintf(buf, sizeof buf, "%s=count:%llu wall_ms:%.3f avg_ms:%.3f", pnames[i],
                              (unsigned long long) n, (double) wall / 1e6, avg);
            } else {
                char body[220];
                cpu_text(body, sizeof body, n, wall, cpu, unknown);
                if (i == (size_t) StagerProducerKind::Pread)
                    std::snprintf(buf, sizeof buf, "%s calls:%llu bytes:%llu fail:%llu fallback:%llu %s", pnames[i],
                                  (unsigned long long) calls, (unsigned long long) bytes,
                                  (unsigned long long) failures, (unsigned long long) fallback, body);
                else
                    std::snprintf(buf, sizeof buf, "%s bytes:%llu %s", pnames[i], (unsigned long long) bytes, body);
            }
            if (!out.empty()) out += ' ';
            out += buf;
        }
        if (coalesce_enabled) {
            const uint64_t calls = producer[(size_t) StagerProducerKind::Pread].calls.load(std::memory_order_relaxed) +
                                   preadv_calls.load(std::memory_order_relaxed);
            const uint64_t bytes = producer[(size_t) StagerProducerKind::Pread].bytes.load(std::memory_order_relaxed) +
                                   preadv_bytes.load(std::memory_order_relaxed);
            char buf[300];
            std::snprintf(buf, sizeof buf,
                          "coalesce=eligible:%llu coalesced:%llu preadv_calls:%llu preadv_bytes:%llu io_calls:%llu io_bytes:%llu",
                          (unsigned long long) coalesce_eligible_jobs.load(std::memory_order_relaxed),
                          (unsigned long long) coalesce_jobs.load(std::memory_order_relaxed),
                          (unsigned long long) preadv_calls.load(std::memory_order_relaxed),
                          (unsigned long long) preadv_bytes.load(std::memory_order_relaxed),
                          (unsigned long long) calls, (unsigned long long) bytes);
            if (!out.empty()) out += ' ';
            out += buf;
        }
        return out;
    }
};

class StagerWaitScope {
public:
    StagerWaitScope(const StagerWaitProfile& profile, StagerWaitKind kind) noexcept
        : profile_(profile), kind_(kind) {
        if (!profile_.enabled) return;
        active_ = true;
        wall_start_ = StagerWaitProfile::wall_now();
        cpu_ok_ = StagerWaitProfile::cpu_now(cpu_start_);
    }
    StagerWaitScope(const StagerWaitScope&) = delete;
    StagerWaitScope& operator=(const StagerWaitScope&) = delete;
    ~StagerWaitScope() { finish(); }

private:
    void finish() noexcept {
        if (!active_) return;
        const uint64_t wall_end = StagerWaitProfile::wall_now();
        uint64_t cpu_end = 0;
        const bool end_ok = StagerWaitProfile::cpu_now(cpu_end);
        const bool cpu_ok = cpu_ok_ && end_ok && cpu_end >= cpu_start_;
        profile_.record(kind_, wall_end >= wall_start_ ? wall_end - wall_start_ : 0, cpu_ok,
                        cpu_ok ? cpu_end - cpu_start_ : 0);
        active_ = false;
    }
    const StagerWaitProfile& profile_;
    StagerWaitKind kind_;
    bool active_ = false;
    bool cpu_ok_ = false;
    uint64_t wall_start_ = 0, cpu_start_ = 0;
};

class StagerProducerScope {
public:
    StagerProducerScope(const StagerWaitProfile& profile, StagerProducerKind kind) noexcept
        : profile_(profile), kind_(kind) {
        if (!profile_.enabled) return;
        active_ = true;
        wall_start_ = StagerWaitProfile::wall_now();
        cpu_ok_ = StagerWaitProfile::cpu_now(cpu_start_);
    }
    StagerProducerScope(const StagerProducerScope&) = delete;
    StagerProducerScope& operator=(const StagerProducerScope&) = delete;
    ~StagerProducerScope() { finish(); }
    void set_bytes(uint64_t bytes) noexcept { bytes_ = bytes; }
private:
    void finish() noexcept {
        if (!active_) return;
        const uint64_t wall_end = StagerWaitProfile::wall_now();
        uint64_t cpu_end = 0;
        const bool end_ok = StagerWaitProfile::cpu_now(cpu_end);
        const bool cpu_ok = cpu_ok_ && end_ok && cpu_end >= cpu_start_;
        profile_.record_producer(kind_, wall_end >= wall_start_ ? wall_end - wall_start_ : 0, cpu_ok,
                                 cpu_ok ? cpu_end - cpu_start_ : 0, 1, bytes_);
        active_ = false;
    }
    const StagerWaitProfile& profile_;
    StagerProducerKind kind_;
    bool active_ = false, cpu_ok_ = false;
    uint64_t wall_start_ = 0, cpu_start_ = 0, bytes_ = 0;
};

}  // namespace basalt::prefill
