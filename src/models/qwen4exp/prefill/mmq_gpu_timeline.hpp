#pragma once

#include <array>
#include <cmath>
#include <cstdint>
#include <string>
#include <cuda_runtime.h>
#include "basalt/log.hpp"

namespace basalt::prefill::detail {
// First 16 eligible groups per prefill Run, not a representative aggregate.
// All timestamps are marker intervals, not whole-device idle time.
struct MmqGpuTimeline {
    static constexpr size_t cap = 16;
    enum Mark : size_t { Open, Ready, Done, CopyOpen, CopyReady, Copy, Count };
    struct Sample {
        std::array<cudaEvent_t, Count> event{};
        int64_t pos = 0, layer = 0;
        size_t group = 0;
        int last_file = -1;
        uint64_t host_begin = 0, host_ready = 0;
        unsigned recorded = 0;
        bool slot_reuse = false;
    };
    std::array<Sample, cap> samples{};
    size_t seen = 0, used = 0;
    inline static thread_local MmqGpuTimeline* active = nullptr;
    inline static thread_local Sample* copy_sample = nullptr;
    struct Bind {
        MmqGpuTimeline* prior = active;
        Sample* prior_copy = copy_sample;
        explicit Bind(MmqGpuTimeline* owner) noexcept { active = owner; copy_sample = nullptr; }
        Bind(const Bind&) = delete;
        Bind& operator=(const Bind&) = delete;
        ~Bind() { active = prior; copy_sample = prior_copy; }
    };
    struct CopyBind {
        Sample* prior = copy_sample;
        explicit CopyBind(Sample* sample) noexcept { copy_sample = active ? sample : nullptr; }
        CopyBind(const CopyBind&) = delete;
        CopyBind& operator=(const CopyBind&) = delete;
        ~CopyBind() { copy_sample = prior; }
    };
    MmqGpuTimeline() = default;
    MmqGpuTimeline(const MmqGpuTimeline&) = delete;
    MmqGpuTimeline& operator=(const MmqGpuTimeline&) = delete;
    ~MmqGpuTimeline() {
        for (const auto& s : samples)
            for (auto e : s.event) if (e) (void) cudaEventDestroy(e);
    }
    static bool checked(cudaError_t status, std::string& err) {
        if (status == cudaSuccess) return true;
        err = std::string("prefill: MMQ GPU timeline: ") + cudaGetErrorString(status);
        return false;
    }
    bool init(std::string& err) {
        for (auto& s : samples)
            for (auto& e : s.event)
                if (!checked(cudaEventCreate(&e), err)) return false;
        return true;
    }
    Sample* reserve(int64_t pos, int64_t layer, size_t group, int last_file) noexcept {
        ++seen;
        if (used == cap) return nullptr;
        auto& s = samples[used++];
        s.pos = pos; s.layer = layer; s.group = group; s.last_file = last_file;
        return &s;
    }
    static bool mark(Sample& s, Mark which, cudaStream_t stream, std::string& err) {
        const unsigned bit = 1u << which;
        if (s.recorded & bit) { err = "prefill: duplicate MMQ timeline mark"; return false; }
        if (!checked(cudaEventRecord(s.event[which], stream), err)) return false;
        s.recorded |= bit;
        return true;
    }
    bool report(std::string& err) const {
        for (size_t i = 0; i < used; ++i) {
            const auto& s = samples[i];
            const unsigned expected = (1u << Open) | (1u << Ready) | (1u << Done) |
                                      (s.last_file >= 0 ? ((1u << CopyOpen) | (1u << CopyReady) | (1u << Copy)) : 0u);
            if (s.recorded != expected || s.host_ready < s.host_begin) {
                err = "prefill: incomplete MMQ GPU timeline"; return false;
            }
            float pre = 0, body = 0, copy_offset = 0, slot_span = 0, copy_span = 0;
            if (!checked(cudaEventElapsedTime(&pre, s.event[Open], s.event[Ready]), err) ||
                !checked(cudaEventElapsedTime(&body, s.event[Ready], s.event[Done]), err) ||
                (s.last_file >= 0 &&
                 (!checked(cudaEventElapsedTime(&copy_offset, s.event[Open], s.event[Copy]), err) ||
                  !checked(cudaEventElapsedTime(&slot_span, s.event[CopyOpen], s.event[CopyReady]), err) ||
                  !checked(cudaEventElapsedTime(&copy_span, s.event[CopyReady], s.event[Copy]), err)))) return false;
            if (!std::isfinite(pre) || pre < 0 || !std::isfinite(body) || body < 0 || !std::isfinite(copy_offset) ||
                !std::isfinite(slot_span) || slot_span < 0 || !std::isfinite(copy_span) || copy_span < 0) {
                err = "prefill: invalid MMQ GPU timeline interval"; return false;
            }
            basalt::log::info("basalt prefill", "mmq_gpu_timeline pos=%lld layer=%lld group=%zu host_pre_ms=%.6f "
                              "stream_pre_ms=%.6f stream_body_ms=%.6f copy_known=%d copy_offset_ms=%.6f "
                              "slot_reuse=%d slot_span_ms=%.6f copy_span_ms=%.6f",
                              (long long) s.pos, (long long) s.layer, s.group,
                              (s.host_ready - s.host_begin) / 1e6, (double) pre, (double) body,
                              int(s.last_file >= 0), (double) copy_offset, int(s.slot_reuse),
                              (double) slot_span, (double) copy_span);
        }
        basalt::log::info("basalt prefill", "mmq_gpu_timeline complete sampled=%zu eligible=%zu cap=%zu", used, seen, cap);
        return true;
    }
};
}  // namespace basalt::prefill::detail
