#pragma once
#include <cuda_runtime.h>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::prefill {
// Sparse timing events on the compute stream. Pre-host -> post-host records
// exposed submission delay; post-host -> post-dependency records stream wait.
// Collection is allowed only after the caller's existing successful drain.
struct FusedWaitGpuProfile {
    static constexpr size_t limit = 32;
    struct Entry {
        std::array<cudaEvent_t,3> ev{};
        uint64_t ordinal = 0, host_ns = 0;
        int64_t pos = 0, layer = 0;
        size_t k0 = 0, k1 = 0;
        unsigned phase = 0;
        float submission_ms = 0, dependency_ms = 0;
    };
    std::array<Entry,limit> entries{};
    size_t stride = 1, selected = 0, candidates = 0;
    bool enabled = false, valid = true, collected = false;

    FusedWaitGpuProfile() = default;
    FusedWaitGpuProfile(const FusedWaitGpuProfile&) = delete;
    ~FusedWaitGpuProfile() {
        for (auto& x:entries) for (cudaEvent_t e:x.ev) if (e) (void)cudaEventDestroy(e);
    }
    cudaError_t init(size_t group_chunks) noexcept {
        if (!group_chunks || enabled) return cudaErrorInvalidValue;
        stride = 1 + (group_chunks - 1) / limit;
        for (auto& x:entries) for (auto& e:x.ev)
            if (const auto r=cudaEventCreate(&e); r!=cudaSuccess) { valid=false; return r; }
        enabled=true; return cudaSuccess;
    }
    Entry* choose(int64_t pos,int64_t l,size_t k0,size_t k1) noexcept {
        if (!enabled || !valid || collected) return nullptr;
        const size_t i=candidates++;
        if (i%stride) return nullptr;
        if (selected>=limit || k1<=k0 || k1-k0<=32) { valid=false; return nullptr; }
        auto& x=entries[selected++];
        x.ordinal=i;x.pos=pos;x.layer=l;x.k0=k0;x.k1=k1;return &x;
    }
    cudaError_t mark(Entry& x,unsigned phase,cudaStream_t stream) noexcept {
        if (!enabled || !valid || phase!=x.phase || phase>=3) {
            valid=false;return cudaErrorInvalidValue;
        }
        const auto r=cudaEventRecord(x.ev[phase],stream);
        if (r==cudaSuccess) ++x.phase; else valid=false;
        return r;
    }
    bool collect(size_t expected) noexcept {
        if (!enabled || collected) return false;
        collected=true;
        const size_t want=expected ? (1+(expected-1)/stride) : 0;
        if (!valid || candidates!=expected || selected!=want) {valid=false;return false;}
        for(size_t i=0;i<selected;++i) {
            auto& x=entries[i];
            if(x.phase!=3 || x.ordinal!=i*stride ||
               cudaEventElapsedTime(&x.submission_ms,x.ev[0],x.ev[1])!=cudaSuccess ||
               cudaEventElapsedTime(&x.dependency_ms,x.ev[1],x.ev[2])!=cudaSuccess ||
               !std::isfinite(x.submission_ms) || !std::isfinite(x.dependency_ms) ||
               x.submission_ms<0 || x.dependency_ms<0) {valid=false;return false;}
        }
        return true;
    }
    std::string summary() const {
        if(!collected || !valid)return "fused gpu wait: complete=0 valid=0";
        double a=0,b=0;uint64_t h=0;
        for(size_t i=0;i<selected;++i){a+=entries[i].submission_ms;b+=entries[i].dependency_ms;h+=entries[i].host_ns;}
        char out[320];
        std::snprintf(out,sizeof out,
            "fused gpu wait: complete=1 valid=1 candidates=%llu samples=%llu stride=%llu sampled_host_ns=%llu exposed_submission_ms=%.6f dependency_ms=%.6f",
            (unsigned long long)candidates,(unsigned long long)selected,(unsigned long long)stride,(unsigned long long)h,a,b);
        return out;
    }
    std::string sample(size_t i) const {
        if(!collected || !valid || i>=selected)return {};
        const auto& x=entries[i];char out[320];
        std::snprintf(out,sizeof out,"fused gpu sample: ordinal=%llu pos=%lld layer=%lld k0=%llu k1=%llu host_ns=%llu submission_ms=%.6f dependency_ms=%.6f",
            (unsigned long long)x.ordinal,(long long)x.pos,(long long)x.layer,(unsigned long long)x.k0,(unsigned long long)x.k1,(unsigned long long)x.host_ns,x.submission_ms,x.dependency_ms);
        return out;
    }
};
} // namespace basalt::prefill
