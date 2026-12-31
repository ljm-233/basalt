#pragma once
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>

namespace basalt::prefill {
// Sparse timing events on the compute stream. Pre-host -> post-host records
// exposed submission delay; post-host -> post-dependency records stream wait.
// Deterministic buckets within real first/later chunks, not an unbiased estimator.
// Collection is allowed only after the caller's existing successful drain.
struct FusedWaitGpuProfile {
    static constexpr size_t limit = 32;
    struct Entry {
        std::array<cudaEvent_t,3> ev{};
        uint64_t ordinal = 0, host_ns = 0;
        int64_t pos = 0, layer = 0;
        size_t k0 = 0, k1 = 0, rank = 0, cohort = 0;
        unsigned phase = 0;
        float submission_ms = 0, dependency_ms = 0;
    };
    struct Cohort {
        size_t bound = 0, quota = 0, stride = 1, candidates = 0, samples = 0;
        void init(size_t n, size_t q) noexcept {
            bound = n; quota = q;
            if (q) stride = 1 + (n - 1) / q;
        }
        size_t target(size_t start, size_t id) const noexcept {
            const size_t bucket = start / stride;
            if (!bucket) return start; // at least one sample when the stratum is nonempty
            // Mix the bucket ID, not the candidate's position in the other stratum.
            uint64_t h = uint64_t(bucket) * 0x9e3779b97f4a7c15ULL + id;
            h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL; h ^= h >> 27;
            return start + size_t(h % std::min(stride, bound - start));
        }
        bool picks(size_t ordinal, size_t id) const noexcept {
            return quota && ordinal < bound && ordinal == target((ordinal / stride) * stride,id);
        }
        size_t expected(size_t id) const noexcept {
            if (!candidates || !quota) return 0;
            const size_t full = candidates / stride, rem = candidates % stride;
            return full + (rem && target(full * stride,id) < candidates);
        }
    };
    std::array<Entry,limit> entries{};
    std::array<Cohort,2> strata{}; // 0: first chunk of each group in the current window; 1: later
    size_t selected = 0, candidates = 0;
    bool enabled = false, valid = true, collected = false;

    FusedWaitGpuProfile() = default;
    FusedWaitGpuProfile(const FusedWaitGpuProfile&) = delete;
    ~FusedWaitGpuProfile() { (void)release_events(); }

    cudaError_t release_events() noexcept {
        cudaError_t result = cudaSuccess;
        for (auto& x:entries) for (auto& e:x.ev) if (e) {
            const auto r = cudaEventDestroy(e);
            if (r != cudaSuccess && result == cudaSuccess) result = r;
            e = nullptr;
        }
        return result;
    }
    cudaError_t init(size_t first, size_t later) noexcept {
        if ((!first && !later) || enabled) return cudaErrorInvalidValue;
        size_t q0 = std::min(first,limit/2);
        const size_t q1 = std::min(later,limit-q0);
        q0 = std::min(first,limit-q1);
        strata[0].init(first,q0); strata[1].init(later,q1);
        for (size_t i=0;i<q0+q1;++i) for (auto& e:entries[i].ev) {
            // Event creation can surface an earlier asynchronous failure; no drain proof exists here.
            if (const auto r=cudaPeekAtLastError(); r!=cudaSuccess) { valid=false; return r; }
            cudaEvent_t allocated = nullptr;
            const auto r = cudaEventCreate(&allocated);
            if (r != cudaSuccess) {
                valid=false;
                const auto pending = cudaPeekAtLastError();
                return pending != cudaSuccess ? pending : r; // including OOM; never clear the latch
            }
            e=allocated;
        }
        enabled=true;
        return cudaSuccess;
    }
    Entry* choose(int64_t pos,int64_t l,size_t k0,size_t k1,bool first) noexcept {
        if (!enabled || !valid || collected) return nullptr;
        const size_t id = first ? 0 : 1;
        auto& s = strata[id];
        if (s.candidates >= s.bound || k1<=k0 || k1-k0<=32) { valid=false; return nullptr; }
        const size_t rank=s.candidates++, ordinal=candidates++;
        if (!s.picks(rank,id)) return nullptr;
        if (selected>=limit || s.samples>=s.quota) { valid=false; return nullptr; }
        ++s.samples;
        auto& x=entries[selected++];
        x.ordinal=ordinal;x.rank=rank;x.cohort=id;x.pos=pos;x.layer=l;x.k0=k0;x.k1=k1;
        return &x;
    }
    cudaError_t mark(Entry& x,unsigned phase,cudaStream_t stream) noexcept {
        if (!enabled || !valid || phase!=x.phase || phase>=3) {
            valid=false;return cudaSuccess; // internal sample identity, no CUDA call made
        }
        const auto r=cudaEventRecord(x.ev[phase],stream);
        if (r==cudaSuccess) ++x.phase; else valid=false;
        return r;
    }
    cudaError_t collect(size_t expected,size_t expected_first) noexcept {
        if (!enabled || collected) return cudaSuccess;
        collected=true;
        // The caller has already drained compute/copy/history and checked CUDA errors in finish().
        // Do not hide a new pending production failure even if sample accounting is invalid.
        if (const auto r=cudaPeekAtLastError(); r!=cudaSuccess) { valid=false; return r; }
        if (!valid || expected_first > expected || candidates!=expected ||
            strata[0].candidates!=expected_first || strata[1].candidates!=expected-expected_first ||
            strata[0].samples!=strata[0].expected(0) || strata[1].samples!=strata[1].expected(1) ||
            selected!=strata[0].samples+strata[1].samples) {
            valid=false;return cudaSuccess;
        }
        std::array<size_t,2> counts{}, next_rank{};
        for(size_t i=0;i<selected;++i) {
            auto& x=entries[i];
            if(x.cohort>=strata.size() || x.phase!=3 || x.ordinal>=candidates ||
               (i && x.ordinal<=entries[i-1].ordinal) || x.rank>=strata[x.cohort].candidates ||
               x.rank<next_rank[x.cohort] || !strata[x.cohort].picks(x.rank,x.cohort)) {
                valid=false;return cudaSuccess;
            }
            ++counts[x.cohort]; next_rank[x.cohort]=x.rank+1;
            const auto a=cudaEventElapsedTime(&x.submission_ms,x.ev[0],x.ev[1]);
            const auto b=a==cudaSuccess?cudaEventElapsedTime(&x.dependency_ms,x.ev[1],x.ev[2]):a;
            if (b!=cudaSuccess) {
                valid=false;
                const auto pending=cudaPeekAtLastError();
                if (pending!=cudaSuccess) return pending;
                // NotReady after the successful drain, with no pending error, invalidates only timing.
                return b==cudaErrorNotReady?cudaSuccess:b;
            }
            if(!std::isfinite(x.submission_ms) || !std::isfinite(x.dependency_ms) ||
               x.submission_ms<0 || x.dependency_ms<0) {valid=false;return cudaSuccess;}
        }
        if (counts[0]!=strata[0].samples || counts[1]!=strata[1].samples) valid=false;
        return cudaSuccess;
    }
    std::string summary() const {
        if(!collected || !valid)return "fused gpu wait: complete=0 valid=0";
        double a=0,b=0;uint64_t h=0;
        for(size_t i=0;i<selected;++i){a+=entries[i].submission_ms;b+=entries[i].dependency_ms;h+=entries[i].host_ns;}
        char out[512];
        std::snprintf(out,sizeof out,
            "fused gpu wait: complete=1 valid=1 candidates=%llu samples=%llu "
            "first_candidates=%llu later_candidates=%llu first_samples=%llu later_samples=%llu "
            "sampler=deterministic_stratified sampled_host_ns=%llu exposed_submission_ms=%.6f dependency_ms=%.6f",
            (unsigned long long)candidates,(unsigned long long)selected,
            (unsigned long long)strata[0].candidates,(unsigned long long)strata[1].candidates,
            (unsigned long long)strata[0].samples,(unsigned long long)strata[1].samples,
            (unsigned long long)h,a,b);
        return out;
    }
    std::string sample(size_t i) const {
        if(!collected || !valid || i>=selected)return {};
        const auto& x=entries[i];char out[320];
        std::snprintf(out,sizeof out,"fused gpu sample: ordinal=%llu pos=%lld layer=%lld k0=%llu k1=%llu first_chunk=%d rank=%llu host_ns=%llu submission_ms=%.6f dependency_ms=%.6f",
            (unsigned long long)x.ordinal,(long long)x.pos,(long long)x.layer,(unsigned long long)x.k0,(unsigned long long)x.k1,x.cohort==0,
            (unsigned long long)x.rank,(unsigned long long)x.host_ns,x.submission_ms,x.dependency_ms);
        return out;
    }
};
} // namespace basalt::prefill
