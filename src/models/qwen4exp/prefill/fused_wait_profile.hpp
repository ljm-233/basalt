#pragma once
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>

namespace basalt::prefill {
// Host-side serial submission delay, not GPU-idle time. Planned identity is
// committed separately from execution; an incomplete scope yields no totals.
struct FusedWaitProfile {
    struct Key {
        int64_t pos, rows, lb, le;
        bool singleton = false, first_chunk = false;
        bool operator==(const Key&) const = default;
    };
    struct Stat {
        uint64_t calls = 0, ns = 0;
        bool add(uint64_t v) noexcept {
            if (calls == UINT64_MAX || ns > UINT64_MAX - v) return false;
            ++calls; ns += v; return true;
        }
    };
    bool enabled = false, valid = true, sealed = false;
    const char* failure = nullptr;
    std::vector<Key> plan;
    size_t chunks = 0;
    uint64_t stream_chunks = 0, tail_chunks = 0, layers = 0, expected_layers = 0;
    uint64_t singleton_chunks = 0, singleton_rows = 0;
    Stat all, first, group_first, split_candidate;
    uint64_t split_candidate_first = 0;
    std::array<uint64_t, 4> group_hist{};
    Key current{};
    bool streaming = false, open = false, had_batch = false;
    int64_t next_layer = 0, layer = -1;
    int32_t e_end = 0;
    size_t next_k = 0, end_k = 0;

    static uint64_t wall_now() noexcept {
        return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    void invalidate(const char* why) noexcept { if (valid) failure = why; valid = false; }
    bool chunk_done() const noexcept {
        return !open && (!streaming || next_layer == current.le);
    }
    void begin_chunk(Key k, bool stream, bool grouped) noexcept {
        if (!enabled) return;
        if (sealed || !chunk_done() || chunks >= plan.size() ||
            !(k == plan[chunks]) || !grouped || k.singleton || k.rows <= 0 || k.lb < 0 || k.le <= k.lb) {
            invalidate("chunk_identity"); return;
        }
        ++chunks; current = k; streaming = stream; next_layer = k.lb;
        if (stream) { ++stream_chunks; expected_layers += (uint64_t)(k.le - k.lb); }
        else ++tail_chunks;
    }
    // Singleton takes the original non-grouped path and is excluded only after
    // successful completion. Its exact planned identity is still mandatory.
    void skip_singleton(Key k) noexcept {
        if (!enabled) return;
        if (sealed || !chunk_done() || chunks >= plan.size() ||
            !(k == plan[chunks]) || !k.singleton || k.rows <= 0 || k.lb < 0 || k.le <= k.lb) {
            invalidate("singleton_identity"); return;
        }
        ++chunks; current = k; streaming = false; next_layer = k.le;
        ++singleton_chunks; singleton_rows += (uint64_t)k.rows;
    }
    void begin_layer(int64_t l, size_t k0, size_t kend) noexcept {
        if (!enabled) return;
        if (!valid || sealed || !streaming || open || l != next_layer ||
            l < current.lb || l >= current.le || kend < k0) {
            invalidate("layer_identity"); return;
        }
        open = true; layer = l; next_k = k0; end_k = kend; e_end = 0; had_batch = false;
    }
    void wait(int64_t l, int32_t e0, int32_t e1, size_t k0, size_t k1,
              uint64_t t0, uint64_t t1, bool ok) noexcept {
        if (!enabled) return;
        if (!valid || !open || l != layer || e0 < e_end || e1 <= e0 || e1 > 256 ||
            k0 != next_k || k1 <= k0 || k1 > end_k ||
            k1 - k0 > (size_t)(e1 - e0) || t1 < t0 || !ok) {
            invalidate("batch_identity_or_failure"); return;
        }
        next_k = k1; e_end = e1;
        const uint64_t ns = t1 - t0;
        if (!all.add(ns)) invalidate("overflow");
        if (!had_batch) {
            had_batch = true;
            if (!first.add(ns)) invalidate("overflow");
            if (l == current.lb) {
                if (!group_first.add(ns)) invalidate("overflow");
                const size_t n = k1 - k0;
                ++group_hist[n <= 32 ? 0 : n <= 64 ? 1 : n <= 85 ? 2 : 3];
                if (n > 32) {
                    if (!split_candidate.add(ns)) invalidate("overflow");
                    else if (current.first_chunk) ++split_candidate_first;
                }
            }
        }
    }
    void end_layer(int64_t l, bool ok) noexcept {
        if (!enabled) return;
        if (!valid || !open || l != layer || next_k != end_k || !ok) {
            invalidate("layer_incomplete"); open = false; return;
        }
        open = false; ++layers; ++next_layer;
    }
    bool seal() noexcept {
        if (!enabled || sealed) return sealed && valid;
        sealed = true;
        if (!chunk_done() || chunks != plan.size() || !stream_chunks ||
            layers != expected_layers) invalidate("scope_incomplete");
        return valid;
    }
    std::string format() const {
        if (!enabled || !sealed) return {};
        if (!valid) return std::string("fused wait host: complete=0 valid=0 reason=") +
            (failure ? failure : "unknown") + " gpu_time=unknown";
        char b[1024];
        std::snprintf(b,sizeof b,
            "fused wait host: complete=1 valid=1 chunks=%llu/%llu stream_chunks=%llu tail_chunks=%llu layers=%llu/%llu "
            "singleton_excluded=%llu singleton_rows=%llu batch_calls=%llu wait_ns=%llu first_calls=%llu first_ns=%llu group_first_calls=%llu group_first_ns=%llu "
            "split_candidate_calls=%llu split_candidate_ns=%llu split_first_calls=%llu split_later_calls=%llu "
            "group_first_hist=%llu,%llu,%llu,%llu "
            "wait_scope=host_wait_issued_not_gpu_idle gpu_time=unknown",
            (unsigned long long)chunks, (unsigned long long)plan.size(),
            (unsigned long long)stream_chunks,(unsigned long long)tail_chunks,
            (unsigned long long)layers,(unsigned long long)expected_layers,
            (unsigned long long)singleton_chunks,(unsigned long long)singleton_rows,
            (unsigned long long)all.calls,(unsigned long long)all.ns,
            (unsigned long long)first.calls,(unsigned long long)first.ns,
            (unsigned long long)group_first.calls,(unsigned long long)group_first.ns,
            (unsigned long long)split_candidate.calls,(unsigned long long)split_candidate.ns,
            (unsigned long long)split_candidate_first,
            (unsigned long long)(split_candidate.calls-split_candidate_first),
            (unsigned long long)group_hist[0],(unsigned long long)group_hist[1],
            (unsigned long long)group_hist[2],(unsigned long long)group_hist[3]);
        return b;
    }
};
class FusedWaitLayer {
    FusedWaitProfile* profile_;
    int64_t layer_;
    bool ok_ = false;
public:
    FusedWaitLayer(FusedWaitProfile* p,int64_t l,size_t k0,size_t kend) noexcept:profile_(p),layer_(l) {
        if (p) p->begin_layer(l,k0,kend);
    }
    FusedWaitLayer(const FusedWaitLayer&)=delete;
    FusedWaitLayer& operator=(const FusedWaitLayer&)=delete;
    ~FusedWaitLayer() { if (profile_) profile_->end_layer(layer_,ok_); }
    void succeed() noexcept { ok_=true; }
};
} // namespace basalt::prefill
