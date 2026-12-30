#pragma once
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
namespace basalt::core::phase_shadow {
// Optional single-slot synthetic profiling only. Logs contain pair IDs, byte sizes, and clocks, never token IDs.
inline uint64_t now() noexcept { return (uint64_t)std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline std::atomic<const void*> owner{nullptr};
inline std::atomic<uint64_t> window_seq{0}, active_window{0};
inline uint64_t current(const void* d) noexcept { return owner.load(std::memory_order_acquire)==d ? active_window.load(std::memory_order_relaxed) : 0; }
struct Scope {
    const void* d=nullptr;
    uint64_t id=0;
    explicit Scope(bool enabled,const void* dispatch,int64_t pos) noexcept {
        if (!enabled || !dispatch) return;
        const void* expected=nullptr;
        // Claim before publishing the window number. An overlapping observer must never overwrite an active ID.
        if (!owner.compare_exchange_strong(expected,this,std::memory_order_acq_rel,std::memory_order_relaxed)) return;
        id=window_seq.fetch_add(1,std::memory_order_relaxed)+1;
        active_window.store(id,std::memory_order_relaxed);
        d=dispatch;
        owner.store(dispatch,std::memory_order_release);
        std::fprintf(stderr,"phase_shadow begin w=%llu pos=%lld ns=%llu\n",(unsigned long long)id,(long long)pos,(unsigned long long)now());
    }
    Scope(const Scope&)=delete;Scope& operator=(const Scope&)=delete;
    void finish(bool ok,int64_t layers) noexcept {
        if (!id) return;
        const void* expected=d;
        if (!owner.compare_exchange_strong(expected,nullptr,std::memory_order_acq_rel,std::memory_order_relaxed)) ok=false;
        std::fprintf(stderr,"phase_shadow end w=%llu layers=%lld ok=%d ns=%llu\n",(unsigned long long)id,(long long)layers,int(ok),(unsigned long long)now());id=0;
    }
    ~Scope(){ finish(false,-1); }
};
struct FileJob { uint64_t need,bytes;int32_t expert; };
inline void file_job(uint64_t w,int64_t layer,const FileJob& j) noexcept {
    if(!w||j.expert<0||!j.need||!j.bytes)return;
    std::fprintf(stderr,"phase_shadow demand w=%llu layer=%lld e=%d bytes=%llu ns=%llu\n",(unsigned long long)w,(long long)layer,int(j.expert),(unsigned long long)j.bytes,(unsigned long long)j.need);
}
// Native xq plan/landing are host-owned between single-slot decode windows; no changes to the plan or migration.
struct Plan { const void* engine=nullptr;uint64_t id=0; };
inline thread_local Plan plan;
inline std::atomic<uint64_t> plan_seq{0};
}
