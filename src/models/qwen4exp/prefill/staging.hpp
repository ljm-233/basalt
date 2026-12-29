#pragma once

#include "common.hpp"
#include "basalt/models/qwen4exp/prefill/prefill.hpp"
#include "basalt/models/qwen4exp/decode/mtp.hpp"
#include "basalt/core/progress.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/kernels/cpu/expert_layout.hpp"
#include "basalt/models/qwen4exp/geometry.hpp"
#include "basalt/kernels/cpu/pool.hpp"
#include "basalt/models/qwen4exp/decode/layer.hpp"
#include "basalt/models/qwen4exp/decode/native_head.hpp"
#include "basalt/core/peer_experts.hpp"
#include "basalt/platform/file.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/log.hpp"
#include <algorithm>
#include <atomic>
#include <cstring>
#include <thread>
#include <utility>
#include <vector>
#include <memory>
#include <mutex>
#include <condition_variable>
#include <cerrno>
#include <optional>
#include "stager_wait_profile.hpp"
#include "stager_preadv.hpp"
#include "stager_ready_wait.hpp"

namespace basalt::prefill {
using namespace detail;

// The experts the arena could not pin are copied into pinned buffers by these threads, ahead of the launches.  Copied
// in line by the launching thread they would leave the GPU without queued work while each memcpy runs.  Job j - a layer's
// j-th unpinned expert, in launch order - lands in host buffer j % kRing, which is free again once the DMA of job
// j - kRing (recorded by the launching thread, `issued`) is done.
struct Stager {
    // the pinned ring's depth: how far the host copies can run ahead of the DMAs of the unpinned experts' blobs
    int kRing = 32;
    // how many jobs ahead of the one being copied the OS is asked to read from the file
    static constexpr size_t kAhead = 64;
    // a job whose bytes are only in the model file (fd >= 0) is read into the buffer with pread at `off`; the others
    // are copied from `src`
    struct Job { const uint8_t* src; size_t bytes; int fd = -1; uint64_t off = 0; };
    // reader threads for the file-backed jobs: each blocks in its read, so the threads are the reads in flight
    static constexpr int kIoThreads = 16;
    std::vector<uint8_t*> buf;
    std::vector<char> pinned;
    std::vector<std::vector<uint8_t>> pageable;   // the fallback when no more RAM can be pinned
    std::vector<cudaEvent_t> dma_done;
    std::vector<Job> jobs;
    std::unique_ptr<std::atomic<int>[]> ready;
    size_t ready_cap = 0;
    // Producer diagnostics only (allocated/written when stager_wait_profile=1).
    std::unique_ptr<std::atomic<uint64_t>[]> ready_published_ns;
    size_t ready_published_cap = 0;
    int max_io_threads = kStagerIoThreadsDefault;
    // gen << 32 | n << 16 | next index: a claim is a CAS on the generation it woke for (a thread late from the
    // previous layer can never take a job of this one)
    std::atomic<uint64_t> head{0};
    std::atomic<int> issued{0}, active{0};
    std::atomic<bool> abort{false};
    std::atomic<cudaError_t> failure{cudaSuccess};
    // Only the issuer arms this; only the owner after the issuer has joined can drain it.
    std::atomic<cudaStream_t> pending_copy{nullptr};
    uint32_t gen = 0;
    bool quit = false;
    std::mutex mu;
    std::condition_variable cv;
    std::vector<std::thread> threads;
    int device = -1;
    StagerWaitProfile wait_profile;
    bool ready_wait = false;
    mutable std::mutex ready_mu;
    mutable std::condition_variable ready_cv;
    int coalesce = 1;
    std::shared_ptr<const std::vector<uint8_t>> group_len; // immutable generation snapshot; published under mu

    bool init(size_t blob_bytes, int nthreads, bool blocking_sync = false) {
        wait_profile.enabled = basalt::core::exp_flag("stager_wait_profile", 0) == 1.0;
        ready_wait = basalt::core::exp_flag("stager_ready_wait", 0) == 1.0;
        coalesce = resolve_stager_coalesce(basalt::core::exp_flag("stager_coalesce", 1));
        wait_profile.coalesce_enabled = coalesce == 2;
        max_io_threads = resolve_stager_io_threads(
            basalt::core::exp_flag("stager_io_threads", (double) kStagerIoThreadsDefault), nthreads);
        cudaGetDevice(&device);
        const unsigned event_flags = cudaEventDisableTiming | (blocking_sync ? cudaEventBlockingSync : 0u);
        buf.assign((size_t) kRing, nullptr);
        pinned.assign((size_t) kRing, 0);
        dma_done.assign((size_t) kRing, nullptr);
        pageable.resize(kRing);
        for (int i = 0; i < kRing; ++i) {
            pinned[i] = cudaHostAlloc((void**) &buf[i], blob_bytes, cudaHostAllocDefault) == cudaSuccess;
            if (!pinned[i]) {
                cudaGetLastError();
                pageable[(size_t) i].resize(blob_bytes);
                buf[i] = pageable[(size_t) i].data();
            }
            if (cudaEventCreateWithFlags(&dma_done[i], event_flags) != cudaSuccess) return false;
        }
        for (int t = 0; t < nthreads; ++t) threads.emplace_back([this] { work(); });
        return true;
    }
    ~Stager() {
        require_no_dma("destroying host staging with an unconfirmed copy");
        finish();
        { std::lock_guard<std::mutex> lk(mu); quit = true; }
        cv.notify_all();
        for (auto& t : threads) t.join();
        const core::OnDevice od(device);
        for (size_t i = 0; i < dma_done.size(); ++i)
            if (dma_done[i]) cudaEventDestroy(dma_done[i]);
        for (size_t i = 0; i < buf.size(); ++i)
            if (buf[i] && i < pinned.size() && pinned[i]) cudaFreeHost(buf[i]);
        if (wait_profile.enabled) {
            // Optional telemetry must never terminate cleanup on allocation or logging failure.
            try {
                const std::string line = wait_profile.format();
                if (!line.empty()) basalt::log::info("basalt prefill", "stager wait profile: %s", line.c_str());
            } catch (...) {}
        }
    }
    cudaError_t first_error() const { return failure.load(std::memory_order_acquire); }

    cudaStream_t armed_copy() const { return pending_copy.load(std::memory_order_acquire); }
    bool guarded_drain() const { return armed_copy() != nullptr || first_error() != cudaSuccess; }
    [[noreturn]] static void stop_dma(const char* why) {
        basalt::log::error("basalt prefill", "expert host staging: %s", why);
        core::end_engine(1);
    }
    void require_no_dma(const char* why) const {
        if (armed_copy()) stop_dma(why);
    }
    void require_copy_stream(cudaStream_t copy) const {
        if (const cudaStream_t armed = armed_copy(); armed && armed != copy)
            stop_dma("copy stream changed while host DMA ownership was unconfirmed");
    }
    // Set before attempting an upload, even if that API later reports an error.
    void arm_copy(cudaStream_t copy) {
        if (!copy) stop_dma("missing host staging copy stream");
        const cudaStream_t armed = armed_copy();
        if (armed && armed != copy) stop_dma("host staging cannot submit on a second copy stream");
        if (!armed) pending_copy.store(copy, std::memory_order_release);
    }
    void note_copy_error(cudaStream_t copy, cudaError_t error) {
        if (error != cudaSuccess && armed_copy()) {
            require_copy_stream(copy);
            latch_error(error);
        }
    }
    // Never infer completion from an event/query, a worker finishing, or a failed sync.
    cudaError_t sync_copy(cudaStream_t copy) {
        require_copy_stream(copy);
        const cudaError_t st = cudaStreamSynchronize(copy);
        if (st == cudaSuccess) pending_copy.store(nullptr, std::memory_order_release);
        else note_copy_error(copy, st);
        return st;
    }

    // A failed event does not prove that the old DMA released its host bytes. Never reuse this Stager.
    cudaError_t latch_error(cudaError_t error) {
        cudaError_t expected = cudaSuccess;
        failure.compare_exchange_strong(expected, error, std::memory_order_acq_rel);
        abort.store(true, std::memory_order_release);
        if (ready_wait) ready_cv.notify_all();
        return first_error();
    }

    cudaError_t status(const std::atomic<bool>* stop) const {
        if (const cudaError_t e = first_error(); e != cudaSuccess) return e;
        if (abort.load(std::memory_order_acquire) || (stop && stop->load(std::memory_order_acquire))) {
            const cudaError_t e = first_error();  // an observed failure-triggered abort carries its original error
            return e != cudaSuccess ? e : cudaErrorNotReady;
        }
        return cudaSuccess;
    }

    struct Claimed { int j = -1; int count = 0; };
    Claimed claim_group(uint32_t g, const std::vector<uint8_t>& groups) {
        const GroupClaim c = claim_group_cas(head, g, coalesce, groups);
        return {c.j, c.count};
    }
    bool prepare_strict(int j) {
        const int b = j % kRing;
        if (j >= kRing) {
            if (wait_profile.enabled) {
                if (!abort.load(std::memory_order_acquire) && issued.load(std::memory_order_acquire) <= j - kRing) {
                    StagerWaitScope scope(wait_profile, StagerWaitKind::Ring);
                    while (!abort.load(std::memory_order_acquire) && issued.load(std::memory_order_acquire) <= j - kRing)
                        std::this_thread::yield();
                }
            } else {
                while (!abort.load(std::memory_order_acquire) && issued.load(std::memory_order_acquire) <= j - kRing)
                    std::this_thread::yield();
            }
        }
        if (abort.load(std::memory_order_acquire)) return false;
        cudaError_t event_status;
        if (wait_profile.enabled) {
            StagerWaitScope scope(wait_profile, StagerWaitKind::DmaEvent);
            event_status = cudaEventSynchronize(dma_done[b]);
        } else {
            event_status = cudaEventSynchronize(dma_done[b]);
        }
        if (event_status != cudaSuccess) latch_error(event_status);
        return !abort.load(std::memory_order_acquire);
    }
    void publish_ready_job(int j) {
        if (!abort.load(std::memory_order_acquire)) {
            if (wait_profile.enabled) ready_published_ns[(size_t) j].store(StagerWaitProfile::wall_now(), std::memory_order_relaxed);
            if (ready_wait) stager_ready_publish(ready[(size_t) j], ready_mu, ready_cv, true);
            else ready[(size_t) j].store(1, std::memory_order_release);
            core::progress_beat();
        }
    }
    void fallback_copy_job(int j) {
        const Job& jb = jobs[(size_t) j];
        if (wait_profile.enabled) {
            wait_profile.note_fallback(StagerProducerKind::Pread, 0);
            StagerProducerScope scope(wait_profile, StagerProducerKind::HostMemcpy);
            std::memcpy(buf[(size_t) (j % kRing)], jb.src, jb.bytes);
            scope.set_bytes(jb.bytes);
        } else {
            std::memcpy(buf[(size_t) (j % kRing)], jb.src, jb.bytes);
        }
    }
    void finish_single_no_prepare(int j) {
        const int b = j % kRing;
        const Job& jb = jobs[(size_t) j];
        if (jb.fd >= 0) {
            const bool ok = wait_profile.enabled ? read_file_timed(jb, buf[b], wait_profile) : read_file(jb, buf[b]);
            if (!ok) fallback_copy_job(j);
        } else {
            const size_t a = (size_t) j + kAhead;
            if (a < jobs.size() && jobs[a].fd < 0) advise_willneed_hint(jobs[a].src, jobs[a].bytes);
            if (wait_profile.enabled) {
                StagerProducerScope scope(wait_profile, StagerProducerKind::HostMemcpy);
                std::memcpy(buf[b], jb.src, jb.bytes);
                scope.set_bytes(jb.bytes);
            } else {
                std::memcpy(buf[b], jb.src, jb.bytes);
            }
        }
        publish_ready_job(j);
    }
    void work_generation_coalesced(uint32_t seen, const std::vector<uint8_t>& groups) {
        for (;;) {
            active.fetch_add(2, std::memory_order_acq_rel);
            const Claimed c = claim_group(seen, groups);
            if (c.j < 0) {
                active.fetch_sub(2, std::memory_order_acq_rel);
                return;
            }
            if (c.count == 1) active.fetch_sub(1, std::memory_order_acq_rel);
            const int j = c.j;
            if (!prepare_strict(j)) {
                active.fetch_sub((uint64_t) c.count, std::memory_order_acq_rel);
                return;
            }
            if (c.count == 1) {
                finish_single_no_prepare(j);
                active.fetch_sub(1, std::memory_order_acq_rel);
                if (abort.load(std::memory_order_acquire)) return;
                continue;
            }
            const int k = j + 1;
            const SecondProbe probe = probe_second_buffer(k, kRing, issued, [&] {
                const cudaError_t q = cudaEventQuery(dma_done[(size_t) (k % kRing)]);
                if (q == cudaSuccess) return SecondProbe::Ready;
                if (q == cudaErrorNotReady) return SecondProbe::NotReady;
                latch_error(q);
                return SecondProbe::OtherError;
            });
            if (probe != SecondProbe::Ready) {
                if (probe == SecondProbe::OtherError) {
                    active.fetch_sub(2, std::memory_order_acq_rel);
                    return;
                }
                finish_single_no_prepare(j);
                if (!abort.load(std::memory_order_acquire) && prepare_strict(k)) finish_single_no_prepare(k);
                active.fetch_sub(2, std::memory_order_acq_rel);
                if (abort.load(std::memory_order_acquire)) return;
                continue;
            }
            if (wait_profile.enabled) wait_profile.note_coalesce_eligible();
            const int b = j % kRing, b2 = k % kRing;
            const Job& hj = jobs[(size_t) j];
            const Job& sj = jobs[(size_t) k];
            const PairReadResult r = read_pair_preadv(hj.fd, hj.off, buf[b], hj.bytes, buf[b2], sj.bytes,
                                                      [&] { return abort.load(std::memory_order_acquire); },
                                                      [&] { publish_ready_job(j); });
            if (wait_profile.enabled) wait_profile.note_preadv_calls(r.preadv_calls, r.returned_bytes);
            if (abort.load(std::memory_order_acquire) || r.aborted) {
                active.fetch_sub(2, std::memory_order_acq_rel);
                return;
            }
            if (!r.head_complete) {
                fallback_copy_job(j);
                publish_ready_job(j);
            }
            if (r.second_complete) {
                if (wait_profile.enabled) wait_profile.note_coalesce_job();
                publish_ready_job(k);
            } else {
                fallback_copy_job(k);
                publish_ready_job(k);
            }
            active.fetch_sub(2, std::memory_order_acq_rel);
            if (abort.load(std::memory_order_acquire)) return;
        }
    }
    void work() {
        cudaSetDevice(device);
        uint32_t seen = 0;
        for (;;) {
            std::shared_ptr<const std::vector<uint8_t>> groups;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return quit || gen != seen; });
                if (quit) return;
                seen = gen;
                if (coalesce == 2) groups = group_len;
            }
            if (groups) {
                work_generation_coalesced(seen, *groups);
                continue;
            }
            for (;;) {
                active.fetch_add(1, std::memory_order_acq_rel);
                const int j = claim(seen);
                if (j < 0) { active.fetch_sub(1, std::memory_order_acq_rel); break; }
                const int b = j % kRing;
                if (j >= kRing) {   // job j - kRing's DMA from this buffer is queued
                    if (wait_profile.enabled) {
                        if (!abort.load(std::memory_order_acquire) && issued.load(std::memory_order_acquire) <= j - kRing) {
                            StagerWaitScope scope(wait_profile, StagerWaitKind::Ring);
                            while (!abort.load(std::memory_order_acquire) && issued.load(std::memory_order_acquire) <= j - kRing)
                                std::this_thread::yield();
                        }
                    } else {
                        while (!abort.load(std::memory_order_acquire) && issued.load(std::memory_order_acquire) <= j - kRing)
                            std::this_thread::yield();
                    }
                }
                if (abort.load(std::memory_order_acquire)) {
                    active.fetch_sub(1, std::memory_order_acq_rel);
                    break;
                }
                // and done - for a generation's first kRing jobs that is the previous generation's last DMA from
                // the buffer, which nothing else waits for when a chunk ends without a sync (no MTP) or the DMA
                // was a ring entry the routing skipped (an event never recorded returns at once)
                cudaError_t event_status;
                if (wait_profile.enabled) {
                    StagerWaitScope scope(wait_profile, StagerWaitKind::DmaEvent);
                    event_status = cudaEventSynchronize(dma_done[b]);
                } else {
                    event_status = cudaEventSynchronize(dma_done[b]);
                }
                if (event_status != cudaSuccess) latch_error(event_status);
                if (abort.load(std::memory_order_acquire)) {
                    active.fetch_sub(1, std::memory_order_acq_rel);
                    break;
                }
                const Job& jb = jobs[(size_t) j];
                if (jb.fd >= 0) {
                    const bool ok = wait_profile.enabled ? read_file_timed(jb, buf[b], wait_profile) : read_file(jb, buf[b]);
                    if (!ok) {
                        if (wait_profile.enabled) {
                            wait_profile.note_fallback(StagerProducerKind::Pread, 0);
                            StagerProducerScope scope(wait_profile, StagerProducerKind::HostMemcpy);
                            std::memcpy(buf[b], jb.src, jb.bytes);   // the mapping as the fallback
                            scope.set_bytes(jb.bytes);
                        } else {
                            std::memcpy(buf[b], jb.src, jb.bytes);
                        }
                    }
                } else {
                    const size_t a = (size_t) j + kAhead;
                    if (a < jobs.size() && jobs[a].fd < 0) advise_willneed_hint(jobs[a].src, jobs[a].bytes);
                    if (wait_profile.enabled) {
                        StagerProducerScope scope(wait_profile, StagerProducerKind::HostMemcpy);
                        std::memcpy(buf[b], jb.src, jb.bytes);
                        scope.set_bytes(jb.bytes);
                    } else {
                        std::memcpy(buf[b], jb.src, jb.bytes);
                    }
                }
                if (!abort.load(std::memory_order_acquire)) {
                    if (wait_profile.enabled) ready_published_ns[(size_t) j].store(StagerWaitProfile::wall_now(), std::memory_order_relaxed);
                    if (ready_wait) stager_ready_publish(ready[(size_t) j], ready_mu, ready_cv, true);
                    else ready[(size_t) j].store(1, std::memory_order_release);
                    core::progress_beat();   // an expert's blob is on its way: the drive is behind us, not stopped
                }
                active.fetch_sub(1, std::memory_order_acq_rel);
            }
        }
    }
    static bool read_file(const Job& jb, uint8_t* dst) {
        size_t done = 0;
        while (done < jb.bytes) {
            // One chunk per call, so a count short of the rest is normal and this loop picks up where it stopped.
            const int64_t n = basalt::platform::pread(jb.fd, dst + done, jb.bytes - done, jb.off + done);
            if (n < 0 && errno == EINTR) continue;
            if (n <= 0) return false;
            done += (size_t) n;
        }
        return true;
    }
    bool read_file_timed(const Job& jb, uint8_t* dst, const StagerWaitProfile& prof) {
        StagerProducerScope job_scope(prof, StagerProducerKind::Pread);
        size_t done = 0;
        while (done < jb.bytes) {
            const int64_t n = basalt::platform::pread(jb.fd, dst + done, jb.bytes - done, jb.off + done);
            const bool interrupted = n < 0 && errno == EINTR;
            if (n > 0) prof.note_pread_call((uint64_t) n, false);
            else prof.note_pread_call(0, !interrupted);
            if (interrupted) continue;
            if (n <= 0) return false;
            done += (size_t) n;
        }
        return true;
    }
    void advise_willneed_hint(const uint8_t* p, size_t bytes) {
        if (wait_profile.enabled) {
            StagerProducerScope scope(wait_profile, StagerProducerKind::Willneed);
            basalt::platform::advise_willneed(p, bytes);
            scope.set_bytes(bytes);   // logical advised range, not storage bytes
        } else {
            basalt::platform::advise_willneed(p, bytes);
        }
    }
    int claim(uint32_t g) {
        uint64_t cur = head.load(std::memory_order_acquire);
        for (;;) {
            if ((uint32_t) (cur >> 32) != g) return -1;
            const int n = (int) ((cur >> 16) & 0xffff), j = (int) (cur & 0xffff);
            if (j >= n) return -1;
            if (head.compare_exchange_weak(cur, cur + 1, std::memory_order_acq_rel, std::memory_order_acquire)) return j;
        }
    }
    /// A layer's jobs; the previous layer's are finished (finish()).
    cudaError_t start(std::vector<Job>&& js) {
        if (const cudaError_t e = first_error(); e != cudaSuccess) return e;
        if (js.empty()) return cudaSuccess;
        std::lock_guard<std::mutex> lk(mu);
        jobs = std::move(js);
        if (ready_cap < jobs.size()) {
            ready_cap = jobs.size() * 2;
            ready.reset(new std::atomic<int>[ready_cap]);
        }
        for (size_t i = 0; i < jobs.size(); ++i) ready[i].store(0, std::memory_order_relaxed);
        if (wait_profile.enabled) {
            if (ready_published_cap < jobs.size()) {
                ready_published_cap = jobs.size() * 2;
                ready_published_ns.reset(new std::atomic<uint64_t>[ready_published_cap]);
            }
            for (size_t i = 0; i < jobs.size(); ++i) ready_published_ns[i].store(0, std::memory_order_relaxed);
        }
        if (coalesce == 2) {
            auto groups = std::make_shared<std::vector<uint8_t>>(jobs.size(), 1);
            for (size_t i = 0; i + 1 < jobs.size(); ++i) {
                const Job& a = jobs[i];
                const Job& b = jobs[i + 1];
                if (stager_pair_descriptor_eligible(a.fd, a.off, a.bytes, b.fd, b.off, b.bytes)) (*groups)[i] = 2;
            }
            group_len = std::move(groups);
        } else {
            group_len.reset();
        }
        bool any_file = false;
        for (size_t i = 0; i < jobs.size(); ++i) {
            if (jobs[i].fd >= 0) any_file = true;
            else if (i < kAhead) advise_willneed_hint(jobs[i].src, jobs[i].bytes);
        }
        while (any_file && (int) threads.size() < max_io_threads) threads.emplace_back([this] { work(); });
        abort.store(false, std::memory_order_relaxed);
        issued.store(0);
        ++gen;
        head.store((uint64_t) gen << 32 | (uint64_t) jobs.size() << 16, std::memory_order_release);
        cv.notify_all();
        return cudaSuccess;
    }
    /// Job j's bytes, in a pinned buffer (waits for the copy), or the first event error.
    cudaError_t wait(int j, const uint8_t*& out, const std::atomic<bool>* stop = nullptr) const {
        out = nullptr;
        if (!ready_wait) {
        if (!wait_profile.enabled) {
            for (;;) {
                if (const cudaError_t e = status(stop); e != cudaSuccess) return e;
                if (ready[(size_t) j].load(std::memory_order_acquire)) {
                    if (const cudaError_t e = status(stop); e != cudaSuccess) return e;
                    out = buf[j % kRing];
                    return cudaSuccess;
                }
                std::this_thread::yield();
            }
        }
        std::optional<StagerWaitScope> scope;
        for (;;) {
            if (const cudaError_t e = status(stop); e != cudaSuccess) return e;
            if (ready[(size_t) j].load(std::memory_order_acquire)) {
                if (const cudaError_t e = status(stop); e != cudaSuccess) return e;
                out = buf[j % kRing];
                return cudaSuccess;
            }
            if (!scope) scope.emplace(wait_profile, StagerWaitKind::Ready);
            std::this_thread::yield();
        }
        }
        if (const cudaError_t e = status(stop); e != cudaSuccess) return e;
        if (ready[(size_t) j].load(std::memory_order_acquire) == 1) {
            if (const cudaError_t e = status(stop); e != cudaSuccess) return e;
            out = buf[j % kRing];
            return cudaSuccess;
        }
        std::optional<StagerWaitScope> scope;
        if (wait_profile.enabled) scope.emplace(wait_profile, StagerWaitKind::Ready);
        const int rc = stager_ready_wait(ready[(size_t) j], ready_mu, ready_cv, true,
                                         [&] { return (int) status(stop); });
        if (rc != 0) return (cudaError_t) rc;
        if (const cudaError_t e = status(stop); e != cudaSuccess) return e;
        out = buf[j % kRing];
        return cudaSuccess;
    }
    /// The launching thread queued job j's DMA on `copy`: its buffer is free once that is done.
    cudaError_t issued_one(int j, cudaStream_t copy) {
        if (const cudaError_t e = first_error(); e != cudaSuccess) return e;
        if (wait_profile.enabled && (size_t) j < ready_published_cap) {
            const uint64_t ready_ns = ready_published_ns[(size_t) j].load(std::memory_order_relaxed);
            if (ready_ns != 0) {
                const uint64_t now = StagerWaitProfile::wall_now();
                if (now >= ready_ns) wait_profile.record_submit_gap(now - ready_ns);
                ready_published_ns[(size_t) j].store(0, std::memory_order_relaxed);
            }
        }
        if (const cudaError_t e = cudaEventRecord(dma_done[j % kRing], copy); e != cudaSuccess) return latch_error(e);
        issued.store(j + 1, std::memory_order_release);
        return first_error();
    }
    /// No job is running after this (the end of a layer, or an early return in the middle of one).
    void finish() {
        // Close the claim generation with an acquiring RMW: a successful earlier claim's active++ precedes our wait.
        head.exchange((uint64_t) gen << 32, std::memory_order_acq_rel);   // n = 0: nothing more to claim
        abort.store(true, std::memory_order_release);
        if (ready_wait) ready_cv.notify_all();
        if (wait_profile.enabled) {
            if (active.load(std::memory_order_acquire) != 0) {
                StagerWaitScope scope(wait_profile, StagerWaitKind::Finish);
                while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
            }
        } else {
            while (active.load(std::memory_order_acquire) != 0) std::this_thread::yield();
        }
    }
};
// A stager job for the expert's blob `b`: read from the model file when that is where it lives.
inline Stager::Job make_job(core::ExpertSource& src, int64_t l, int32_t e, const uint8_t* b, size_t bytes) {
    Stager::Job j{b, bytes};
    int fd = -1;
    uint64_t off = 0;
    if (src.file_extent(l, e, fd, off)) { j.fd = fd; j.off = off; }
    return j;
}


}  // namespace basalt::prefill
