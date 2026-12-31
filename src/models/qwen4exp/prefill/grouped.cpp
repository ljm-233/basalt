#include "grouped_plan.hpp"
#include "resident_text_scope.hpp"
#include "basalt/models/qwen4exp/kernels/mrope.hpp"
#include "run.hpp"
#include "basalt/adapter/bank.hpp"
#include "basalt/core/device_copy.hpp"
#include "basalt/core/diag.hpp"
#include "basalt/core/expert_source.hpp"
#include "basalt/core/gpu_mem_info.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/log.hpp"
#include "basalt/models/qwen4exp/adapters.hpp"
#include "basalt/models/qwen4exp/kernels/kv_disk.hpp"
#include "basalt/models/qwen4exp/kernels/kv_k8v5.hpp"
#include "basalt/models/qwen4exp/kernels/kv_q4.hpp"
#include "basalt/models/qwen4exp/kernels/kv_stream.hpp"
#include "basalt/models/qwen4exp/kernels/ngram.hpp"
#include "basalt/platform/system.hpp"
#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <deque>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <thread>
#include <vector>

namespace basalt::prefill {
using namespace detail;

namespace {

// Allocate pageable host memory without throwing on low-memory hosts.
struct HostBuf {
    uint8_t* data = nullptr;
    size_t bytes = 0;
    HostBuf() = default;
    ~HostBuf() { reset(); }
    HostBuf(const HostBuf&) = delete;
    HostBuf& operator=(const HostBuf&) = delete;
    bool alloc(size_t n) {
        reset();
        if (n == 0) return true;
        data = new (std::nothrow) uint8_t[n];
        if (!data) return false;
        bytes = n;
        return true;
    }
    void reset() {
        delete[] data;
        data = nullptr;
        bytes = 0;
    }
};

// Carves (or sizes when `base == nullptr`) one identity-layout KV staging pool of `n_pages` pages with 256-byte alignment.
size_t carve_stage_pool(uint8_t* base, size_t off, const core::QsaState& q0, const basalt::kernels::QsaShapes& s,
                        int64_t n_pages, basalt::kernels::KvHostPools& st) {
    auto take = [&](size_t bytes) -> uint8_t* {
        off = (off + 255u) & ~size_t(255u);
        uint8_t* p = base != nullptr ? base + off : nullptr;
        off += bytes;
        return p;
    };
    const size_t rows = (size_t) n_pages * (size_t) s.n_head_kv * (size_t) s.page_size;
    st = basalt::kernels::KvHostPools{};
    if (q0.kv_k8v5) {
        st.k_q80 = take(rows * basalt::kernels::kv_k8v5_key_bytes_per_head((int) s.head_dim));
        st.v_q51 = take(rows * basalt::kernels::kv_k8v5_value_bytes_per_head((int) s.head_dim));
    } else if (q0.kv_q4) {
        const size_t b = rows * basalt::kernels::kv_q4_bytes_per_head((int) s.head_dim);
        st.k_q4 = take(b);
        st.v_q4 = take(b);
    } else if (q0.kv_int8) {
        const size_t cb = rows * (size_t) s.head_dim;
        const size_t sb = rows * (size_t) (s.head_dim / 64) * sizeof(uint16_t);
        st.k_q = reinterpret_cast<int8_t*>(take(cb));
        st.v_q = reinterpret_cast<int8_t*>(take(cb));
        st.k_scale = reinterpret_cast<uint16_t*>(take(sb));
        st.v_scale = reinterpret_cast<uint16_t*>(take(sb));
    } else {
        const size_t fb = rows * (size_t) s.head_dim * sizeof(uint16_t);
        st.k_pool = reinterpret_cast<uint16_t*>(take(fb));
        st.v_pool = reinterpret_cast<uint16_t*>(take(fb));
    }
    return (off + 255u) & ~size_t(255u);
}

// Group-local host/device buffers unwind before Run's outer FailDrain. Only protect these
// buffers' DMA here; the Stager owner retains responsibility for its own matching copy stream.
struct GroupedDrain {
    Stager* stager;
    int device;
    cudaStream_t cs;
    cudaStream_t history_copy;
    basalt::kernels::KvDiskBacking* kv_disk;
    bool finishing_guard = false;
    bool confirmed = false;
    bool unconfirmed_tap_copy = false;

    bool guarded() const { return finishing_guard || (stager && stager->guarded_drain()); }
    [[noreturn]] void stop(const char* why, cudaError_t current = cudaSuccess) const {
        const cudaError_t first = stager ? stager->first_error() : cudaSuccess;
        basalt::log::error("basalt prefill", "grouped cleanup: %s; staging: %s; current: %s",
                           why, first == cudaSuccess ? "unconfirmed DMA" : cudaGetErrorString(first),
                           cudaGetErrorString(current));
        core::end_engine(1);
    }
    void check(cudaError_t result, const char* why) const {
        if (result != cudaSuccess) stop(why, result);
    }
    // Called only once the grouped issuers have joined. No new grouped DMA may follow.
    void confirm() {
        if (!guarded() || confirmed) return;
        if (unconfirmed_tap_copy) stop("cannot confirm failed grouped tap copy");
        const core::OnDevice od(device);
        if (kv_disk != nullptr) {
            try {
                std::string ferr;
                if (!kv_disk->wait_async_flush(ferr)) {
                    basalt::log::error("basalt prefill", "grouped disk flush: %s", ferr.c_str());
                    stop("grouped disk flush failed");
                }
            } catch (...) { stop("grouped disk flush threw"); }
        }
        check(cudaStreamSynchronize(cs), "grouped compute drain failed"); // nullptr is the default stream
        if (history_copy != nullptr)
            check(cudaStreamSynchronize(history_copy), "grouped history drain failed");
        confirmed = true;
    }
};

// Non-ping-pong and early returns still prove local lifetime before either HostBuf is destroyed.
struct GroupedDrainOnExit {
    GroupedDrain& drain;
    ~GroupedDrainOnExit() { drain.confirm(); }
};

struct PackedPrefixScope {
    basalt::kernels::KvDiskBacking* disk = nullptr;
    bool finish(std::string& err) {
        if (!disk) return true;
        auto* d = disk;
        disk = nullptr;
        return d->end_packed_prefix(err);
    }
    ~PackedPrefixScope() {
        if (!disk) return;
        std::string err;
        try {
            if (finish(err)) return;
        } catch (...) {
            err = "exception while closing drained mirror";
        }
        basalt::log::error("basalt prefill", "packed prefix drain: %s", err.c_str());
        core::end_engine(1);
    }
};

// Temporary device slab carved into `(S - 1)` extra per-layer KV staging pools for the duration of one prompt read.
// Always drains in-flight streams and async disk flushes before freeing so cancellation or errors never UAF.
struct TempStageSlab {
    int device = -1;
    cudaStream_t cs = nullptr;
    cudaStream_t history_copy = nullptr;
    basalt::kernels::KvDiskBacking* kv_disk = nullptr;
    uint8_t* ptr = nullptr;
    size_t bytes = 0;
    size_t stage_budget = 0;
    int allocation_failures = 0;
    std::vector<basalt::kernels::KvHostPools> pools;
    GroupedDrain* grouped_drain = nullptr;

    bool allocate(int dev, cudaStream_t compute_s, cudaStream_t hist_s, basalt::kernels::KvDiskBacking* disk,
                  const core::QsaState& q0, const basalt::kernels::QsaShapes& s, int64_t n_pages, int64_t max_extra, size_t reserve, std::string& err) {
        device = dev;
        cs = compute_s;
        history_copy = hist_s;
        kv_disk = disk;
        if (max_extra <= 0 || n_pages <= 0) return true;

        basalt::kernels::KvHostPools dummy;
        const size_t one_bytes = carve_stage_pool(nullptr, 0, q0, s, n_pages, dummy);
        if (one_bytes == 0) return true;

        reserve = std::max(reserve, size_t(1024) << 20);
        size_t avail_vram = 0, total_vram = 0;
        const cudaError_t info = basalt::core::gpu_mem_info_after_reserve(reserve, &avail_vram, &total_vram);
        if (info != cudaSuccess) {
            err = std::string("prefill: querying disk stage memory: ") + cudaGetErrorString(info);
            return false;
        }
        // Spend at most half of post-reserve free VRAM so concurrent allocations and driver pools stay comfortable.
        const size_t budget = avail_vram / 2;
        stage_budget = budget;
        int64_t extra = std::min<int64_t>(max_extra, (int64_t) (budget / one_bytes));
        while (extra > 0) {
            const size_t need = (size_t) extra * one_bytes;
            void* raw = nullptr;
            const cudaError_t rc = cudaMalloc(&raw, need);
            if (rc == cudaSuccess) {
                ptr = static_cast<uint8_t*>(raw);
                bytes = need;
                pools.resize((size_t) extra);
                size_t off = 0;
                for (int64_t i = 0; i < extra; ++i)
                    off = carve_stage_pool(ptr, off, q0, s, n_pages, pools[(size_t) i]);
                return true;
            }
            if (rc != cudaErrorMemoryAllocation) {
                err = std::string("prefill: allocating disk stages: ") + cudaGetErrorString(rc);
                return false;
            }
            (void) cudaGetLastError();
            ++allocation_failures;
            extra /= 2;
        }
        return true;
    }

    ~TempStageSlab() {
        if (ptr == nullptr) return;
        const core::OnDevice od(device);
        if (grouped_drain && grouped_drain->guarded()) {
            // The shared proof may already have run before the HostBuf/event destructors.
            grouped_drain->confirm();
        } else {
            if (kv_disk != nullptr) {
                try {
                    std::string ignored;
                    (void) kv_disk->wait_async_flush(ignored);
                } catch (...) {}
            }
            if (cs != nullptr) (void) cudaStreamSynchronize(cs);
            if (history_copy != nullptr) (void) cudaStreamSynchronize(history_copy);
        }
        (void) cudaFree(ptr);
        ptr = nullptr;
        bytes = 0;
    }
};

// Touch 4 KiB pages on CPU threads so CUDA pageable D2H transfers never stall faulting pages one by one.
void touch_pages(uint8_t* p, size_t n, const std::atomic<bool>& stop) {
    for (size_t i = 0; i < n; i += 4096) {
        if ((i & 0xFFFFFu) == 0 && stop.load(std::memory_order_acquire)) return;
        p[i] = 0;
    }
}

void touch_pages_parallel(uint8_t* p, size_t n, const std::atomic<bool>& stop) {
    if (p == nullptr || n == 0 || stop.load(std::memory_order_acquire)) return;
    constexpr size_t kWorkers = 4;
    if (n >= (size_t{32} << 20)) {
        std::thread sub[kWorkers - 1];
        for (size_t w = 1; w < kWorkers; ++w) {
            const size_t a = (n * w / kWorkers) & ~size_t(4095);
            const size_t b = (w + 1 == kWorkers) ? n : ((n * (w + 1) / kWorkers) & ~size_t(4095));
            sub[w - 1] = std::thread([p, a, b, &stop] { touch_pages(p + a, b - a, stop); });
        }
        touch_pages(p, (n / kWorkers) & ~size_t(4095), stop);
        for (auto& t : sub) t.join();
    } else {
        touch_pages(p, n, stop);
    }
}

// Overlaps per-chunk page pre-faulting of host_rb and host_taps with Group 0 GPU compute.
struct RbPreFaulter {
    std::mutex mu;
    std::condition_variable cv;
    std::atomic<bool> stop{false};
    size_t chunk_ready = 0;
    bool all_done = false;
    std::thread thr;

    void start(uint8_t* rb_data, const std::vector<size_t>& rb_offs, const std::vector<size_t>& rb_bytes,
               size_t rb_total, uint8_t* taps_data, size_t taps_chunk_bytes, size_t taps_total) {
        thr = std::thread([this, rb_data, rb_offs, rb_bytes, rb_total, taps_data, taps_chunk_bytes, taps_total] {
            size_t rb_covered = 0;
            size_t taps_covered = 0;
            for (size_t k = 0; k < rb_bytes.size(); ++k) {
                if (stop.load(std::memory_order_acquire)) break;
                if (taps_data != nullptr && taps_chunk_bytes > 0) {
                    const size_t t_off = k * taps_chunk_bytes;
                    if (t_off < taps_total) {
                        const size_t tn = std::min(taps_chunk_bytes, taps_total - t_off);
                        touch_pages_parallel(taps_data + t_off, tn, stop);
                        taps_covered = std::max(taps_covered, t_off + tn);
                    }
                }
                if (stop.load(std::memory_order_acquire)) break;
                touch_pages_parallel(rb_data + rb_offs[k], rb_bytes[k], stop);
                rb_covered = std::max(rb_covered, rb_offs[k] + rb_bytes[k]);
                {
                    std::lock_guard<std::mutex> lk(mu);
                    chunk_ready = k + 1;
                }
                cv.notify_all();
            }
            if (!stop.load(std::memory_order_acquire)) {
                if (rb_covered < rb_total) touch_pages_parallel(rb_data + rb_covered, rb_total - rb_covered, stop);
                if (taps_data != nullptr && taps_covered < taps_total)
                    touch_pages_parallel(taps_data + taps_covered, taps_total - taps_covered, stop);
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                all_done = true;
            }
            cv.notify_all();
        });
    }

    bool wait_chunk(size_t k_plus_1) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return all_done || stop.load(std::memory_order_acquire) || chunk_ready >= k_plus_1; });
        return !stop.load(std::memory_order_acquire) && (all_done || chunk_ready >= k_plus_1);
    }

    void finish() {
        if (thr.joinable()) thr.join();
    }

    void abort() {
        stop.store(true, std::memory_order_release);
        cv.notify_all();
        if (thr.joinable()) thr.join();
    }

    ~RbPreFaulter() { abort(); }
};

// Async ping-pong D2H/H2D and drafter-tap save worker over the two BF16 halves of m.R (zero extra VRAM) on a side stream.
struct RbPingPong {
    struct TapCopy {
        void* dst = nullptr;
        size_t dst_pitch = 0;
        const void* src = nullptr;
        size_t src_pitch = 0;
        size_t width = 0;
        size_t rows = 0;
    };

    struct Job {
        uint16_t* save_host = nullptr;
        size_t save_bytes = 0;
        uint16_t* load_host = nullptr;
        size_t load_bytes = 0;
        int parity = 0;
        int64_t load_chunk = -1;
        bool mark_free = false;
        size_t pf_wait_chunk = 0;
        std::vector<TapCopy> save_taps;
    };

    int device = -1;
    cudaStream_t compute_stream = nullptr;
    RbPreFaulter* prefaulter = nullptr;
    uint16_t* dev_slot[2] = {nullptr, nullptr};
    cudaStream_t stream = nullptr;
    cudaEvent_t comp_done[2] = {nullptr, nullptr};
    cudaEvent_t load_done[2] = {nullptr, nullptr};
    cudaEvent_t save_done[2] = {nullptr, nullptr};

    std::mutex mu;
    std::condition_variable cv;
    std::deque<Job> q;
    int64_t slot_ready[2] = {-1, -1};
    bool slot_free[2] = {true, true};
    size_t pending = 0;
    bool stop = false;
    bool failed = false;
    bool tap_copy_failed = false; // written by the worker, read only after join
    GroupedDrain* grouped_drain = nullptr;
    std::string* resident_error = nullptr;
    std::string err_msg;
    std::thread worker;

    bool init(int dev, cudaStream_t cs, uint16_t* slot0, uint16_t* slot1, RbPreFaulter* pf, std::string& err) {
        device = dev;
        compute_stream = cs;
        prefaulter = pf;
        dev_slot[0] = slot0;
        dev_slot[1] = slot1;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            err = "prefill: creating grouped Rb copy stream failed";
            return false;
        }
        for (int p = 0; p < 2; ++p) {
            if (cudaEventCreateWithFlags(&comp_done[p], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&load_done[p], cudaEventDisableTiming) != cudaSuccess ||
                cudaEventCreateWithFlags(&save_done[p], cudaEventDisableTiming) != cudaSuccess) {
                err = "prefill: creating grouped Rb events failed";
                release();
                return false;
            }
        }
        worker = std::thread([this] { run(); });
        return true;
    }

    void reset_group() {
        std::lock_guard<std::mutex> lk(mu);
        slot_ready[0] = -1;
        slot_ready[1] = -1;
        slot_free[0] = true;
        slot_free[1] = true;
    }

    void enqueue(Job j) {
        {
            std::lock_guard<std::mutex> lk(mu);
            ++pending;
            if (j.mark_free) slot_free[j.parity] = false;
            q.push_back(std::move(j));
        }
        cv.notify_all();
    }

    bool wait_loaded(int parity, int64_t chunk_idx, std::string& err) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return failed || slot_ready[parity] == chunk_idx; });
        if (failed) {
            err = err_msg;
            return false;
        }
        return true;
    }

    bool wait_free(int parity, std::string& err) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return failed || slot_free[parity]; });
        if (failed) {
            err = err_msg;
            return false;
        }
        return true;
    }

    bool wait_idle(std::string& err) {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return failed || (q.empty() && pending == 0); });
        if (failed) {
            err = err_msg;
            return false;
        }
        return true;
    }

    void run() {
        const core::OnDevice od(device);
        while (true) {
            Job job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&] { return stop || !q.empty(); });
                if (stop) return;
                job = std::move(q.front());
                q.pop_front();
            }
            bool ok = true;
            std::string local_err;
            if (job.save_host != nullptr && job.save_bytes > 0) {
                if (job.pf_wait_chunk > 0 && prefaulter != nullptr && !prefaulter->wait_chunk(job.pf_wait_chunk)) {
                    ok = false;
                    local_err = "cancelled";
                }
                if (ok &&
                    (cudaStreamWaitEvent(stream, comp_done[job.parity], 0) != cudaSuccess ||
                     cudaMemcpyAsync(job.save_host, dev_slot[job.parity], job.save_bytes, cudaMemcpyDeviceToHost,
                                     stream) != cudaSuccess ||
                     (job.mark_free && cudaEventRecord(save_done[job.parity], stream) != cudaSuccess) ||
                     cudaStreamSynchronize(stream) != cudaSuccess)) {
                    ok = false;
                    local_err = std::string("prefill: async grouped Rb D2H: ") + cudaGetErrorString(cudaGetLastError());
                }
                for (const TapCopy& tc : job.save_taps) {
                    if (!ok) break;
                    if (cudaMemcpy2D(tc.dst, tc.dst_pitch, tc.src, tc.src_pitch, tc.width, tc.rows,
                                     cudaMemcpyDefault) != cudaSuccess) {
                        ok = false;
                        tap_copy_failed = true;
                        local_err = std::string("prefill: async saving drafter taps: ") +
                                    cudaGetErrorString(cudaGetLastError());
                    }
                }
            }
            if (ok && job.load_host != nullptr && job.load_bytes > 0) {
                if (cudaMemcpyAsync(dev_slot[job.parity], job.load_host, job.load_bytes, cudaMemcpyHostToDevice,
                                    stream) != cudaSuccess ||
                    cudaEventRecord(load_done[job.parity], stream) != cudaSuccess ||
                    cudaStreamSynchronize(stream) != cudaSuccess) {
                    ok = false;
                    local_err = std::string("prefill: async grouped Rb H2D: ") + cudaGetErrorString(cudaGetLastError());
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu);
                if (!ok && !failed) {
                    failed = true;
                    err_msg = std::move(local_err);
                } else if (ok) {
                    if (job.load_chunk >= 0) slot_ready[job.parity] = job.load_chunk;
                    if (job.mark_free) slot_free[job.parity] = true;
                }
                if (pending > 0) --pending;
            }
            cv.notify_all();
            // A failed resident worker has no further valid work; its owner joins and proves the drains.
            if (!ok && resident_error) return;
        }
    }

    void release() {
        bool had_pending = false;
        {
            std::lock_guard<std::mutex> lk(mu);
            had_pending = !q.empty() || pending > 0;
            stop = true;
            q.clear();
        }
        if (had_pending && prefaulter != nullptr) prefaulter->abort();
        cv.notify_all();
        if (worker.joinable()) worker.join();
        // A concurrent STOP must not hide an actual Rb worker failure.
        if (resident_error && failed && err_msg != "cancelled" &&
            (resident_error->empty() || *resident_error == "cancelled")) {
            try { *resident_error = err_msg; }
            catch (...) { grouped_drain->stop("cannot preserve grouped Rb failure"); }
        }
        const core::OnDevice od(device);
        const bool guarded = grouped_drain && grouped_drain->guarded();
        if (had_pending && (compute_stream != nullptr || guarded)) {
            const auto st = cudaStreamSynchronize(compute_stream);
            if (guarded) grouped_drain->check(st, "grouped Rb compute drain failed");
        }
        if (stream != nullptr) {
            // pending counts CPU jobs, not completed DMA: even a failed retired job needs this proof.
            const auto st = cudaStreamSynchronize(stream);
            if (guarded) grouped_drain->check(st, "grouped Rb copy drain failed");
        } else if (guarded && (had_pending || failed)) {
            grouped_drain->stop("missing grouped Rb copy stream");
        }
        if (guarded) {
            if (failed) basalt::log::error("basalt prefill", "grouped Rb worker: %s", err_msg.c_str());
            // A failed synchronous TapCopy used the worker's default stream, not necessarily m.cs.
            if (tap_copy_failed) grouped_drain->unconfirmed_tap_copy = true;
            if (prefaulter != nullptr) prefaulter->abort();
            // Prove *all* local drains before even the first stream/event is destroyed.
            grouped_drain->confirm();
        }
        if (stream != nullptr) {
            cudaStreamDestroy(stream);
            stream = nullptr;
        }
        for (int p = 0; p < 2; ++p) {
            if (comp_done[p] != nullptr) { cudaEventDestroy(comp_done[p]); comp_done[p] = nullptr; }
            if (load_done[p] != nullptr) { cudaEventDestroy(load_done[p]); load_done[p] = nullptr; }
            if (save_done[p] != nullptr) { cudaEventDestroy(save_done[p]); save_done[p] = nullptr; }
        }
    }

    ~RbPingPong() { release(); }
};

}  // namespace

bool Prefill::Run::execute_grouped(bool& handled) {
    handled = false;
    const bool resident_requested = core::exp_flag("resident_grouped") == 1;
    auto skip = [&](const char* reason) {
        if (resident_requested && n > chunk_len(0))
            basalt::log::info("basalt prefill", "resident grouping off: resident_grouped=0 tokens=%lld chunk=%lld gate=%s (not planned)",
                              (long long) n, (long long) m.T, reason);
        else if (ss.kv_disk && n > chunk_len(0))
            basalt::log::info("basalt prefill", "disk grouping off: disk_grouped=0 tokens=%lld chunk=%lld gate=%s (not planned)",
                              (long long) n, (long long) m.T, reason);
        return true;
    };
    if (!first_stage) return skip("not_first_stage");
    if (owner.next_ != nullptr) return skip("next_stage");
    if (owner.on_stage_chunk) return skip("stage_callback");
    if (owner.keep_last_) return skip("keep_last");
    if (m.tp_sync != nullptr) return skip("tensor_parallel");
    if (g.n_qsa_layers() <= 0 || ss.qsa_states == nullptr) return skip("no_qsa");
    const core::QsaState& q0 = ss.qsa_states[ss.qsa_primary()];
    const bool resident_mode = resident_requested && q0.kv_mode == 0;
    const bool streaming_mode = q0.kv_mode == 1;
    if (!resident_mode && !streaming_mode) return skip("not_streaming_or_resident");
    if (resident_mode) {
        if (m.tp_sync != nullptr || m.pp || m.ring_peer != nullptr || m.remote_res != nullptr || m.remote_dev >= 0)
            return skip("multi_gpu");
        if (owner.adapter_ >= 0 || !owner.df_layers_.empty() || owner.df_taps_ != nullptr)
            return skip("adapter_or_drafter");
        if (owner.embd_rows != nullptr || !resident_text_allowed(&owner, basalt::kernels::mrope_table() != nullptr))
            return skip("vision_or_nontext");
        if (LB != 0 || LE != g.n_layers || g.n_layers != 40)
            return skip("resident_layer_range");
        if (!q0.kv_fp4 || q0.kv_int8 || q0.kv_hybrid || q0.kv_k8v5 || q0.kv_disk != nullptr)
            return skip("not_resident_nvfp4");
        for (int64_t ord = 0; ord < g.n_qsa_layers(); ++ord) {
            const core::QsaState& st = ss.qsa_states[ord];
            if (st.kv_mode != 0 || !st.kv_fp4 || st.kv_int8 || st.kv_hybrid || st.kv_k8v5 || st.kv_disk != nullptr)
                return skip("resident_mixed_qsa");
        }
    }
    if (n <= chunk_len(0)) return true;

    std::vector<int64_t> chunk_c0;
    std::vector<int64_t> chunk_lens;
    for (int64_t c0 = 0; c0 < n; c0 += chunk_len(c0)) {
        chunk_c0.push_back(c0);
        chunk_lens.push_back(chunk_len(c0));
    }
    if (chunk_lens.size() < 2) return true;
    if (resident_mode && !resident_grouped_chunk_shape(chunk_lens))
        return skip("resident_chunk_shape");

    // Count total QSA layers in [LB, LE).
    int64_t total_qsa = 0;
    for (int64_t l = LB; l < LE; ++l)
        if (core::is_qsa_layer(g, l)) ++total_qsa;
    if (total_qsa <= 0) return skip("no_qsa_in_range");

    const int fmt = core::qsa_kv_format(q0);
    const bool disk_kv = q0.kv_disk != nullptr;
    const bool disk_fp4 = disk_kv && fmt == basalt::kernels::kKvQ4;
    const int64_t cap = disk_fp4 ? (int64_t) core::exp_flag("disk_group_qsa_cap") : 0;
    const bool trace_io = disk_fp4 && core::exp_flag("disk_group_io") == 1;
    const bool stage_reuse_requested = core::exp_flag("grouped_fused_stage_reuse") == 1;

    // Optionally spend spare post-reserve VRAM (never touching expert-cache slots) on temporary per-layer staging pools
    // sized only to this prompt's blocks. Fewer groups mean proportionally less host Rb traffic; when all QSA layers fit
    // (qsa_per_group == total_qsa), the prompt runs in 1 group with zero host Rb traffic and zero disk re-reads.
    GroupedDrain grouped_drain{m.stager.get(), m.device, m.cs, m.history_copy, ss.kv_disk};
    TempStageSlab temp_slab;
    temp_slab.grouped_drain = &grouped_drain;
    if (disk_kv && total_qsa > 1) {
        const int64_t prompt_pages = std::min<int64_t>(q0.n_pages, (pos0 + n + s.page_size - 1) / s.page_size);
        const int64_t max_extra = disk_group_extra_limit(total_qsa, cap);
        if (!temp_slab.allocate(m.device, m.cs, m.history_copy, ss.kv_disk, q0, s, prompt_pages, max_extra,
                                owner.stage_reserve_bytes, err)) {
            handled = true;
            return false;
        }
    }
    const int64_t qsa_per_group = resident_mode ? kResidentGroupedQsaPerGroup
                                                : 1 + (int64_t) temp_slab.pools.size();
    const std::vector<LayerGroup> groups = build_layer_groups(LB, LE, g.qsa_interval, qsa_per_group);
    if (groups.empty()) return skip("no_groups");
    if (resident_mode && groups.size() != 5) return skip("resident_group_count");

    // Identify drafter tap slots populated in groups before the final group so they can be preserved per chunk.
    std::vector<int64_t> tap_group;
    int64_t earlier_taps = 0;
    const int64_t last_gi = (int64_t) groups.size() - 1;
    if (groups.size() > 1 && owner.df_taps_ != nullptr && !owner.df_layers_.empty()) {
        tap_group.assign(owner.df_layers_.size(), -1);
        for (size_t k = 0; k < owner.df_layers_.size(); ++k) {
            const int64_t wl = tap_write_layer(owner.df_layers_[k], g.n_layers, owner.df_hc_mean_);
            for (int64_t gi = 0; gi < (int64_t) groups.size(); ++gi) {
                if (wl >= groups[(size_t) gi].lb && wl < groups[(size_t) gi].le) {
                    tap_group[k] = gi;
                    if (gi < last_gi) ++earlier_taps;
                    break;
                }
            }
        }
    }
    const int64_t max_tap_rows = owner.dflash2_tap_rows(m.T);
    const uint64_t tap_slot_bytes = (uint64_t) max_tap_rows * (uint64_t) N * sizeof(float);
    const uint64_t tap_bytes_per_chunk = (uint64_t) earlier_taps * tap_slot_bytes;
    const uint64_t rb_row_bytes = (uint64_t) D * sizeof(uint16_t);

    const uint64_t avail_mib = basalt::platform::process_memory().avail_mib;
    uint64_t budget = resident_mode ? resident_grouped_host_budget_bytes(avail_mib)
                                    : grouped_host_budget_bytes(avail_mib);

    GroupedPlanInput pin;
    pin.chunk_lens = chunk_lens;
    pin.pos0 = pos0;
    pin.n_groups = (int64_t) groups.size();
    pin.n_qsa_groups = total_qsa;
    pin.rb_row_bytes = rb_row_bytes;
    pin.tap_bytes_per_chunk = tap_bytes_per_chunk;
    pin.kv_block_bytes = basalt::kernels::kv_block_bytes(s, fmt);
    pin.page_size = s.page_size;
    pin.disk_kv = disk_kv;
    pin.link_gbps = m.link_gbps;
    pin.card_bw_gbps = m.card_bw_gbps;
    pin.qsa_interval = g.qsa_interval;
    pin.host_budget_bytes = budget;

    const bool reverse_requested = disk_fp4 && core::exp_flag("disk_reverse_windows") == 1 &&
        pos0 == 0 && LB == 0 && LE == g.n_layers && g.n_layers == 40 &&
        m.tp_sync == nullptr && !m.pp && m.ring_peer == nullptr && m.remote_res == nullptr && m.remote_dev < 0 &&
        owner.adapter_ < 0 && owner.df_layers_.empty() && owner.df_taps_ == nullptr && owner.embd_rows == nullptr;
    bool reverse_selected = false;
    auto choose_plan = [&] {
        auto result = resident_mode ? plan_resident_grouped(pin) : plan_layer_grouped(pin);
        reverse_selected = reverse_requested && prefer_reverse_disk_windows(pin, result);
        return result;
    };
    GroupedPlan plan = choose_plan();
    HostBuf host_rb;
    HostBuf host_taps;
    FusedWaitProfile fused_wait;
    std::optional<FusedWaitGpuProfile> fused_gpu;
    PackedPrefixScope packed_scope; // destroyed only after grouped issuers and GroupedDrain have drained
    GroupedDrainOnExit drain_on_exit{grouped_drain};
    const uint64_t initial_budget = budget;
    int host_failures = 0;
    const char* refused = "none";
    auto rejection = [&]() {
        if (!pin.kv_block_bytes || pin.page_size <= 0 || (groups.size() > 1 && !rb_row_bytes))
            return "invalid_geometry";
        if (!plan.windows.empty()) return "cost";
        if (!pin.host_budget_bytes) return "zero_budget";
        // The planner retains the maximum width when it discards a singleton-only partition.
        return plan.max_win_chunks == 1 ? "singleton_windows" : "chunk_over_budget";
    };
    auto report = [&](const char* reason, const char* overlap) {
        if (!disk_kv && !resident_mode) return;
        const bool enabled = reason == nullptr;
        const auto emit = !enabled && host_failures ? basalt::log::warn : basalt::log::info;
        if (resident_mode) {
            emit("basalt prefill",
                 "%s: %lld tokens in %zu chunks, %zu super-window(s), %zu group(s) "
                 "(%lld QSA/group, %.1f MiB host Rb, %.1f MiB temp VRAM stage) "
                 "resident_grouped=%d reason=%s chunk=%lld max_win_chunks=%zu avail_mib=%llu "
                 "host_budget_mib=%llu host_failures=%d refused=%s rb_overlap=%s",
                 enabled ? "resident layer-grouped prefill" : "resident grouping off", (long long) n,
                 chunk_lens.size(), plan.windows.size(), groups.size(), (long long) qsa_per_group,
                 (double) (host_rb.bytes + host_taps.bytes) / 1048576.0, (double) temp_slab.bytes / 1048576.0,
                 (int) enabled, enabled ? "selected" : reason, (long long) m.T, plan.max_win_chunks,
                 (unsigned long long) avail_mib, (unsigned long long) (initial_budget >> 20),
                 host_failures, refused, overlap);
            return;
        }
        emit("basalt prefill",
             "%s: %lld tokens in %zu chunks, %zu super-window(s), %zu group(s) "
             "(%lld QSA/group, %.1f MiB host Rb, %.1f MiB temp VRAM stage) "
             "disk_grouped=%d reason=%s chunk=%lld max_win_chunks=%zu avail_mib=%llu "
             "host_budget_mib=%llu plan_budget_mib=%.3f est_kv_saved_ms=%.3f est_rb_ms=%.3f "
             "host_failures=%d refused=%s stage_budget_mib=%.1f stage_oom=%d rb_overlap=%s disk_reverse=%d",
             enabled ? "layer-grouped prefill" : "disk grouping off", (long long) n, chunk_lens.size(),
             plan.windows.size(), groups.size(), (long long) qsa_per_group,
             (double) (host_rb.bytes + host_taps.bytes) / 1048576.0, (double) temp_slab.bytes / 1048576.0,
             (int) enabled, enabled ? "selected" : reason, (long long) m.T, plan.max_win_chunks,
             (unsigned long long) avail_mib, (unsigned long long) (initial_budget >> 20),
             (double) pin.host_budget_bytes / 1048576.0,
             plan.windows.empty() ? -1.0 : plan.est_kv_saved_ms, plan.windows.empty() ? -1.0 : plan.est_rb_ms,
             host_failures, refused, (double) temp_slab.stage_budget / 1048576.0, temp_slab.allocation_failures, overlap, (int) (enabled && reverse_selected));
    };
    if (!plan.use_grouped) {
        report(rejection(), "n/a");
        return true;
    }

    if (groups.size() > 1) {
        while (true) {
            const size_t rb_bytes = (size_t) plan.max_win_tokens * (size_t) rb_row_bytes;
            const size_t tap_bytes = (size_t) plan.max_win_chunks * (size_t) tap_bytes_per_chunk;
            if (host_rb.alloc(rb_bytes) && host_taps.alloc(tap_bytes)) break;
            ++host_failures;
            refused = host_rb.data == nullptr && rb_bytes > 0 ? "rb" : "taps";
            host_rb.reset();
            host_taps.reset();
            budget /= 2;
            if (budget < 2 * (size_t) m.T * rb_row_bytes + 2 * tap_bytes_per_chunk) {
                if (disk_kv || resident_mode) report("allocation_retry_below_floor", "n/a");
                else basalt::log::warn("basalt prefill", "layer-grouped prefill: host RAM allocation refused; using chunk-major");
                return true;
            }
            pin.host_budget_bytes = budget;
            plan = choose_plan();
            if (!plan.use_grouped || plan.windows.empty()) {
                report(rejection(), "n/a");
                return true;
            }
        }
    }

    std::vector<int64_t> tap_slot_idx(tap_group.size(), -1);
    {
        int64_t idx = 0;
        for (size_t k = 0; k < tap_group.size(); ++k)
            if (tap_group[k] >= 0 && tap_group[k] < last_gi) tap_slot_idx[k] = idx++;
    }

    std::vector<bool> grp_stream_adapted(groups.size(), false);
    if (groups.size() > 1 && owner.adapter_ >= 0 && g.adapters != nullptr) {
        for (size_t gi = 0; gi < groups.size(); ++gi) {
            for (int64_t l = groups[gi].lb; l < groups[gi].le; ++l) {
                const int pl = basalt::models::qwen4exp::adapter_place(l, basalt::models::qwen4exp::Proj::Stream);
                if (g.adapters->host(pl, owner.adapter_) != nullptr) {
                    grp_stream_adapted[gi] = true;
                    break;
                }
            }
        }
    }

    // Destruction order: ping_pong and prefaulter join before the local DMA proof and buffer release.
    // On guarded failure the proof runs inside ping_pong before it destroys its events.
    uint16_t* const rb_base = reinterpret_cast<uint16_t*>(m.R);
    uint16_t* const rb_upper = rb_base + (size_t) m.T * (size_t) D;
    float* const orig_df_taps = owner.df_taps_;
    struct PtrRestore {
        uint16_t*& rb_ref;
        uint16_t* rb_orig;
        float*& df_ref;
        float* df_orig;
        ~PtrRestore() {
            rb_ref = rb_orig;
            df_ref = df_orig;
        }
    } ptr_restore{m.Rb, rb_base, owner.df_taps_, orig_df_taps};

    bool prefault_started = false;
    RbPreFaulter prefaulter;

    RbPingPong ping_pong;
    const bool pp_ready = groups.size() > 1 && ping_pong.init(m.device, m.cs, rb_base, rb_upper, &prefaulter, err);
    // Don't cache a teardown proof on the no-work partial-init fallback.
    ping_pong.grouped_drain = &grouped_drain;
    if (disk_kv || resident_mode) report(nullptr, groups.size() == 1 ? "n/a" : pp_ready ? "ready" : err.c_str());
    if (!pp_ready) err.clear();

    // Build reusable stage-pool vector [m.stage, temp_slab.pools[0], ...]. Resident KV has no grouped KV stage.
    std::vector<basalt::kernels::KvHostPools> stage_slots;
    if (!resident_mode) {
        stage_slots.reserve((size_t) qsa_per_group);
        stage_slots.push_back(m.stage);
        for (const auto& sp : temp_slab.pools) stage_slots.push_back(sp);
    }

    handled = true;
    const bool fused_wait_scope =
        core::exp_flag("fused_wait_profile") == 1 && disk_fp4 && streaming_mode && groups.size() > 1 && m.src != nullptr &&
        dynamic_cast<const core::FileExpertSource*>(m.src) != nullptr && m.stager != nullptr &&
        pos0 == 0 && m.tp_sync == nullptr && m.pp == nullptr && m.ring_peer == nullptr &&
        m.remote_res == nullptr && m.remote_cache == nullptr && m.remote_dev < 0 &&
        owner.adapter_ < 0 && owner.df_layers_.empty() && owner.df_taps_ == nullptr &&
        owner.embd_rows == nullptr && !owner.beside_ && owner.next_ == nullptr;
    if (fused_wait_scope) {
        // Plan from the selected geometry before executing any grouped chunk.
        // Allocation failure disables telemetry, never the serving result.
        try {
            for (const SuperWindow& win : plan.windows) {
                if (win.chunk_end - win.chunk_begin == 1) {
                    const size_t ci = win.chunk_begin;
                    fused_wait.plan.push_back({pos0 + chunk_c0[ci], chunk_lens[ci], LB, LE, true});
                } else {
                    for (const LayerGroup& grp : groups)
                        for (size_t ci = win.chunk_begin; ci < win.chunk_end; ++ci)
                            fused_wait.plan.push_back({pos0 + chunk_c0[ci], chunk_lens[ci], grp.lb, grp.le,
                                                       false, ci == win.chunk_begin});
                }
            }
            fused_wait.enabled = !fused_wait.plan.empty();
        } catch (...) {
            fused_wait.enabled = false;
        }
    }
    if (fused_wait.enabled && core::exp_flag("fused_wait_gpu_samples") == 1) {
        std::array<size_t,2> eligible{};
        for (const auto& k : fused_wait.plan) if (!k.singleton) ++eligible[k.first_chunk ? 0 : 1];
        if (eligible[0] || eligible[1]) {
            fused_gpu.emplace();
            const auto r = fused_gpu->init(eligible[0], eligible[1]);
            if (r != cudaSuccess) {
                err = std::string("prefill: fused timing events: ") + cudaGetErrorString(r);
                return false;
            }
        }
    }
    if (resident_mode) {
        resident_grouped_active = true;
        // Rb owns DMA independently of the expert Stager. Arm before issuing any Rb work.
        grouped_drain.finishing_guard = true;
        ping_pong.resident_error = &err;
    }
    if (!disk_kv && !resident_mode) {
        basalt::log::info("basalt prefill",
                          "layer-grouped prefill: %lld tokens in %zu chunks, %zu super-window(s), %zu group(s) "
                          "(%lld QSA/group, %.1f MiB host Rb, %.1f MiB temp VRAM stage)",
                          (long long) n, chunk_lens.size(), plan.windows.size(), groups.size(), (long long) qsa_per_group,
                          (double) (host_rb.bytes + host_taps.bytes) / 1048576.0,
                          (double) temp_slab.bytes / 1048576.0);
    }

    // Logical counters only. Sample at existing group boundaries, without synchronizing extra work.
    const auto* file = trace_io ? dynamic_cast<const core::FileExpertSource*>(m.src) : nullptr;
    struct GroupIo {
        basalt::kernels::KvDiskCounters kv;
        PrefillStats stats;
        uint64_t ple, file_bytes;
        int64_t reads, file_reads, ram_reads;
    };
    const auto snapshot = [&]() -> GroupIo {
        return {q0.kv_disk->counters(), owner.stats(), ss.ple.table ? ss.ple.table->bytes_read() : 0,
                file ? file->file_read_bytes() : 0, file ? file->reads() : 0,
                file ? file->file_reads() : 0, file ? file->ram_reads() : 0};
    };

    if (core::exp_flag("packed_prefix_shadow") == 1 && disk_fp4 && pos0 == 0 && LB == 0 &&
        LE == g.n_layers && g.n_layers == 40 && total_qsa == 10 && s.page_size == 4 &&
        m.T == 4096 && !m.pp && !m.tp_sync && m.ring_peer == nullptr && m.remote_res == nullptr &&
        m.remote_dev < 0 && owner.adapter_ < 0 && owner.df_layers_.empty() && !owner.df_taps_ &&
        !owner.embd_rows && ss.kv_disk && groups.size() > 1 && plan.windows.size() >= 4 &&
        std::all_of(plan.windows.begin(), plan.windows.end(), [](const SuperWindow& w) {
            return w.chunk_end - w.chunk_begin >= 2 && w.tok_begin % 64 == 0;
        })) {
        bool compatible = true;
        for (int64_t ord = 0; ord < total_qsa; ++ord) {
            const auto& st = ss.qsa_states[ord];
            compatible &= st.kv_disk == ss.kv_disk && st.kv_mode == 1 && st.kv_fp4 &&
                          !st.kv_int8 && !st.kv_hybrid && !st.kv_k8v5;
        }
        if (compatible) {
            const int64_t limit = plan.windows[plan.windows.size() - 2].tok_begin / s.page_size;
            bool enabled = false;
            if (!ss.kv_disk->begin_packed_prefix(limit, enabled, err)) return false;
            if (enabled) {
                packed_scope.disk = ss.kv_disk;
                grouped_drain.finishing_guard = true;
            }
        }
    }

    for (const SuperWindow& win : plan.windows) {
        const size_t w_chunks = win.chunk_end - win.chunk_begin;
        const int64_t win_pos0 = pos0 + win.tok_begin;

        if (w_chunks == 1) {
            if (!core::cuda_drain_error("an error was first seen between the prompt read's chunks")) {
                err = "prefill: a CUDA error was pending between chunks";
                return false;
            }
            if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }
            Chunk chunk(*this, chunk_c0[win.chunk_begin]);
            if (!chunk.execute()) return false;
            const int flow = chunk.finish();
            if (flow < 0) return false;
            if (fused_wait.enabled)
                fused_wait.skip_singleton({chunk.p0, chunk.T, chunk.c_lb, chunk.c_le, true});
            if (flow > 0) break;
            continue;
        }

        std::vector<int64_t> win_tok_off(w_chunks, 0);
        std::vector<size_t> win_byte_off(w_chunks, 0);
        std::vector<size_t> win_chunk_bytes(w_chunks, 0);
        if (groups.size() > 1) {
            int64_t off = 0;
            for (size_t k = 0; k < w_chunks; ++k) {
                win_tok_off[k] = off;
                win_byte_off[k] = (size_t) off * (size_t) rb_row_bytes;
                win_chunk_bytes[k] = (size_t) chunk_lens[win.chunk_begin + k] * (size_t) rb_row_bytes;
                off += chunk_lens[win.chunk_begin + k];
            }
            if (!prefault_started) {
                prefault_started = true;
                prefaulter.start(host_rb.data, win_byte_off, win_chunk_bytes, host_rb.bytes,
                                 host_taps.data, (size_t) tap_bytes_per_chunk, host_taps.bytes);
            }
        }

        for (size_t gi = 0; gi < groups.size(); ++gi) {
            const LayerGroup& grp = groups[gi];
            const bool is_single = (groups.size() == 1);
            const bool is_first = (gi == 0);
            const bool is_last = (gi + 1 == groups.size());
            if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }

            // Stack-local to this (super-window, layer-group). It is never carried across a group or window.
            FusedStageReuse stage_reuse;
            bool stage_reuse_group = false;
            if (stage_reuse_requested && streaming_mode && disk_fp4 && q0.kv_fp4 && q0.kv_mode == 1 &&
                !q0.kv_int8 && !q0.kv_hybrid && !q0.kv_k8v5 && g.n_layers == 40 && g.n_expert == 256 &&
                pos0 == 0 && m.ring == FusedStageReuse::kRing && m.T == 4096 && !is_single && w_chunks >= 2 &&
                dynamic_cast<const core::FileExpertSource*>(m.src) != nullptr) {
                stage_reuse_group = true;
            }
            if (stage_reuse_group)
                stage_reuse.configure(m.src, &basalt::kernels::cpu::expert_layout(), &g, grp.lb, grp.le, m.ring);

            const GroupIo before = trace_io ? snapshot() : GroupIo{};
            int hot[3] = {}, sampled[3] = {};
            const int64_t grp_qsa_count = grp.qsa_end - grp.qsa_begin;
            bool grp_has_staged_qsa = false;
            for (int64_t ord = grp.qsa_begin; ord < grp.qsa_end; ++ord) {
                core::QsaState& st = ss.qsa_states[ord];
                if (st.kv_mode != 1) continue;
                grp_has_staged_qsa = true;
                const basalt::kernels::KvHostPools& sp = stage_slots[(size_t) (ord - grp.qsa_begin)];
                if (st.kv_disk != nullptr) {
                    if (!st.kv_disk->wait_async_flush(err)) return false;
                    const int64_t b_win0 = win_pos0 / s.page_size;
                    const int64_t prev_fl = st.kv_disk->flushed_blocks(st.kv_disk_layer);
                    if (b_win0 > prev_fl) {
                        if (!st.kv_disk->flush_committed(st.kv_disk_layer, b_win0, err)) return false;
                        basalt::kernels::kv_disk_idx_q8p_quantize_range(
                            st.idx_pooled, st.idx_pooled_stride, st.kv_disk->prefetch_dev(st.kv_disk_layer),
                            prev_fl, b_win0, m.cs);
                    }
                    if (win_pos0 > 0) {
                        const int64_t hist_blocks = (win_pos0 + s.page_size - 1) / s.page_size;
                        if (!st.kv_disk->stage_to_device(st.kv_disk_layer, pools_of(sp, m.ident_table),
                                                         hist_blocks, m.cs, err, 0))
                            return false;
                    }
                    if (b_win0 < st.kv_disk->flushed_blocks(st.kv_disk_layer))
                        st.kv_disk->rewind_blocks(st.kv_disk_layer, b_win0);
                } else {
                    if (m.history_busy && !m.sync_history_copy(err)) return false;
                    if (win_pos0 > 0) {
                        const int64_t hist_blocks = (win_pos0 + s.page_size - 1) / s.page_size;
                        if (!basalt::kernels::kv_stage_from_host(pools_of(sp, m.ident_table), st.host,
                                                                 core::qsa_kv_format(st), hist_blocks, s, m.cs)) {
                            err = "prefill: staging KV history";
                            return false;
                        }
                    }
                }
            }

            std::vector<size_t> taps_in_grp;
            if (!is_single && orig_df_taps != nullptr && !is_last && earlier_taps > 0) {
                for (size_t t = 0; t < tap_group.size(); ++t)
                    if (tap_group[t] == (int64_t) gi && tap_slot_idx[t] >= 0) taps_in_grp.push_back(t);
            }
            const bool any_tap_in_grp = !taps_in_grp.empty();
            const bool can_async_tap =
                any_tap_in_grp && taps_in_grp.size() == 1 && owner.df_layers_.size() >= 2;
            const size_t async_tap_t = can_async_tap ? taps_in_grp[0] : 0;
            const size_t async_tap_alt = (async_tap_t == 0) ? 1 : 0;

            const bool use_pp_save = pp_ready && !is_single && is_first && !ple_on && !grp_stream_adapted[gi] && w_chunks >= 2;
            const bool use_pp_both = pp_ready && !is_single && !is_first && !is_last && !grp_stream_adapted[gi] && w_chunks >= 2;
            const bool use_pp = use_pp_save || use_pp_both;
            if (use_pp) {
                ping_pong.reset_group();
                if (use_pp_both) {
                    for (size_t init_k = 0; init_k < 2; ++init_k) {
                        RbPingPong::Job j;
                        j.load_host = reinterpret_cast<uint16_t*>(host_rb.data) + win_tok_off[init_k] * D;
                        j.load_bytes = win_chunk_bytes[init_k];
                        j.parity = (int) (init_k & 1);
                        j.load_chunk = (int64_t) init_k;
                        ping_pong.enqueue(std::move(j));
                    }
                }
            } else {
                m.Rb = rb_base;
            }

            for (size_t k = 0; k < w_chunks; ++k) {
                if (!core::cuda_drain_error("an error was first seen between the prompt read's chunks")) {
                    err = "prefill: a CUDA error was pending between chunks";
                    return false;
                }
                if (owner.should_stop && owner.should_stop()) { err = "cancelled"; return false; }

                // Same two IDs per layer at entry to chunks 0, 1 and last, independent of group width.
                // Skip GPU/RAM copies. A partial or unknown mapping is not counted as fully hot.
                if (file && m.host_res && g.n_expert > 0 && (k < 2 || k + 1 == w_chunks)) {
                    const int slot = k < 2 ? (int) k : 2;
                    for (int64_t l = grp.lb; l < grp.le; ++l) {
                        for (int j = 0; j < 2; ++j) {
                            const int64_t e = (37 * l + 131 * j + 17) % g.n_expert;
                            if (m.host_res[l * g.n_expert + e] >= 0) continue;
                            uint64_t bytes = 0;
                            const bool ready = file->mapped_cache_hot(l, e, bytes);
                            if (!bytes) continue;
                            ++sampled[slot];
                            if (ready) ++hot[slot];
                        }
                    }
                }
                const size_t ci = win.chunk_begin + k;
                const int parity = (int) (k & 1);
                uint16_t* const rb_slot =
                    is_single ? nullptr : (reinterpret_cast<uint16_t*>(host_rb.data) + win_tok_off[k] * D);

                if (use_pp_both) {
                    if (!ping_pong.wait_loaded(parity, (int64_t) k, err)) return false;
                    if (cudaStreamWaitEvent(m.cs, ping_pong.load_done[parity], 0) != cudaSuccess) {
                        err = std::string("prefill: waiting for grouped Rb preload: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    m.Rb = ping_pong.dev_slot[parity];
                } else if (use_pp_save) {
                    if (!ping_pong.wait_free(parity, err)) return false;
                    if (k >= 2 && cudaStreamWaitEvent(m.cs, ping_pong.save_done[parity], 0) != cudaSuccess) {
                        err = std::string("prefill: waiting for grouped Rb save slot: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    m.Rb = ping_pong.dev_slot[parity];
                }

                if (use_pp && can_async_tap) {
                    const int64_t col_delta = parity == 0 ? 0 : ((int64_t) async_tap_alt - (int64_t) async_tap_t);
                    owner.df_taps_ = orig_df_taps + col_delta * N;
                } else {
                    owner.df_taps_ = orig_df_taps;
                }

                Chunk chunk(*this, chunk_c0[ci], grp.lb, grp.le);
                chunk.grouped = !is_single;
                if (fused_wait.enabled) {
                    fused_wait.begin_chunk({chunk.p0, chunk.T, chunk.c_lb, chunk.c_le, false, k == 0},
                                           chunk.stream_all, chunk.grouped);
                    if (chunk.stream_all && fused_wait.valid) {
                        chunk.fused_wait = &fused_wait;
                        if (fused_gpu) chunk.fused_wait_gpu = &*fused_gpu;
                    }
                }
                chunk.grouped_first = is_first;
                chunk.grouped_last = is_last;
                chunk.grouped_stage_live = resident_grouped_stage_live(resident_mode, grp_has_staged_qsa);
                chunk.grouped_rb_preloaded = use_pp_both;
                chunk.grouped_rb_host = rb_slot;
                chunk.grouped_stages = static_cast<const basalt::kernels::KvHostPools*>(
                    resident_grouped_stage_ptr(resident_mode, grp_qsa_count,
                                               grp_qsa_count > 0 ? stage_slots.data() : nullptr));
                chunk.grouped_qsa_base = grp.qsa_begin;
                chunk.grouped_qsa_count = grp_qsa_count;
                chunk.ple_pending = ple_on && is_first;
                chunk.stage_reuse = stage_reuse_group ? &stage_reuse : nullptr;

                if (!chunk.execute()) return false;

                if (is_single) {
                    const int flow = chunk.finish();
                    if (flow < 0) return false;
                    if (flow > 0) break;
                } else if (use_pp) {
                    if (!chunk.finish_grouped_async()) return false;
                    if (cudaEventRecord(ping_pong.comp_done[parity], m.cs) != cudaSuccess) {
                        err = std::string("prefill: recording grouped Rb compute event: ") +
                              cudaGetErrorString(cudaGetLastError());
                        return false;
                    }
                    RbPingPong::Job j;
                    j.save_host = rb_slot;
                    j.save_bytes = win_chunk_bytes[k];
                    j.parity = parity;
                    if (use_pp_save) {
                        j.mark_free = true;
                        j.pf_wait_chunk = k + 1;
                    } else if (k + 2 < w_chunks) {
                        j.load_host = reinterpret_cast<uint16_t*>(host_rb.data) + win_tok_off[k + 2] * D;
                        j.load_bytes = win_chunk_bytes[k + 2];
                        j.load_chunk = (int64_t) (k + 2);
                    }
                    if (can_async_tap) {
                        const int64_t nt = owner.dflash2_tap_rows(chunk.T);
                        if (nt > 0) {
                            const size_t col = parity == 0 ? async_tap_t : async_tap_alt;
                            const size_t row_bytes = (size_t) N * sizeof(float);
                            const size_t src_pitch = (size_t) owner.df_ld_ * sizeof(float);
                            uint8_t* dst = host_taps.data + (k * (size_t) earlier_taps + (size_t) tap_slot_idx[async_tap_t]) *
                                                                (size_t) tap_slot_bytes;
                            j.save_taps.push_back(RbPingPong::TapCopy{
                                dst, row_bytes, orig_df_taps + col * N, src_pitch, row_bytes, (size_t) nt});
                        }
                    }
                    ping_pong.enqueue(std::move(j));
                    if (any_tap_in_grp && !can_async_tap) {
                        const int64_t nt = owner.dflash2_tap_rows(chunk.T);
                        if (nt > 0) {
                            if (is_first && !prefaulter.wait_chunk(k + 1)) { err = "cancelled"; return false; }
                            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                                err = std::string("prefill: syncing drafter taps: ") +
                                      cudaGetErrorString(cudaGetLastError());
                                return false;
                            }
                            const size_t row_bytes = (size_t) N * sizeof(float);
                            const size_t src_pitch = (size_t) owner.df_ld_ * sizeof(float);
                            for (size_t t : taps_in_grp) {
                                uint8_t* dst = host_taps.data + (k * (size_t) earlier_taps + (size_t) tap_slot_idx[t]) *
                                                                    (size_t) tap_slot_bytes;
                                if (cudaMemcpy2D(dst, row_bytes, orig_df_taps + t * N, src_pitch, row_bytes,
                                                 (size_t) nt, cudaMemcpyDefault) != cudaSuccess) {
                                    grouped_drain.unconfirmed_tap_copy = true;
                                    err = std::string("prefill: saving drafter taps: ") +
                                          cudaGetErrorString(cudaGetLastError());
                                    return false;
                                }
                            }
                        }
                    }
                } else if (!is_last) {
                    if (is_first && !prefaulter.wait_chunk(k + 1)) { err = "cancelled"; return false; }
                    if (!chunk.finish_grouped_step(rb_slot)) return false;
                    if (any_tap_in_grp) {
                        const int64_t nt = owner.dflash2_tap_rows(chunk.T);
                        if (nt > 0) {
                            const size_t row_bytes = (size_t) N * sizeof(float);
                            const size_t src_pitch = (size_t) owner.df_ld_ * sizeof(float);
                            for (size_t t : taps_in_grp) {
                                uint8_t* dst = host_taps.data + (k * (size_t) earlier_taps + (size_t) tap_slot_idx[t]) *
                                                                    (size_t) tap_slot_bytes;
                                if (cudaMemcpy2D(dst, row_bytes, orig_df_taps + t * N, src_pitch, row_bytes,
                                                 (size_t) nt, cudaMemcpyDefault) != cudaSuccess) {
                                    grouped_drain.unconfirmed_tap_copy = true;
                                    err = std::string("prefill: saving drafter taps: ") +
                                          cudaGetErrorString(cudaGetLastError());
                                    return false;
                                }
                            }
                        }
                    }
                } else {
                    if (orig_df_taps != nullptr && earlier_taps > 0) {
                        const int64_t nt = owner.dflash2_tap_rows(chunk.T);
                        if (nt > 0) {
                            if (cudaStreamSynchronize(m.cs) != cudaSuccess) {
                                err = std::string("prefill: syncing final drafter taps: ") +
                                      cudaGetErrorString(cudaGetLastError());
                                return false;
                            }
                            const size_t row_bytes = (size_t) N * sizeof(float);
                            const size_t dst_pitch = (size_t) owner.df_ld_ * sizeof(float);
                            for (size_t t = 0; t < tap_group.size(); ++t) {
                                if (tap_slot_idx[t] < 0) continue;
                                const uint8_t* src = host_taps.data +
                                                     (k * (size_t) earlier_taps + (size_t) tap_slot_idx[t]) *
                                                         (size_t) tap_slot_bytes;
                                if (cudaMemcpy2D(orig_df_taps + t * N, dst_pitch, src, row_bytes, row_bytes,
                                                 (size_t) nt, cudaMemcpyDefault) != cudaSuccess) {
                                    grouped_drain.unconfirmed_tap_copy = true;
                                    err = std::string("prefill: restoring drafter taps: ") +
                                          cudaGetErrorString(cudaGetLastError());
                                    return false;
                                }
                            }
                        }
                    }
                    const int flow = chunk.finish();
                    if (flow < 0) return false;
                    if (flow > 0) break;
                }
            }
            if (stage_reuse_group) {
                stage_reuse.invalidate();
                basalt::log::info("basalt prefill", "grouped_fused_stage_reuse pos=%lld group=%zu active_chunks=%llu hits=%llu upload_saved_B=%llu",
                    (long long) win_pos0, gi, (unsigned long long) stage_reuse.active_chunks,
                    (unsigned long long) stage_reuse.hits, (unsigned long long) stage_reuse.upload_bytes_saved);
            }

            owner.df_taps_ = orig_df_taps;
            if (use_pp) {
                if (!ping_pong.wait_idle(err)) return false;
                m.Rb = rb_base;
            }
            if (is_first && !is_single) prefaulter.finish();

            if (grp_has_staged_qsa) {
                if (ss.kv_disk != nullptr) {
                    if (!ss.kv_disk->wait_async_flush(err)) return false;
                    const int64_t win_end = win_pos0 + win.tok_count;
                    if (win_end % s.page_size != 0) {
                        for (int64_t ord = grp.qsa_begin; ord < grp.qsa_end; ++ord) {
                            core::QsaState& st = ss.qsa_states[ord];
                            if (st.kv_mode != 1 || st.kv_disk == nullptr) continue;
                            const basalt::kernels::KvHostPools& sp = stage_slots[(size_t) (ord - grp.qsa_begin)];
                            if (!st.kv_disk->copy_tail_block_to_ring(st.kv_disk_layer, pools_of(sp, m.ident_table),
                                                                     win_end / s.page_size, m.cs, err))
                                return false;
                        }
                    }
                } else if (m.history_busy) {
                    if (!m.sync_history_copy(err)) return false;
                }
            }
            if (trace_io) {
                const auto after = snapshot();
                const auto& a = before.kv;
                const auto& b = after.kv;
                basalt::log::info("basalt prefill",
                    "disk_group_io pos=%lld group=%zu lb=%lld le=%lld chunks=%zu file_src=%d "
                    "kv_read_B=%llu kv_write_B=%llu disk_reads=%llu disk_writes=%llu read_batches=%llu "
                    "write_batches=%llu ring=%llu pf_reads=%llu pf_hits=%llu pf_batches=%llu "
                    "ple_B=%llu file_B=%llu reads=%lld file_reads=%lld ram_reads=%lld "
                    "streamed=%lld dma=%lld resident=%lld host_ms=%.3f hot0=%d/%d hot1=%d/%d hot_last=%d/%d",
                    (long long) win_pos0, gi, (long long) grp.lb, (long long) grp.le, w_chunks, int(file != nullptr),
                    (unsigned long long) (b.bytes_read - a.bytes_read), (unsigned long long) (b.bytes_written - a.bytes_written),
                    (unsigned long long) (b.disk_reads - a.disk_reads), (unsigned long long) (b.disk_writes - a.disk_writes),
                    (unsigned long long) (b.read_batches - a.read_batches), (unsigned long long) (b.write_batches - a.write_batches),
                    (unsigned long long) (b.ring_copies - a.ring_copies), (unsigned long long) (b.prefetch_reads - a.prefetch_reads),
                    (unsigned long long) (b.prefetch_hits - a.prefetch_hits), (unsigned long long) (b.prefetch_batches - a.prefetch_batches),
                    (unsigned long long) (after.ple - before.ple), (unsigned long long) (after.file_bytes - before.file_bytes),
                    (long long) (after.reads - before.reads), (long long) (after.file_reads - before.file_reads),
                    (long long) (after.ram_reads - before.ram_reads),
                    (long long) (after.stats.experts_streamed - before.stats.experts_streamed),
                    (long long) (after.stats.experts_dma - before.stats.experts_dma),
                    (long long) (after.stats.experts_resident - before.stats.experts_resident),
                    after.stats.ms_experts_host - before.stats.ms_experts_host,
                    hot[0], sampled[0], hot[1], sampled[1], hot[2], sampled[2]);
            }
        }
    }

    if (!packed_scope.finish(err)) return false;
    // finish can clear the Stager copy marker before a subsequent disk/history failure.
    grouped_drain.finishing_guard = grouped_drain.guarded();
    const bool ok = finish();
    if (ok) grouped_drain.finishing_guard = false;
    if (ok && fused_wait.enabled) {
        (void) fused_wait.seal();
        if (fused_gpu) {
            // Existing successful finish() drain is the lifetime/error proof for collecting timings.
            if (fused_wait.valid) {
                const auto r = fused_gpu->collect(fused_wait.split_candidate.calls, fused_wait.split_candidate_first);
                if (r != cudaSuccess) {
                    err = std::string("prefill: collecting fused timing events: ") + cudaGetErrorString(r);
                    return false;
                }
            }
            if (const auto r = fused_gpu->release_events(); r != cudaSuccess) {
                err = std::string("prefill: releasing fused timing events: ") + cudaGetErrorString(r);
                return false;
            }
        }
        try {
            const std::string line = fused_wait.format();
            if (!line.empty()) basalt::log::info("basalt prefill", "%s", line.c_str());
            if (fused_gpu) {
                const auto summary = fused_gpu->summary();
                basalt::log::info("basalt prefill", "%s", summary.c_str());
                if (fused_gpu->valid && fused_gpu->collected)
                    for (size_t i=0; i<fused_gpu->selected; ++i) {
                        const auto detail = fused_gpu->sample(i);
                        basalt::log::info("basalt prefill", "%s", detail.c_str());
                    }
            }
        } catch (...) {
            // Diagnostic formatting must not change the prefill result.
        }
    }
    return ok;
}

}  // namespace basalt::prefill
