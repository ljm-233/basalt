// src/core/checkpoint_transfer.cpp - a conversation checkpoint's running state between the device and the host.
#include "basalt/core/checkpoint_transfer.hpp"

#include "basalt/core/device_copy.hpp"
#include "basalt/core/on_device.hpp"
#include "basalt/core/ram_load.hpp"
#include "basalt/core/region_copy.hpp"
#include "basalt/platform/memory.hpp"
#include "basalt/platform/process.hpp"

#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <thread>
#include <limits>

namespace basalt::core {
namespace {

bool lock_block(void* p, size_t bytes) {
    uint64_t allowance = 0;
    std::string why;
    if (host_pin_budget(allowance, why) && allowance < bytes) return false;
    if (cudaHostRegister(p, bytes, cudaHostRegisterPortable) == cudaSuccess) return true;
    cudaGetLastError();
    return false;
}

bool unlock_block_checked(void* p) {
    if (cudaHostUnregister(p) == cudaSuccess) return true;
    (void) cudaGetLastError();
    return false;
}

void unlock_block(void* p) {
    (void) unlock_block_checked(p);
}

bool fail(std::string& error, const char* what, cudaError_t status) {
    error = std::string("checkpoint transfer ") + what + ": " + cudaGetErrorString(status);
    return false;
}

// Verify before snapshot/copy submission, including direct fallbacks. A deferral without a spare has no owner.
bool transfer_device(int expected, cudaStream_t stream, int& device, std::string& error) {
    if (const auto e = cudaGetDevice(&device); e != cudaSuccess) return fail(error, "select copy device", e);
    if (expected >= 0 && device != expected) {
        error = "checkpoint transfer: device mismatch";
        return false;
    }
#if CUDART_VERSION >= 12080
    if (stream && stream != cudaStreamLegacy && stream != cudaStreamPerThread) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        if (const auto e = cudaStreamIsCapturing(stream, &capture); e != cudaSuccess)
            return fail(error, "query caller capture", e);
        if (capture != cudaStreamCaptureStatusNone) {
            error = "checkpoint transfer: caller stream is capturing";
            return false;
        }
        int owner = -1;
        if (const auto e = cudaStreamGetDevice(stream, &owner); e != cudaSuccess)
            return fail(error, "query caller stream device", e);
        if (owner != device) {
            error = "checkpoint transfer: caller stream device mismatch";
            return false;
        }
    }
#endif
    return true;
}

// One process-lifetime host-only timer, shared by exceptional recovery and ordinary event waits.
// No driver calls, logging locks, or allocation after arming. An expired slot wins a CAS against disarm.
class CheckpointWaitMonitor {
    using Tick = int64_t;
    static Tick now() noexcept {
        return std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
    }
    std::array<std::atomic<Tick>, 32> slots_{};
    std::atomic<uint64_t> wake_{0};
    void loop() noexcept {
        for (;;) {
            const auto seen = wake_.load(std::memory_order_acquire);
            bool active = false;
            const Tick time = now();
            for (auto& slot : slots_) {
                Tick deadline = slot.load(std::memory_order_acquire);
                if (deadline <= 0) continue;
                active = true;
                if (time >= deadline && slot.compare_exchange_strong(deadline, -1,
                        std::memory_order_acq_rel)) platform::hard_exit(1);
            }
            if (active) std::this_thread::sleep_for(std::chrono::milliseconds(2));
            else wake_.wait(seen, std::memory_order_acquire);
        }
    }
    CheckpointWaitMonitor() { std::thread([this] { loop(); }).detach(); }
public:
    static CheckpointWaitMonitor& get() {
        // The engine can still own checkpoints during static shutdown; never tear this timer down first.
        static auto* monitor = new CheckpointWaitMonitor;
        return *monitor;
    }
    int arm(std::chrono::seconds limit) noexcept {
        const Tick deadline = now() + std::chrono::duration_cast<std::chrono::nanoseconds>(limit).count();
        for (size_t i = 0; i < slots_.size(); ++i) {
            Tick empty = 0;
            if (!slots_[i].compare_exchange_strong(empty, deadline, std::memory_order_acq_rel)) continue;
            wake_.fetch_add(1, std::memory_order_release);
            wake_.notify_one();
            return (int) i;
        }
        platform::hard_exit(1);   // cannot guarantee an already active transfer's owner
    }
    void disarm(int i) noexcept {
        Tick deadline = slots_[(size_t) i].load(std::memory_order_acquire);
        if (deadline <= 0 || !slots_[(size_t) i].compare_exchange_strong(
                deadline, 0, std::memory_order_acq_rel)) platform::hard_exit(1);
    }
};

class CheckpointWait {
    CheckpointWaitMonitor* monitor_;
    int slot_;
public:
    explicit CheckpointWait(std::chrono::seconds limit) noexcept {
        try { monitor_ = &CheckpointWaitMonitor::get(); slot_ = monitor_->arm(limit); }
        catch (...) { platform::hard_exit(1); }
    }
    ~CheckpointWait() { monitor_->disarm(slot_); }
    CheckpointWait(const CheckpointWait&) = delete;
    CheckpointWait& operator=(const CheckpointWait&) = delete;
};

// Recovery cannot return or free owners while a possibly submitted copy is unconfirmed.
void drain_or_stop(int device, cudaStream_t first, bool have_second = false,
                   cudaStream_t second = nullptr) noexcept {
    CheckpointWait recovery(std::chrono::seconds(5));
    int current = -1;
    if (device < 0 || cudaGetDevice(&current) != cudaSuccess || current != device)
        platform::hard_exit(1);
    const bool a = cudaStreamSynchronize(first) == cudaSuccess;
    const bool b = !have_second || first == second || cudaStreamSynchronize(second) == cudaSuccess;
    if ((!a || !b) && cudaDeviceSynchronize() != cudaSuccess) platform::hard_exit(1);
}

template <typename Segment>
bool validate_segments(const std::vector<Segment>& segments, std::string& error) {
    for (const Segment& s : segments) {
        size_t seg_bytes = 0;
        for (const DeviceRegion& r : s.regions) {
            if (r.bytes == 0) continue;
            if (!r.dev || !s.host) {
                error = "checkpoint transfer: a running-state region has no buffer";
                return false;
            }
            if (r.bytes > std::numeric_limits<size_t>::max() - seg_bytes) {
                error = "checkpoint transfer: segment byte size overflows";
                return false;
            }
            seg_bytes += r.bytes;
        }
    }
    return true;
}

}  // namespace

const HostPin kCheckpointPin = {lock_block, unlock_block, unlock_block_checked};

uint64_t checkpoint_ram_room() {
    bool known = false;
    const uint64_t usable = platform::ram_budget(&known);
    const uint64_t floor = platform::kRamHardFloor + CheckpointDeferral::kBounceBytes;
    return known && usable > floor ? usable - floor : 0;
}

bool host_range_pinned(const void* p) {
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, p) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return a.type == cudaMemoryTypeHost;
}

void map_copy_target(void* host, size_t bytes) {
    if (host == nullptr || bytes == 0 || !any_integrated_device()) return;
    cudaPointerAttributes a{};
    if (cudaPointerGetAttributes(&a, host) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    if (a.type == cudaMemoryTypeUnregistered) platform::map_fresh(host, bytes);
}

bool checkpoint_copy_out(const std::vector<SaveSegment>& segments, cudaStream_t stream, std::string& error) {
    if (!validate_segments(segments, error)) return false;
    int device = -1;
    if (!transfer_device(-1, stream, device, error)) return false;
    bool queued = false;
    for (const SaveSegment& s : segments) {
        map_copy_target(s.host, s.bytes());
        size_t at = 0;
        for (const DeviceRegion& r : s.regions) {
            if (r.bytes == 0) continue;
            if (const cudaError_t e = cudaMemcpyAsync(s.host + at, r.dev, r.bytes, cudaMemcpyDeviceToHost, stream); e != cudaSuccess) {
                drain_or_stop(device, stream);
                return fail(error, "copy out", e);
            }
            queued = true;
            at += r.bytes;
        }
    }
    if (queued)
        if (const cudaError_t e = cudaStreamSynchronize(stream); e != cudaSuccess) {
            drain_or_stop(device, stream);
            return fail(error, "synchronize", e);
        }
    return true;
}

bool checkpoint_copy_in(const std::vector<RestoreSegment>& segments, cudaStream_t stream, std::string& error) {
    if (!validate_segments(segments, error)) return false;
    int device = -1;
    if (!transfer_device(-1, stream, device, error)) return false;
    bool queued = false;
    for (const RestoreSegment& s : segments) {
        size_t at = 0;
        for (const DeviceRegion& r : s.regions) {
            if (r.bytes == 0) continue;
            if (const cudaError_t e = cudaMemcpyAsync(r.dev, s.host + at, r.bytes, cudaMemcpyHostToDevice, stream); e != cudaSuccess) {
                drain_or_stop(device, stream);
                return fail(error, "copy in", e);
            }
            queued = true;
            at += r.bytes;
        }
    }
    // the host bytes are free to move once the last copy has left them
    if (queued)
        if (const cudaError_t e = cudaStreamSynchronize(stream); e != cudaSuccess) {
            drain_or_stop(device, stream);
            return fail(error, "synchronize", e);
        }
    return true;
}

bool running_copy_out(const RunningState& rs, uint8_t* host, std::string& error) {
    uint8_t* at = host + rs.head.size();
    if (!rs.regions.empty() && !checkpoint_copy_out({{at, rs.regions}}, (cudaStream_t) rs.stream, error)) return false;
    size_t skip = rs.regions_bytes();
    if (!rs.peer_regions.empty()) {
        const OnDevice on(rs.peer_device);
        if (!on.ok()) { error = "cannot select checkpoint peer device"; return false; }
        if (!checkpoint_copy_out({{at + skip, rs.peer_regions}}, (cudaStream_t) rs.peer_stream, error)) return false;
    }
    skip += RunningState::sum(rs.peer_regions);
    for (const RunningState::LaterCard& c : rs.further) {
        if (c.regions.empty()) continue;
        const OnDevice on(c.device);
        if (!on.ok()) { error = "cannot select later checkpoint device"; return false; }
        if (!checkpoint_copy_out({{at + skip, c.regions}}, (cudaStream_t) c.stream, error)) return false;
        skip += RunningState::sum(c.regions);
    }
    return true;
}

bool running_copy_in(const RunningState& rs, const uint8_t* host, std::string& error) {
    const uint8_t* at = host + rs.head.size();
    if (!rs.regions.empty() && !checkpoint_copy_in({{at, rs.regions}}, (cudaStream_t) rs.stream, error)) return false;
    size_t skip = rs.regions_bytes();
    if (!rs.peer_regions.empty()) {
        const OnDevice on(rs.peer_device);
        if (!on.ok()) { error = "cannot select checkpoint peer device"; return false; }
        if (!checkpoint_copy_in({{at + skip, rs.peer_regions}}, (cudaStream_t) rs.peer_stream, error)) return false;
    }
    skip += RunningState::sum(rs.peer_regions);
    for (const RunningState::LaterCard& c : rs.further) {
        if (c.regions.empty()) continue;
        const OnDevice on(c.device);
        if (!on.ok()) { error = "cannot select later checkpoint device"; return false; }
        if (!checkpoint_copy_in({{at + skip, c.regions}}, (cudaStream_t) c.stream, error)) return false;
        skip += RunningState::sum(c.regions);
    }
    return true;
}

CheckpointDeferral::~CheckpointDeferral() { release(); }

void CheckpointDeferral::release() {
    const OnDevice on(device_);
    if (!on.ok()) {
        if (dst_ || stream_ || spare_ || bounce_ || snapshot_ || landed_ || caller_) platform::hard_exit(1);
        device_ = -1;
        cap_ = 0;
        tail_.clear();
        return;
    }
    if (dst_) drain_or_stop(device_, caller_, true, stream_);
    if (landed_) cudaEventDestroy(landed_);
    if (snapshot_) cudaEventDestroy(snapshot_);
    if (stream_) cudaStreamDestroy(stream_);
    if (spare_) cudaFree(spare_);
    if (bounce_) cudaFreeHost(bounce_);
    spare_ = nullptr;
    bounce_ = nullptr;
    stream_ = caller_ = nullptr;
    snapshot_ = landed_ = nullptr;
    cap_ = 0;
    device_ = -1;
    dst_ = nullptr;
    tail_.clear();
}

bool CheckpointDeferral::reserve(size_t bytes, std::string& error) {
    if (!bytes) return true;
    if (device_ >= 0) {
        int current = -1;
        if (!transfer_device(device_, nullptr, current, error)) return false;
    }
    if (bytes <= cap_) return true;
    if (dst_ && !finish(error)) return false;
    release();
    if (stream_ || spare_ || bounce_ || snapshot_ || landed_) {
        error = "checkpoint transfer: could not release the previous device allocation";
        return false;
    }
    int dev = -1;
    if (const auto e = cudaGetDevice(&dev); e != cudaSuccess) return fail(error, "select reserve device", e);
    device_ = dev;
    cudaError_t e = cudaStreamCreateWithFlags(&stream_, cudaStreamNonBlocking);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&snapshot_, cudaEventDisableTiming);
    if (e == cudaSuccess) e = cudaEventCreateWithFlags(&landed_, cudaEventDisableTiming);
    if (e != cudaSuccess) {
        release();
        (void) cudaGetLastError();   // the caller only warns: this failure must not stay the thread's last error for the next launch check
        error = std::string("cannot create the deferred checkpoint stream: ") + cudaGetErrorString(e);
        return false;
    }
    e = cudaMalloc((void**) &spare_, bytes);
    if (e == cudaSuccess) e = cudaHostAlloc((void**) &bounce_, kBounceBytes, cudaHostAllocPortable);
    if (e != cudaSuccess) {
        release();
        (void) cudaGetLastError();   // the caller only warns: this failure must not stay the thread's last error for the next launch check
        error = std::string("cannot allocate the deferred checkpoint buffer: ") + cudaGetErrorString(e);
        return false;
    }
    cap_ = bytes;
    return true;
}

bool CheckpointDeferral::save(const std::vector<SaveSegment>& segments, cudaStream_t stream, const void* key, std::string& error) {
    int current = -1;
    if (!transfer_device(device_, stream, current, error)) return false;
    if (dst_ && !finish(error)) return false;
    if (!validate_segments(segments, error)) return false;
    size_t total = 0, loose = 0;
    bool overflow = false;
    // Classify each host segment once, before reserving space or submitting copies.
    std::vector<bool> pinned;
    pinned.reserve(segments.size());
    for (const SaveSegment& s : segments) {
        const size_t n = s.bytes();
        if (n > std::numeric_limits<size_t>::max() - total) {
            overflow = true;
            break;
        }
        total += n;
        pinned.push_back(n && host_range_pinned(s.host));
        if (n && !pinned.back()) loose += n;
    }
    // host bytes the driver would stage itself make the copy wait for the host: more than the bounce buffer holds, and
    // the save is made at once instead
    if (overflow || !spare_ || !key || total > cap_ || !total || loose > kBounceBytes)
        return checkpoint_copy_out(segments, stream, error);
    // No tail-vector growth after the first snapshot or deferred copy has been submitted.
    tail_.clear();
    tail_.reserve(segments.size());
    // snapshot: every region into the spare, in the stream's order, so work queued after this call cannot change it (a
    // launch per segment, not a copy per region)
    size_t at = 0;
    for (const SaveSegment& s : segments) {
        const size_t n = s.bytes();
        if (n == 0) continue;
        if (const cudaError_t e = regions_gather(s.regions, spare_ + at, stream); e != cudaSuccess) {
            drain_or_stop(device_, stream);
            return fail(error, "snapshot", e);
        }
        at += n;
    }
    cudaError_t e = cudaEventRecord(snapshot_, stream);
    if (e != cudaSuccess) {
        drain_or_stop(device_, stream);
        return fail(error, "snapshot order", e);
    }
    if ((e = cudaStreamWaitEvent(stream_, snapshot_, 0)) != cudaSuccess) {
        drain_or_stop(device_, stream, true, stream_);
        return fail(error, "snapshot order", e);
    }
    // one host copy per segment; a segment on ordinary memory goes through the bounce buffer and is copied on at finish()
    size_t from = 0, bounced = 0;
    for (size_t i = 0; i < segments.size(); ++i) {
        const SaveSegment& s = segments[i];
        const size_t n = s.bytes();
        if (n == 0) continue;
        const bool direct = pinned[i];
        if (!direct && (bounced > kBounceBytes || n > kBounceBytes - bounced)) {
            drain_or_stop(device_, stream, true, stream_);
            tail_.clear();
            error = "checkpoint transfer: bounce buffer capacity exceeded";
            return false;
        }
        uint8_t* to = direct ? s.host : bounce_ + bounced;
        if (!direct) {
            tail_.push_back({s.host, bounce_ + bounced, n});
            bounced += n;
        }
        if (e = cudaMemcpyAsync(to, spare_ + from, n, cudaMemcpyDeviceToHost, stream_); e != cudaSuccess) {
            drain_or_stop(device_, stream, true, stream_);
            tail_.clear();
            return fail(error, "copy out", e);
        }
        from += n;
    }
    if (e = cudaEventRecord(landed_, stream_); e != cudaSuccess) {
        drain_or_stop(device_, stream, true, stream_);
        tail_.clear();
        return fail(error, "copy out", e);
    }
    caller_ = stream;
    dst_ = key;
    return true;
}

bool CheckpointDeferral::restore(const std::vector<RestoreSegment>& segments, cudaStream_t stream, std::string& error) {
    int current = -1;
    if (!transfer_device(device_, stream, current, error)) return false;
    if (!finish(error)) return false;
    if (!validate_segments(segments, error)) return false;
    size_t total = 0;
    bool overflow = false;
    for (const RestoreSegment& s : segments) {
        const size_t n = s.bytes();
        if (n > std::numeric_limits<size_t>::max() - total) {
            overflow = true;
            break;
        }
        total += n;
    }
    if (overflow || !spare_ || total > cap_) return checkpoint_copy_in(segments, stream, error);
    // one host copy a segment into the spare, then one launch spreads it over the regions
    size_t at = 0;
    bool queued = false;
    for (const RestoreSegment& s : segments) {
        const size_t n = s.bytes();
        if (n == 0) continue;
        if (const cudaError_t e = cudaMemcpyAsync(spare_ + at, s.host, n, cudaMemcpyHostToDevice, stream); e != cudaSuccess) {
            drain_or_stop(device_, stream);
            return fail(error, "copy in", e);
        }
        queued = true;
        if (const cudaError_t e = regions_scatter(s.regions, spare_ + at, stream); e != cudaSuccess) {
            drain_or_stop(device_, stream);
            return fail(error, "copy in", e);
        }
        at += n;
    }
    // the host bytes are free to move once the copy has left them
    if (queued)
        if (const cudaError_t e = cudaStreamSynchronize(stream); e != cudaSuccess) {
            drain_or_stop(device_, stream);
            return fail(error, "synchronize", e);
        }
    return true;
}

bool CheckpointDeferral::finish(std::string& error) {
    if (!dst_) return true;
    // Cover the first blocking driver call as well as error recovery. This is the ordinary
    // engine watchdog's default timescale, not the much shorter recovery window.
    CheckpointWait initial_wait(std::chrono::seconds(60));
    const OnDevice on(device_);
    if (!on.ok()) platform::hard_exit(1);
    const cudaError_t c = cudaEventSynchronize(landed_);
    if (c != cudaSuccess) drain_or_stop(device_, caller_, true, stream_);
    if (c == cudaSuccess)
        for (const Bounced& b : tail_) std::memcpy(b.host, b.bounce, b.bytes);
    tail_.clear();
    dst_ = nullptr;
    caller_ = nullptr;
    if (c == cudaSuccess) return true;
    error = std::string("conversation checkpoint deferred copy: ") + cudaGetErrorString(c);
    return false;
}

}  // namespace basalt::core
