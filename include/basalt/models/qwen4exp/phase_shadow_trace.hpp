#pragma once
// B153-R2 default-off single-slot observation.  Fixed-capacity, read-only trace:
//   * request epoch / final request boundary;
//   * window denominator, admission/exclusion/failure/overflow counts;
//   * full route D (layer, expert, route_available_ns, actual kind) and actual CPU/file jobs F;
//   * C_host bitmap (10240 bits = 1280 B) at each admitted window or explicit unknown;
//   * native rank decision boundary / real plan order / stages / publish ok-fail-unknown.
// No GPU sync, no model-file read, no prefetch/swap/prediction, no per-expert hot-path fprintf.
#include "basalt/core/diag.hpp"
#include <atomic>
#include <chrono>
#include <cstdarg>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace basalt::core::phase_shadow {

inline bool enabled() noexcept {
    static const bool on = []() noexcept {
        try {
            return basalt::core::exp_flag("phase_shadow_trace", 0.0) == 1.0;
        } catch (...) {
            return false;
        }
    }();
    return on;
}

inline uint64_t now() noexcept {
    return (uint64_t) std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

constexpr int kLayers = 40;
constexpr int kExperts = 256;
constexpr int kResBits = kLayers * kExperts;          // 10240
constexpr size_t kResBytes = (size_t) kResBits / 8;   // 1280
constexpr size_t kMaxRoutes = 512;                    // 40 * 8 = 320 normal, 40 * 10 fits
constexpr size_t kMaxJobs = 512;
constexpr size_t kMaxHints = 64;
constexpr size_t kMaxPlanItems = 128;
constexpr size_t kOutBytes = 196608;                  // 192 KiB fixed batch buffer

enum ExclReason : uint8_t {
    ExclNone = 0, ExclNotSingleToken, ExclPrompt, ExclTp, ExclPeer, ExclMultiGpu, ExclStages,
    ExclXPeers, ExclPoolUser, ExclShape, ExclEarlyReturn, ExclOverlap, ExclCount
};

inline const char* excl_reason_name(uint8_t r) noexcept {
    switch (r) {
        case ExclNone: return "none";
        case ExclNotSingleToken: return "not_single_token";
        case ExclPrompt: return "prompt";
        case ExclTp: return "tp";
        case ExclPeer: return "peer";
        case ExclMultiGpu: return "multi_gpu";
        case ExclStages: return "stages";
        case ExclXPeers: return "xpeers";
        case ExclPoolUser: return "pool_user";
        case ExclShape: return "shape";
        case ExclEarlyReturn: return "early_return";
        case ExclOverlap: return "overlap";
        default: return "unknown";
    }
}

enum CandReason : uint8_t {
    CandOk = 0, CandMultiGpu, CandStages, CandXPeers, CandTp, CandPeer, CandSource, CandMapped,
    CandComplement, CandResSize, CandResPtr, CandSourceChanged, CandUnknown
};

inline const char* cand_reason_name(uint8_t r) noexcept {
    switch (r) {
        case CandOk: return "ok";
        case CandMultiGpu: return "multi_gpu";
        case CandStages: return "stages";
        case CandXPeers: return "xpeers";
        case CandTp: return "tp";
        case CandPeer: return "peer";
        case CandSource: return "source";
        case CandMapped: return "unmapped";
        case CandComplement: return "ram_complement";
        case CandResSize: return "host_res_size";
        case CandResPtr: return "host_res_ptr";
        case CandSourceChanged: return "source_changed";
        default: return "unknown";
    }
}

enum InvalidReason : uint8_t {
    InvalidNone = 0, InvalidOverflowRoute, InvalidOverflowJob, InvalidOverflowHint, InvalidRouteIncomplete,
    InvalidRouteK, InvalidLayers, InvalidOutputOverflow
};

inline const char* invalid_reason_name(uint8_t r) noexcept {
    switch (r) {
        case InvalidNone: return "none";
        case InvalidOverflowRoute: return "overflow_route";
        case InvalidOverflowJob: return "overflow_job";
        case InvalidOverflowHint: return "overflow_hint";
        case InvalidRouteIncomplete: return "route_incomplete";
        case InvalidRouteK: return "route_k_mismatch";
        case InvalidLayers: return "layers";
        case InvalidOutputOverflow: return "output_overflow";
        default: return "unknown";
    }
}

enum JobOrigin : uint8_t { JobUnknown = 0, JobFile = 1, JobPinned = 2 };
inline const char* job_origin_name(uint8_t o) noexcept {
    return o == JobFile ? "file" : o == JobPinned ? "pinned" : "unknown";
}

// Observation scope for C_host (fixed single card, single slot, FileExpertSource, no RAM complement).
inline uint8_t candidate_scope_reason(bool multi_gpu, bool stages_empty, bool xpeers_empty, bool tp_active,
                                      bool peer_valid, bool src_is_file, bool src_mapped,
                                      bool complement_ready, bool res_size_ok, bool res_ptr_ok) noexcept {
    if (multi_gpu) return CandMultiGpu;
    if (!stages_empty) return CandStages;
    if (!xpeers_empty) return CandXPeers;
    if (tp_active) return CandTp;
    if (peer_valid) return CandPeer;
    if (!src_is_file) return CandSource;
    if (!src_mapped) return CandMapped;
    if (complement_ready) return CandComplement;
    if (!res_size_ok) return CandResSize;
    if (!res_ptr_ok) return CandResPtr;
    return CandOk;
}

// Build the legal non-GPU file bitmap: bit i = 1 iff host_res[i] < 0 and the initial source mask says the
// expert has a valid file extent.  Caller supplies the fixed FileExpertSource/no-complement scope; no model
// read or page probe is done here.
inline bool build_candidates(uint8_t* out, const int32_t* res, const uint8_t* source_mask, size_t n) noexcept {
    if (!out || !res || !source_mask || n != (size_t) kResBits) return false;
    std::memset(out, 0, kResBytes);
    for (int i = 0; i < kResBits; ++i)
        if (res[i] < 0 && ((source_mask[(size_t) i >> 3] >> ((size_t) i & 7u)) & 1u))
            out[(size_t) i >> 3] |= (uint8_t) (1u << ((size_t) i & 7u));
    return true;
}

inline uint64_t make_source_tag(const void* srcp, const void* res, size_t n, int64_t layers, int64_t experts) noexcept {
    uint64_t h = 1469598103934665603ull;
    auto mix = [&](uint64_t x) noexcept {
        for (int i = 0; i < 8; ++i) {
            h ^= (x >> (8 * i)) & 0xffu;
            h *= 1099511628211ull;
        }
    };
    mix((uint64_t) (uintptr_t) srcp);
    mix((uint64_t) (uintptr_t) res);
    mix((uint64_t) n);
    mix((uint64_t) layers);
    mix((uint64_t) experts);
    return h;
}

struct RequestState {
    uint64_t epoch = 0, begin_ns = 0;
    uint64_t total_solo = 0, single_token = 0, eligible = 0, admitted = 0, observed = 0;
    uint64_t verify_ok = 0, verify_failed = 0, invalid_windows = 0;
    uint64_t excluded[ExclCount] = {};
    bool source_seen = false, source_valid = false, source_mask_built = false;
    uint64_t source_tag = 0;
    uint8_t source_mask[kResBytes] = {};
    bool finished = false;
};

inline std::atomic<uint64_t> request_seq{0};
inline thread_local RequestState* active_request_state = nullptr;

inline uint64_t current_request_epoch() noexcept {
    return active_request_state ? active_request_state->epoch : 0;
}

inline const char* finish_name(int code) noexcept {
    switch (code) {
        case 1: return "length";
        case 2: return "stop";
        case 3: return "cancel";
        case 4: return "error";
        case 5: return "other";
        default: return "none";
    }
}

inline int finish_code(const char* f) noexcept {
    if (!f) return 0;
    if (!std::strcmp(f, "length")) return 1;
    if (!std::strcmp(f, "stop")) return 2;
    if (!std::strcmp(f, "cancel")) return 3;
    if (!std::strcmp(f, "error")) return 4;
    return 5;
}

struct RequestScope {
    RequestState st;
    RequestState* prev = nullptr;
    explicit RequestScope(bool on) noexcept {
        if (!on) return;
        st.epoch = request_seq.fetch_add(1, std::memory_order_relaxed) + 1;
        st.begin_ns = now();
        prev = active_request_state;
        active_request_state = &st;
        std::fprintf(stderr, "phase_shadow request_begin req=%llu ns=%llu\n",
                     (unsigned long long) st.epoch, (unsigned long long) st.begin_ns);
    }
    RequestScope(const RequestScope&) = delete;
    RequestScope& operator=(const RequestScope&) = delete;
    void finish(int flow, int cancelled, int ram_out, uint64_t windows, uint64_t produced,
                const char* finish) noexcept {
        if (!st.epoch || st.finished) return;
        st.finished = true;
        const int fc = finish_code(finish);
        // Flow::next (1) is the normal request-complete return from serve (proceed/quit/error are not success).
        const bool ok = flow == 1 && !cancelled && !ram_out && (fc == 1 || fc == 2);
        std::fprintf(stderr,
                     "phase_shadow request_end req=%llu ns=%llu ok=%d flow=%d cancelled=%d ram_out=%d finish=%s "
                     "windows=%llu produced=%llu total_solo=%llu single_token=%llu eligible=%llu admitted=%llu "
                     "observed=%llu verify_ok=%llu verify_failed=%llu invalid=%llu\n",
                     (unsigned long long) st.epoch, (unsigned long long) now(), int(ok), flow, cancelled, ram_out,
                     finish_name(fc), (unsigned long long) windows, (unsigned long long) produced,
                     (unsigned long long) st.total_solo, (unsigned long long) st.single_token,
                     (unsigned long long) st.eligible, (unsigned long long) st.admitted,
                     (unsigned long long) st.observed, (unsigned long long) st.verify_ok,
                     (unsigned long long) st.verify_failed, (unsigned long long) st.invalid_windows);
        for (uint8_t i = 1; i < (uint8_t) ExclCount; ++i)
            if (st.excluded[i])
                std::fprintf(stderr, "phase_shadow excluded req=%llu reason=%s n=%llu\n",
                             (unsigned long long) st.epoch, excl_reason_name(i),
                             (unsigned long long) st.excluded[i]);
    }
    ~RequestScope() {
        if (st.epoch && !st.finished) finish(-1, 0, 0, 0, 0, nullptr);
        if (active_request_state == &st) active_request_state = prev;
    }
};

struct WindowAttempt {
    bool on = false, pending = false;
    RequestState* req = nullptr;
    explicit WindowAttempt(bool enable, int n_tokens) noexcept : on(enable) {
        if (!on) return;
        req = active_request_state;
        if (req) {
            ++req->total_solo;
            if (n_tokens == 1) ++req->single_token;
        }
    }
    WindowAttempt(const WindowAttempt&) = delete;
    WindowAttempt& operator=(const WindowAttempt&) = delete;
    void eligibility(bool ok, uint8_t reason) noexcept {
        if (!on) return;
        if (ok) {
            pending = true;
            if (req) ++req->eligible;
        } else if (req) {
            ++req->excluded[reason < (uint8_t) ExclCount ? reason : (uint8_t) ExclEarlyReturn];
        }
    }
    void admitted() noexcept {
        if (!on || !pending) return;
        pending = false;
        if (req) ++req->admitted;
    }
    void excluded(uint8_t reason) noexcept {
        if (!on || !pending) return;
        pending = false;
        if (req) ++req->excluded[reason < (uint8_t) ExclCount ? reason : (uint8_t) ExclEarlyReturn];
    }
    ~WindowAttempt() {
        if (on && pending) excluded(ExclEarlyReturn);
    }
};

struct CandidateInput {
    const int32_t* res = nullptr;
    const uint8_t* source_mask = nullptr;
    size_t n = 0;
    uint64_t source_tag = 0;
    uint8_t reason = CandOk;
};

struct RouteRec { uint16_t layer; int16_t expert; int8_t kind; uint8_t pad; uint64_t route_ns; };
struct HintRec { uint16_t layer; uint16_t count; bool known; uint64_t hint_ns; uint8_t mask[kExperts / 8]; };
struct JobRec { uint16_t layer; int16_t expert; uint8_t origin; uint8_t pad; uint64_t bytes; uint64_t cpu_ns; };
struct FileJob { uint64_t cpu_job_ns; uint64_t bytes; int32_t expert; uint8_t origin; };

struct WindowRec {
    bool active = false, overflow = false, invalid = false, verifier_ok = false, cand_valid = false;
    uint8_t invalid_reason = InvalidNone, cand_reason = CandUnknown;
    const void* dispatch = nullptr;
    RequestState* req_state = nullptr;
    uint64_t req = 0, w = 0, begin_ns = 0, cand_available_ns = 0, end_ns = 0;
    int64_t pos = 0, ba_win = 0, layers = 0;
    int32_t route_k = 0;
    uint32_t route_n = 0, hint_n = 0, job_n = 0;
    uint32_t dropped_routes = 0, dropped_jobs = 0, dropped_hints = 0;
    uint8_t cand[kResBytes] = {};
    RouteRec routes[kMaxRoutes];
    HintRec hints[kMaxHints];
    JobRec jobs[kMaxJobs];
};

// The verifier invokes its pool inline on the owning host thread. Foreign callbacks are not evidence.
inline thread_local WindowRec window_rec;
inline std::atomic<const void*> owner{nullptr};
inline std::atomic<uint64_t> window_seq{0}, active_window{0};

inline uint64_t current(const void* d) noexcept {
    return d && window_rec.active && window_rec.dispatch == d && owner.load(std::memory_order_acquire) == d ? window_rec.w : 0;
}

inline WindowRec* win_for(uint64_t w) noexcept {
    if (!w || !window_rec.active || window_rec.w != w) return nullptr;
    if (owner.load(std::memory_order_acquire) != window_rec.dispatch) return nullptr;
    return &window_rec;
}

inline void mark_invalid(WindowRec& win, uint8_t reason) noexcept {
    win.invalid = true;
    if (!win.invalid_reason) win.invalid_reason = reason;
}

inline void snapshot_candidates(WindowRec& win, const CandidateInput& ci, RequestState* rq) noexcept {
    win.cand_valid = false;
    win.cand_reason = CandUnknown;
    if (ci.reason != CandOk) {
        win.cand_reason = ci.reason ? ci.reason : (uint8_t) CandUnknown;
        if (rq) {
            if (!rq->source_seen) {
                rq->source_seen = true;
                rq->source_tag = ci.source_tag;
            }
            rq->source_valid = false;
        }
        return;
    }
    if (rq) {
        if (!rq->source_seen) {
            rq->source_seen = true;
            rq->source_valid = true;
            rq->source_tag = ci.source_tag;
        } else if (!rq->source_valid || rq->source_tag != ci.source_tag) {
            win.cand_reason = CandSourceChanged;
            return;
        }
    }
    if (!ci.source_mask || !ci.res || ci.n != (size_t) kResBits) {
        win.cand_reason = ci.n != (size_t) kResBits ? CandResSize : !ci.source_mask ? CandSource : CandResPtr;
        return;
    }
    if (!build_candidates(win.cand, ci.res, ci.source_mask, ci.n)) {
        win.cand_reason = CandResPtr;
        return;
    }
    win.cand_valid = true;
    win.cand_reason = CandOk;
}

struct Scope {
    const void* d = nullptr;
    uint64_t id = 0;
    WindowAttempt* attempt = nullptr;

    explicit Scope(bool on, const void* dispatch, int64_t pos, int64_t ba_win, WindowAttempt* att,
                   const CandidateInput& ci) noexcept {
        if (!on || !dispatch) return;
        const void* expected = nullptr;
        if (!owner.compare_exchange_strong(expected, this, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            if (att) att->excluded(ExclOverlap);
            return;
        }
        id = window_seq.fetch_add(1, std::memory_order_relaxed) + 1;
        active_window.store(id, std::memory_order_relaxed);
        d = dispatch;
        attempt = att;
        window_rec = WindowRec{};
        window_rec.active = true;
        window_rec.dispatch = dispatch;
        window_rec.req_state = active_request_state;
        window_rec.req = current_request_epoch();
        window_rec.w = id;
        window_rec.pos = pos;
        window_rec.ba_win = ba_win;
        window_rec.begin_ns = now();
        snapshot_candidates(window_rec, ci, active_request_state);
        if (window_rec.cand_valid) window_rec.cand_available_ns = now();
        if (attempt) attempt->admitted();
        owner.store(dispatch, std::memory_order_release);
        std::fprintf(stderr, "phase_shadow window_begin req=%llu w=%llu pos=%lld ba_win=%lld ns=%llu\n",
                     (unsigned long long) window_rec.req, (unsigned long long) id, (long long) pos,
                     (long long) ba_win, (unsigned long long) window_rec.begin_ns);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

    struct OutBuf {
        char* data;
        size_t cap, len = 0;
        bool over = false;
        bool add(const char* fmt, ...) noexcept {
            if (over) return false;
            va_list ap;
            va_start(ap, fmt);
            const int n = std::vsnprintf(data + len, cap - len, fmt, ap);
            va_end(ap);
            if (n < 0 || (size_t) n >= cap - len) {
                over = true;
                return false;
            }
            len += (size_t) n;
            return true;
        }
    };

    void finish(bool ok, int64_t layers) noexcept {
        if (!id) return;
        const void* expected = d;
        // Unpublish the dispatcher but hold exclusive ownership until output and accounting finish.
        if (!owner.compare_exchange_strong(expected, this, std::memory_order_acq_rel, std::memory_order_relaxed)) {
            window_rec.active = false;
            if (window_rec.req_state) ++window_rec.req_state->invalid_windows;
            id = 0;
            return;
        }
        window_rec.active = false;
        window_rec.end_ns = now();
        window_rec.layers = layers;
        window_rec.verifier_ok = ok;
        if (ok && layers != (int64_t) kLayers) mark_invalid(window_rec, InvalidLayers);
        if (ok && (window_rec.route_k != 8 ||
                   window_rec.route_n != (uint32_t) (layers * (int64_t) window_rec.route_k)))
            mark_invalid(window_rec, InvalidRouteIncomplete);
        const bool complete = ok && !window_rec.invalid && !window_rec.overflow;

        if (!window_rec.overflow) {
            static char out_data[kOutBytes];
            OutBuf ob{out_data, sizeof out_data};
            if (window_rec.cand_valid) {
                static char hex[kResBytes * 2 + 1];
                static const char* digits = "0123456789abcdef";
                for (size_t i = 0; i < kResBytes; ++i) {
                    hex[2 * i] = digits[window_rec.cand[i] >> 4];
                    hex[2 * i + 1] = digits[window_rec.cand[i] & 15u];
                }
                hex[kResBytes * 2] = 0;
                ob.add("phase_shadow candidates req=%llu w=%llu valid=1 bits=%d available_ns=%llu hex=%s\n",
                       (unsigned long long) window_rec.req, (unsigned long long) window_rec.w, kResBits,
                       (unsigned long long) window_rec.cand_available_ns, hex);
            } else {
                ob.add("phase_shadow candidates req=%llu w=%llu valid=0 reason=%s\n",
                       (unsigned long long) window_rec.req, (unsigned long long) window_rec.w,
                       cand_reason_name(window_rec.cand_reason));
            }
            for (uint32_t i = 0; i < window_rec.hint_n && !ob.over; ++i) {
                const HintRec& h = window_rec.hints[i];
                char mask[kExperts / 4 + 1];
                static const char* digits = "0123456789abcdef";
                for (size_t j = 0; j < sizeof(h.mask); ++j) {
                    mask[2*j] = digits[h.mask[j] >> 4]; mask[2*j+1] = digits[h.mask[j] & 15u];
                }
                mask[sizeof(h.mask)*2] = 0;
                ob.add("phase_shadow hint req=%llu w=%llu layer=%u n=%u ns=%llu known=%d mask=%s\n",
                       (unsigned long long) window_rec.req, (unsigned long long) window_rec.w,
                       (unsigned) h.layer, (unsigned) h.count, (unsigned long long) h.hint_ns,
                       int(h.known), mask);
            }
            for (uint32_t i = 0; i < window_rec.route_n && !ob.over; ++i) {
                const RouteRec& r = window_rec.routes[i];
                ob.add("phase_shadow route req=%llu w=%llu layer=%u e=%d kind=%d route_ns=%llu\n",
                       (unsigned long long) window_rec.req, (unsigned long long) window_rec.w,
                       (unsigned) r.layer, (int) r.expert, (int) r.kind, (unsigned long long) r.route_ns);
            }
            for (uint32_t i = 0; i < window_rec.job_n && !ob.over; ++i) {
                const JobRec& j = window_rec.jobs[i];
                ob.add("phase_shadow job req=%llu w=%llu layer=%u e=%d origin=%s bytes=%llu cpu_ns=%llu\n",
                       (unsigned long long) window_rec.req, (unsigned long long) window_rec.w,
                       (unsigned) j.layer, (int) j.expert, job_origin_name(j.origin),
                       (unsigned long long) j.bytes, (unsigned long long) j.cpu_ns);
            }
            const char* reason = window_rec.overflow ? "overflow" :
                                 window_rec.invalid ? invalid_reason_name(window_rec.invalid_reason) :
                                 !ok ? "verify_failed" : "ok";
            ob.add("phase_shadow window_end req=%llu w=%llu pos=%lld ba_win=%lld begin_ns=%llu end_ns=%llu "
                   "layers=%lld verify_ok=%d complete=%d invalid=%d reason=%s routes=%u hints=%u jobs=%u "
                   "route_k=%d cand_valid=%d dropped_routes=%u dropped_jobs=%u dropped_hints=%u\n",
                   (unsigned long long) window_rec.req, (unsigned long long) window_rec.w, (long long) window_rec.pos,
                   (long long) window_rec.ba_win, (unsigned long long) window_rec.begin_ns,
                   (unsigned long long) window_rec.end_ns, (long long) window_rec.layers, int(ok), int(complete),
                   int(window_rec.invalid || window_rec.overflow), reason, window_rec.route_n, window_rec.hint_n,
                   window_rec.job_n, window_rec.route_k, int(window_rec.cand_valid), window_rec.dropped_routes,
                   window_rec.dropped_jobs, window_rec.dropped_hints);
            if (!ob.over) {
                std::fwrite(out_data, 1, ob.len, stderr);
            } else {
                mark_invalid(window_rec, InvalidOutputOverflow);
                std::fprintf(stderr, "phase_shadow window_end req=%llu w=%llu pos=%lld ba_win=%lld begin_ns=%llu "
                             "end_ns=%llu layers=%lld verify_ok=%d complete=0 invalid=1 reason=output_overflow "
                             "routes=%u hints=%u jobs=%u route_k=%d cand_valid=%d\n",
                             (unsigned long long) window_rec.req, (unsigned long long) window_rec.w,
                             (long long) window_rec.pos, (long long) window_rec.ba_win,
                             (unsigned long long) window_rec.begin_ns, (unsigned long long) window_rec.end_ns,
                             (long long) window_rec.layers, int(ok), window_rec.route_n, window_rec.hint_n,
                             window_rec.job_n, window_rec.route_k, int(window_rec.cand_valid));
            }
        } else {
            std::fprintf(stderr, "phase_shadow window_end req=%llu w=%llu pos=%lld ba_win=%lld begin_ns=%llu "
                         "end_ns=%llu layers=%lld verify_ok=%d complete=0 invalid=1 reason=%s routes=%u hints=%u "
                         "jobs=%u route_k=%d cand_valid=%d dropped_routes=%u dropped_jobs=%u dropped_hints=%u\n",
                         (unsigned long long) window_rec.req, (unsigned long long) window_rec.w,
                         (long long) window_rec.pos, (long long) window_rec.ba_win,
                         (unsigned long long) window_rec.begin_ns, (unsigned long long) window_rec.end_ns,
                         (long long) window_rec.layers, int(ok), invalid_reason_name(window_rec.invalid_reason),
                         window_rec.route_n, window_rec.hint_n, window_rec.job_n, window_rec.route_k,
                         int(window_rec.cand_valid), window_rec.dropped_routes, window_rec.dropped_jobs,
                         window_rec.dropped_hints);
        }
        if (window_rec.req_state) {
            RequestState& rq = *window_rec.req_state;
            ++rq.observed;
            if (ok) ++rq.verify_ok; else ++rq.verify_failed;
            if (window_rec.invalid || window_rec.overflow) ++rq.invalid_windows;
        }
        id = 0;
        owner.store(nullptr, std::memory_order_release);
    }
    ~Scope() { if (id) finish(false, -1); }
};

inline void mark_overflow(uint64_t w, uint8_t reason) noexcept {
    if (WindowRec* win = win_for(w)) {
        win->overflow = true;
        mark_invalid(*win, reason);
    }
}

inline void note_hint(uint64_t w, int64_t layer, int64_t n, const int32_t* ids = nullptr) noexcept {
    WindowRec* win = win_for(w);
    if (!win) return;
    if (win->hint_n >= kMaxHints) {
        ++win->dropped_hints;
        mark_overflow(w, InvalidOverflowHint);
        return;
    }
    HintRec h{}; h.layer = (uint16_t) layer; h.count = (uint16_t) (n < 0 ? 0 : n);
    h.known = ids && n > 0 && n <= kExperts && layer >= 0 && layer < kLayers;
    if (h.known) for (int64_t j = 0; j < n; ++j) {
        const int32_t e = ids[j];
        if (e < 0 || e >= kExperts || (h.mask[(size_t)e >> 3] & (1u << (e & 7)))) { h.known = false; break; }
        h.mask[(size_t)e >> 3] |= (uint8_t)(1u << (e & 7));
    }
    if (!h.known) std::memset(h.mask, 0, sizeof h.mask);
    h.hint_ns = now(); win->hints[win->hint_n++] = h;
}

inline void note_routes(uint64_t w, int64_t layer, const int32_t* ids, const int32_t* kind, int64_t n,
                        uint64_t route_ns) noexcept {
    WindowRec* win = win_for(w);
    if (!win || n <= 0) return;
    if (win->route_k == 0) win->route_k = (int32_t) n;
    else if (win->route_k != (int32_t) n) mark_invalid(*win, InvalidRouteK);
    if ((size_t) win->route_n + (size_t) n > kMaxRoutes) {
        win->dropped_routes += (uint32_t) n;
        mark_overflow(w, InvalidOverflowRoute);
        return;
    }
    if (n != 8 || layer < 0 || layer >= kLayers || win->route_n != (uint32_t) (layer * 8))
        mark_invalid(*win, InvalidRouteIncomplete);
    for (int64_t i = 0; i < n; ++i) {
        const int32_t e = ids ? ids[i] : -1;
        const int32_t kd = kind ? kind[i] : -1;
        if (!ids || !kind || e < 0 || e >= kExperts || kd < -1 || kd > 2)
            mark_invalid(*win, InvalidRouteIncomplete);
        win->routes[win->route_n++] = {(uint16_t) layer, (int16_t) e, (int8_t) kd, 0, route_ns};
    }
}

inline void note_jobs(uint64_t w, int64_t layer, const FileJob* jobs, size_t n) noexcept {
    WindowRec* win = win_for(w);
    if (!win || !jobs) return;
    for (size_t i = 0; i < n; ++i) {
        const FileJob& j = jobs[i];
        if (j.expert < 0) continue;
        if (win->job_n >= kMaxJobs) {
            ++win->dropped_jobs;
            mark_overflow(w, InvalidOverflowJob);
            continue;
        }
        win->jobs[win->job_n++] = {(uint16_t) layer, (int16_t) j.expert, j.origin, 0, j.bytes, j.cpu_job_ns};
    }
}

// ---- Native xq rank / plan / stage / publish observation (thread-local; host-owned between windows). ----
struct PlanItem { int32_t layer, in, out, lout, slot; uint8_t xchg, promo, p2p; };
struct PlanState {
    const void* engine = nullptr;
    uint64_t id = 0, req = 0, rid = 0, begin_ns = 0;
    int64_t ba_win = 0;
    uint32_t n = 0;
    int64_t ranked = 0, noplace = 0, novictim = 0, nomargin = 0;
    bool overflow = false, open = false;
    PlanItem items[kMaxPlanItems];
};
inline thread_local PlanState plan;
inline std::atomic<uint64_t> plan_seq{0}, decision_seq{0};
struct AheadReceipt {
    const void* engine = nullptr;
    uint64_t req = 0, id = 0, decision_ns = 0;
    int64_t for_ba_win = -1;
    bool valid_for(const void* e, uint64_t r, int64_t w) const noexcept {
        return e && engine == e && r && req == r && id && decision_ns && for_ba_win == w;
    }
};
inline thread_local AheadReceipt ahead_receipt;

inline uint64_t next_decision_id() noexcept { return decision_seq.fetch_add(1, std::memory_order_relaxed) + 1; }

inline void emit_rank_begin(uint64_t rid, const char* phase, int64_t ba_win, int64_t for_ba_win,
                            uint64_t decision_ns) noexcept {
    std::fprintf(stderr, "phase_shadow rank_begin req=%llu rid=%llu phase=%s ba_win=%lld for_ba_win=%lld ns=%llu\n",
                 (unsigned long long) current_request_epoch(), (unsigned long long) rid, phase, (long long) ba_win,
                 (long long) for_ba_win, (unsigned long long) decision_ns);
}

inline void emit_rank_done(uint64_t rid, const char* phase, int64_t ba_win, int64_t for_ba_win, bool ok,
                           size_t count, bool sat, size_t base, size_t cap, uint64_t ns) noexcept {
    std::fprintf(stderr,
                 "phase_shadow rank_done req=%llu rid=%llu phase=%s ba_win=%lld for_ba_win=%lld ok=%d count=%zu "
                 "sat=%d base=%zu cap=%zu ns=%llu\n",
                 (unsigned long long) current_request_epoch(), (unsigned long long) rid, phase, (long long) ba_win,
                 (long long) for_ba_win, int(ok), count, int(sat), base, cap, (unsigned long long) ns);
}

inline void emit_rank_reuse(uint64_t rid, int64_t ba_win, uint64_t decision_ns, uint64_t ns, size_t count) noexcept {
    std::fprintf(stderr,
                 "phase_shadow rank_reuse req=%llu rid=%llu phase=round ba_win=%lld for_ba_win=%lld decision_ns=%llu "
                 "count=%zu ns=%llu\n",
                 (unsigned long long) current_request_epoch(), (unsigned long long) rid, (long long) ba_win,
                 (long long) ba_win, (unsigned long long) decision_ns, count, (unsigned long long) ns);
}

inline void emit_rank_item(uint64_t rid, size_t idx, int32_t layer, int32_t in, int32_t out, int32_t lout,
                           double gain) noexcept {
    std::fprintf(stderr,
                 "phase_shadow rank_item req=%llu rid=%llu idx=%zu layer=%d in=%d out=%d lout=%d gain=%.9g\n",
                 (unsigned long long) current_request_epoch(), (unsigned long long) rid, idx, layer, in, out, lout,
                 gain);
}

inline void plan_fail(const void* engine, const char* reason, uint32_t unknown) noexcept {
    if (!plan.open || plan.engine != engine) return;
    std::fprintf(stderr,
                 "phase_shadow plan_end req=%llu p=%llu rid=%llu ba_win=%lld complete=0 ok=0 fail=0 unknown=%u "
                 "all_ok=0 planned=%u ranked=%lld noplace=%lld novictim=%lld nomargin=%lld reason=%s ns=%llu\n",
                 (unsigned long long) plan.req, (unsigned long long) plan.id, (unsigned long long) plan.rid,
                 (long long) plan.ba_win, unknown, plan.n, (long long) plan.ranked, (long long) plan.noplace,
                 (long long) plan.novictim, (long long) plan.nomargin, reason, (unsigned long long) now());
    plan.open = false;
    plan.engine = nullptr;
}

inline void plan_begin(const void* engine, int64_t ba_win, uint64_t rid) noexcept {
    if (plan.open && plan.engine == engine) plan_fail(engine, "superseded", plan.n);
    plan = PlanState{};
    plan.engine = engine;
    plan.id = plan_seq.fetch_add(1, std::memory_order_relaxed) + 1;
    plan.req = current_request_epoch();
    plan.rid = rid;
    plan.ba_win = ba_win;
    plan.begin_ns = now();
    plan.open = true;
    std::fprintf(stderr, "phase_shadow plan_begin req=%llu p=%llu rid=%llu ba_win=%lld w=%llu ns=%llu\n",
                 (unsigned long long) plan.req, (unsigned long long) plan.id, (unsigned long long) plan.rid,
                 (long long) plan.ba_win, (unsigned long long) window_seq.load(std::memory_order_relaxed),
                 (unsigned long long) plan.begin_ns);
}

inline void plan_add(const void* engine, int32_t layer, int32_t in, int32_t out, int32_t lout, int32_t slot,
                     bool xchg, bool promo, bool p2p) noexcept {
    if (!plan.open || plan.engine != engine) return;
    if (plan.n >= kMaxPlanItems) {
        plan.overflow = true;
        return;
    }
    const uint32_t idx = plan.n;
    plan.items[idx] = {layer, in, out, lout, slot, (uint8_t) xchg, (uint8_t) promo, (uint8_t) p2p};
    ++plan.n;
    std::fprintf(stderr,
                 "phase_shadow plan_item p=%llu req=%llu i=%u layer=%d in=%d out=%d lout=%d slot=%d xchg=%d "
                 "promo=%d p2p=%d\n",
                 (unsigned long long) plan.id, (unsigned long long) plan.req, idx, layer, in, out, lout, slot,
                 int(xchg), int(promo), int(p2p));
}

inline void emit_usage_rank(uint64_t p, uint32_t rank, int32_t layer, int32_t expert, uint64_t bytes,
                            double score) noexcept {
    std::fprintf(stderr,
                 "phase_shadow usage_rank p=%llu req=%llu rank=%u layer=%d e=%d bytes=%llu score=%.9g ns=%llu\n",
                 (unsigned long long) p, (unsigned long long) current_request_epoch(), rank, layer, expert,
                 (unsigned long long) bytes, score, (unsigned long long) now());
}

inline void plan_end_empty(const void* engine) noexcept {
    if (!plan.open || plan.engine != engine) return;
    const int complete = plan.overflow ? 0 : 1;
    std::fprintf(stderr,
                 "phase_shadow plan_end req=%llu p=%llu rid=%llu ba_win=%lld complete=%d ok=0 fail=0 unknown=0 "
                 "all_ok=%d count=0 planned=0 ranked=%lld noplace=%lld novictim=%lld nomargin=%lld reason=%s "
                 "ns=%llu\n",
                 (unsigned long long) plan.req, (unsigned long long) plan.id, (unsigned long long) plan.rid,
                 (long long) plan.ba_win, complete, complete, (long long) plan.ranked, (long long) plan.noplace,
                 (long long) plan.novictim, (long long) plan.nomargin,
                 plan.overflow ? "overflow_plan" : "empty", (unsigned long long) now());
    plan.open = false;
    plan.engine = nullptr;
}

inline void plan_stage(const void* engine, const char* what, int from, int to, bool deferred, bool p2p,
                       uint64_t ns) noexcept {
    if (!plan.open || plan.engine != engine) return;
    std::fprintf(stderr,
                 "phase_shadow stage req=%llu p=%llu rid=%llu ba_win=%lld what=%s from=%d to=%d deferred=%d p2p=%d "
                 "count=%u ns=%llu\n",
                 (unsigned long long) plan.req, (unsigned long long) plan.id, (unsigned long long) plan.rid,
                 (long long) plan.ba_win, what, from, to, int(deferred), int(p2p), plan.n,
                 (unsigned long long) ns);
}

struct PublishCounts {
    bool complete = false, all_ok = false;
    uint32_t ok = 0, fail = 0, unknown = 0;
};

// Pure classify for publish outcomes.  A failed/unknown copy is never called successful; nowait (landed words)
// and a missing copy status vector are unconfirmed rather than settled.
inline PublishCounts classify_publish(bool nowait, bool word_failed, size_t copy_n, const uint8_t* copy_ok,
                                      size_t n) noexcept {
    PublishCounts c;
    if (nowait || word_failed || copy_n != n || (n != 0 && copy_ok == nullptr)) {
        c.unknown = (uint32_t) n;
        return c;
    }
    c.complete = true;
    for (size_t i = 0; i < n; ++i)
        if (copy_ok[i] != 0) ++c.ok;
        else ++c.fail;
    c.all_ok = (c.fail == 0);
    return c;
}

inline void plan_publish_end(const void* engine, const PublishCounts& pc, const uint8_t* copy_ok, size_t copy_n,
                             uint32_t count, uint64_t ns) noexcept {
    if (!plan.open || plan.engine != engine) return;
    const bool complete = pc.complete && !plan.overflow && count == plan.n;
    const uint32_t ok = complete ? pc.ok : 0;
    const uint32_t fail = complete ? pc.fail : 0;
    const uint32_t unknown = complete ? pc.unknown : (count > 0 ? count : plan.n);
    const bool all_ok = complete && pc.all_ok;
    const uint32_t emitted = count < kMaxPlanItems ? count : (uint32_t) kMaxPlanItems;
    for (uint32_t i = 0; i < emitted; ++i) {
        const char* st = !complete ? "unknown" :
                         (i < copy_n && copy_ok && copy_ok[i] != 0) ? "ok" : "fail";
        const int32_t layer = i < plan.n ? plan.items[i].layer : -1;
        const int32_t e = i < plan.n ? plan.items[i].in : -1;
        const int32_t out = i < plan.n ? plan.items[i].out : -1;
        std::fprintf(stderr,
                     "phase_shadow landed p=%llu req=%llu i=%u layer=%d e=%d out=%d status=%s ns=%llu\n",
                     (unsigned long long) plan.id, (unsigned long long) plan.req, i, layer, e, out, st,
                     (unsigned long long) ns);
    }
    const char* reason = complete ? (all_ok ? "ok" : "copy_failed") :
                         plan.overflow ? "overflow_plan" : count != plan.n ? "count_mismatch" : "unconfirmed";
    std::fprintf(stderr,
                 "phase_shadow plan_end req=%llu p=%llu rid=%llu ba_win=%lld complete=%d ok=%u fail=%u unknown=%u "
                 "all_ok=%d count=%u planned=%u ranked=%lld noplace=%lld novictim=%lld nomargin=%lld reason=%s "
                 "ns=%llu landed_emitted=%u landed_truncated=%u\n",
                 (unsigned long long) plan.req, (unsigned long long) plan.id, (unsigned long long) plan.rid,
                 (long long) plan.ba_win, int(complete), ok, fail, unknown, int(all_ok), count, plan.n,
                 (long long) plan.ranked, (long long) plan.noplace, (long long) plan.novictim,
                 (long long) plan.nomargin, reason, (unsigned long long) ns, emitted, count - emitted);
    plan.open = false;
    plan.engine = nullptr;
}

inline void plan_drain_event(const void* engine, int stage, uint64_t ns) noexcept {
    if (!plan.open || plan.engine != engine) return;
    std::fprintf(stderr, "phase_shadow drain req=%llu p=%llu ba_win=%lld stage=%d ns=%llu\n",
                 (unsigned long long) plan.req, (unsigned long long) plan.id, (long long) plan.ba_win, stage,
                 (unsigned long long) ns);
}

inline void emit_batch_round(uint64_t req, int64_t ba_win, int stage_before, const char* action, int stage_after,
                             bool ok, size_t xq, uint64_t plan_id) noexcept {
    std::fprintf(stderr,
                 "phase_shadow batch_round req=%llu ba_win=%lld stage_before=%d action=%s stage_after=%d ok=%d "
                 "xq=%zu p=%llu ns=%llu\n",
                 (unsigned long long) req, (long long) ba_win, stage_before, action, stage_after, int(ok), xq,
                 (unsigned long long) plan_id, (unsigned long long) now());
}

}  // namespace basalt::core::phase_shadow
