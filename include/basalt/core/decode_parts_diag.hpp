#pragma once

// B30 per-request decode window parts, accumulated from the existing WindowParts difference and
// WindowRecord fields only.  No timers, GPU events, syncing, I/O or model state are added here.
// Values are parallel component sums, not a wall-clock decomposition; do not add them together
// as elapsed time.  Base times (window/kv/emit) include finite missing-part windows; gpu/offload/
// host/launch sums cover valid-part windows only.  Missing/invalid are counted separately.

#include "basalt/core/window_parts.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

namespace basalt::core {

struct DecodePartsDiag {
    struct Bucket {
        uint64_t windows = 0, valid = 0, missing = 0, invalid = 0;
        double gpu_wait_ms = 0, cpu_offload_ms = 0, host_ms = 0, launch_ms = 0;
        double window_ms = 0, kv_ms = 0, emit_ms = 0;
    };

    Bucket hot{}, first{}, cold{};

    static bool good(double x) noexcept { return std::isfinite(x) && x >= 0.0; }
    static bool add_ok(double sum, double x) noexcept {
        if (!good(sum) || !good(x)) return false;
        return x <= std::numeric_limits<double>::max() - sum && std::isfinite(sum + x);
    }
    static uint64_t total_windows(const Bucket& b) noexcept { return b.windows; }

    void reset() noexcept { hot = first = cold = Bucket{}; }

    // first_win wins over cold_win so a first window that is also cold is counted once (first).
    void record(bool first_win, bool cold_win, bool have_parts, double window_ms, double kv_ms, double emit_ms,
                const WindowParts& p) noexcept {
        Bucket& b = first_win ? first : (cold_win ? cold : hot);
        ++b.windows;
        if (!good(window_ms) || !good(kv_ms) || !good(emit_ms)) {
            ++b.invalid;
            return;
        }
        if (!have_parts) {
            // window/kv/emit are known without WindowParts; parts fields are not.  Keep the base
            // times finite and mark the window missing (never invent the parts fields).
            if (!add_ok(b.window_ms, window_ms) || !add_ok(b.kv_ms, kv_ms) || !add_ok(b.emit_ms, emit_ms)) {
                ++b.invalid;
                return;
            }
            ++b.missing;
            b.window_ms += window_ms;
            b.kv_ms += kv_ms;
            b.emit_ms += emit_ms;
            return;
        }
        if (!good(p.gpu_wait_ms) || !good(p.cpu_offload_ms) || !good(p.host_ms) || !good(p.launch_ms)) {
            ++b.invalid;
            return;
        }
        // Validate every running sum before changing any field: an overflow makes this window
        // invalid rather than poisoning one of the totals with inf.
        if (!add_ok(b.gpu_wait_ms, p.gpu_wait_ms) || !add_ok(b.cpu_offload_ms, p.cpu_offload_ms) ||
            !add_ok(b.host_ms, p.host_ms) || !add_ok(b.launch_ms, p.launch_ms) ||
            !add_ok(b.window_ms, window_ms) || !add_ok(b.kv_ms, kv_ms) || !add_ok(b.emit_ms, emit_ms)) {
            ++b.invalid;
            return;
        }
        ++b.valid;
        b.gpu_wait_ms += p.gpu_wait_ms;
        b.cpu_offload_ms += p.cpu_offload_ms;
        b.host_ms += p.host_ms;
        b.launch_ms += p.launch_ms;
        b.window_ms += window_ms;
        b.kv_ms += kv_ms;
        b.emit_ms += emit_ms;
    }

    static bool fmt_bucket(char* dst, size_t cap, const char* name, const Bucket& b) {
        const int n = std::snprintf(dst, cap,
                      "%s: n=%llu v=%llu m=%llu i=%llu gpu_wait_ms=%.3f cpu_offload_ms=%.3f host_ms=%.3f "
                      "launch_ms=%.3f window_ms=%.3f kv_ms=%.3f emit_ms=%.3f",
                      name, (unsigned long long) b.windows, (unsigned long long) b.valid,
                      (unsigned long long) b.missing, (unsigned long long) b.invalid,
                      b.gpu_wait_ms, b.cpu_offload_ms, b.host_ms, b.launch_ms,
                      b.window_ms, b.kv_ms, b.emit_ms);
        return n >= 0 && (size_t) n < cap;
    }

    // One line per request; request_windows is the existing Request::windows count.  A request
    // that continued into batch/continuous windows passes batch_unknown=true and can never report
    // complete=1 from this solo accumulator.  Missing/unrecorded windows also prevent complete=1.
    std::string format(long long request_windows, bool batch_unknown, bool request_cancelled = false) const {
        if (request_windows <= 0) return {};
        const uint64_t recorded = total_windows(hot) + total_windows(first) + total_windows(cold);
        const uint64_t valid = hot.valid + first.valid + cold.valid;
        const uint64_t missing = hot.missing + first.missing + cold.missing;
        const uint64_t invalid = hot.invalid + first.invalid + cold.invalid;
        const uint64_t unknown = (uint64_t) request_windows > recorded ? (uint64_t) request_windows - recorded : 0;
        const bool complete = !batch_unknown && !request_cancelled && unknown == 0 &&
                              recorded == (uint64_t) request_windows && missing == 0 && invalid == 0 &&
                              valid == (uint64_t) request_windows;
        const char* scope = batch_unknown
            ? (request_cancelled ? "solo+batch_unknown+cancelled" : "solo+batch_unknown")
            : (request_cancelled ? "solo+cancelled" : "solo");
        char hot_s[3072], first_s[3072], cold_s[3072], buf[10000];
        if (!fmt_bucket(hot_s, sizeof hot_s, "hot", hot) ||
            !fmt_bucket(first_s, sizeof first_s, "first", first) ||
            !fmt_bucket(cold_s, sizeof cold_s, "cold", cold))
            return "decode_parts: complete=0 invalid_format=1";
        const int n = std::snprintf(buf, sizeof buf,
                      "decode_parts: windows=%lld recorded=%llu unknown=%llu valid=%llu missing=%llu invalid=%llu "
                      "complete=%d scope=%s; %s; %s; %s",
                      request_windows, (unsigned long long) recorded, (unsigned long long) unknown,
                      (unsigned long long) valid, (unsigned long long) missing, (unsigned long long) invalid,
                      complete ? 1 : 0, scope, hot_s, first_s, cold_s);
        if (n < 0 || (size_t) n >= sizeof buf) return "decode_parts: complete=0 invalid_format=1";
        return buf;
    }
};

}  // namespace basalt::core
