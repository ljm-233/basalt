#pragma once
#include <cstdint>
namespace basalt::models::qwen4exp::serve {
// Only trim speculative headroom for a substantial prompt grow; leave ordinary decode growth alone.
// `fits` is monotone, on the actual fresh-device-byte accounting of this session.
template<class Fits> int64_t prefill_headroom_target(int64_t had, int64_t minimum, int64_t target, Fits fits) {
    if (minimum <= had || minimum - had < 4096 || minimum >= target || fits(target)) return target;
    // Mandatory growth already needs eviction; keep the normal amortized target.
    if (!fits(minimum)) return target;
    int64_t best = minimum;
    for (int64_t lo = minimum / 256 + 1, hi = (target - 1) / 256; lo <= hi;) {
        const int64_t mid = lo + (hi - lo) / 2;
        if (fits(mid * 256)) { best = mid * 256; lo = mid + 1; }
        else hi = mid - 1;
    }
    return best;
}
}
