// Optional host-side dispatch totals for a solo decode request, not an extra timer.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>

namespace basalt::models::qwen4exp::serve {

struct SoloDispatchProfile {
    struct Snapshot {
        std::array<double, 5> ms{}; // plan, activation, jobs, run, complete callback
        int64_t calls = 0;
    };
    Snapshot sum{};
    int64_t windows = 0, invalid = 0;
    bool enabled = false;

    void add(const Snapshot& before, const Snapshot& after) {
        Snapshot delta;
        if (before.calls < 0 || after.calls < before.calls) { ++invalid; return; }
        delta.calls = after.calls - before.calls;
        for (size_t i = 0; i < delta.ms.size(); ++i) {
            delta.ms[i] = after.ms[i] - before.ms[i];
            if (!std::isfinite(delta.ms[i]) || delta.ms[i] < 0) { ++invalid; return; }
        }
        for (size_t i = 0; i < delta.ms.size(); ++i) sum.ms[i] += delta.ms[i];
        sum.calls += delta.calls;
        ++windows;
    }

    void clear() { sum = {}; windows = invalid = 0; }
};

}  // namespace basalt::models::qwen4exp::serve
