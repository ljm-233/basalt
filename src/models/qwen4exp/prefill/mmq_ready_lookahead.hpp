#pragma once
#include "stager_ready_wait.hpp"
#include <cstddef>

namespace basalt::prefill {
// The existing issuer advances a continuous prefix. Only defer readiness beyond the current group.
inline constexpr bool mmq_ahead_future(size_t current, size_t staged, size_t group) noexcept {
    return staged / group > current / group;
}
inline constexpr bool mmq_ahead_ready(int state) noexcept {
    return state == kStagerReadyReady;
}
}
