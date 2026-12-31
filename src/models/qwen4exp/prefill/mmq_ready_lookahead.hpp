#pragma once
#include "stager_ready_wait.hpp"
#include <cstddef>
#include <cstdint>

namespace basalt::prefill {
// The existing issuer advances a continuous prefix. Only defer readiness beyond the current group.
inline constexpr bool mmq_ahead_future(size_t current, size_t staged, size_t group) noexcept {
    return staged / group > current / group;
}
// Reserved ahead capacity is harmless; an actual selected earlier-copy slot must retain the original walk.
inline constexpr bool mmq_ahead_mapping_clear(bool current_layer, const int32_t* slots, size_t size, size_t expert) noexcept {
    return !current_layer || (slots && expert < size && slots[expert] < 0);
}
inline constexpr bool mmq_ahead_ready(int state) noexcept {
    return state == kStagerReadyReady;
}
// Priority mode defers any future-group transfer until the current group has submitted.
inline constexpr bool mmq_ahead_admit_future(bool required_first, int state) noexcept {
    return !required_first && mmq_ahead_ready(state);
}
}
