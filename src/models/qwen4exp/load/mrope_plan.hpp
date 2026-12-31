// Size the image position table shared by the loader and the single-card dry plan.
#pragma once
#include <algorithm>
#include <cstdint>
#include "basalt/models/qwen4exp/kernels/mrope.hpp"

namespace basalt::models::qwen4exp::generate {

inline int64_t mrope_table_rows(int64_t context, int batch) {
    return (context + 64) * (1 + std::min<int64_t>(std::max(batch, 1), kernels::kMropeSlots));
}
inline uint64_t mrope_table_bytes(int64_t context, int batch) {
    return (uint64_t) mrope_table_rows(context, batch) * 3 * sizeof(int32_t);
}

}  // namespace basalt::models::qwen4exp::generate
