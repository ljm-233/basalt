// Narrow opt-in GDN slice policy; CUDA-independent so partition bounds can be tested on CPU.
#pragma once
#include <cstdint>
namespace basalt::kernels {
constexpr int64_t gdn_slice_chunks(int64_t l2, int64_t bytes_per_chunk, int64_t sm, int64_t kh,
                                    int64_t max_chunks, bool discrete_opt_in) {
    if (discrete_opt_in) return max_chunks;
    int64_t chunks = l2 > 0 ? (l2 * 3 / 10) / bytes_per_chunk : 24;
    const int64_t wave = 4 * sm / kh;
    if (wave > 0 && chunks >= wave) chunks = (chunks / wave) * wave;
    if (chunks < 8) chunks = 8;
    if (chunks > max_chunks) chunks = max_chunks;
    return chunks;
}
}  // namespace basalt::kernels
