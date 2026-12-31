#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace basalt::prefill::detail {

// A cap limits extra pools, never the primary stage. Zero preserves the allocator's full range.
inline int64_t disk_group_extra_limit(int64_t total_qsa, int64_t cap) {
    const int64_t width = cap == 0 ? total_qsa : std::min(total_qsa, cap);
    return width > 0 ? width - 1 : 0;
}

/// One layer group spanning one or more consecutive QSA layers (or trailing GDN layers after the last QSA layer).
struct LayerGroup {
    int64_t lb = 0;         ///< inclusive start layer
    int64_t le = 0;         ///< exclusive end layer
    int64_t qsa_begin = 0;  ///< inclusive first QSA ordinal in this group (equals qsa_end when none)
    int64_t qsa_end = 0;    ///< exclusive last QSA ordinal in this group
};

/// Partitions [lb, le) into contiguous groups each containing up to `qsa_per_group` QSA layers
/// (`l % qsa_interval == qsa_interval - 1`). Trailing GDN layers after the last QSA layer form a final group.
inline std::vector<LayerGroup> build_layer_groups(int64_t lb, int64_t le, int64_t qsa_interval,
                                                  int64_t qsa_per_group = 1) {
    std::vector<LayerGroup> groups;
    if (lb < 0 || le <= lb) return groups;
    const int64_t interval = qsa_interval > 0 ? qsa_interval : 1;
    const int64_t per_grp = qsa_per_group > 0 ? qsa_per_group : 1;
    int64_t cur = lb;
    int64_t q_begin = -1;
    int64_t q_count = 0;
    for (int64_t l = lb; l < le; ++l) {
        if (l % interval == interval - 1) {
            const int64_t ord = l / interval;
            if (q_count == 0) q_begin = ord;
            ++q_count;
            if (q_count == per_grp) {
                groups.push_back(LayerGroup{cur, l + 1, q_begin, ord + 1});
                cur = l + 1;
                q_begin = -1;
                q_count = 0;
            }
        }
    }
    if (cur < le) {
        const int64_t q_end = q_count > 0 ? (q_begin + q_count) : 0;
        groups.push_back(LayerGroup{cur, le, q_count > 0 ? q_begin : 0, q_end});
    }
    return groups;
}

/// Global layer index at which drafter tap slot targeting `target_layer` writes into `df_taps_`.
inline int64_t tap_write_layer(int target_layer, int64_t n_layers, bool hc_mean) {
    if ((int64_t) target_layer + 1 == n_layers) return n_layers - 1;
    return hc_mean ? (int64_t) target_layer : (int64_t) target_layer + 1;
}

/// Safe pageable host RAM budget (in bytes) for inter-group BF16 residual and drafter tap storage.
/// Leaves at least 4 GiB system headroom and uses at most 25% of the remaining available RAM, capped at 8 GiB.
inline uint64_t grouped_host_budget_bytes(uint64_t avail_mib) {
    constexpr uint64_t kHeadroomMib = 4096;
    constexpr uint64_t kMaxMib = 8192;
    if (avail_mib <= kHeadroomMib) return 0;
    const uint64_t share = (avail_mib - kHeadroomMib) / 4;
    return std::min(share, kMaxMib) << 20;
}

// Resident experiment: 8–65 chunks of 4096 tokens, 2 QSA layers per group; bound each host window.
inline constexpr size_t kResidentGroupedMinChunks = 8;
inline constexpr size_t kResidentGroupedMaxChunks = 65;
inline constexpr int64_t kResidentGroupedChunkTokens = 4096;
inline constexpr int64_t kResidentGroupedQsaPerGroup = 2;
inline constexpr uint64_t kResidentGroupedHostRbCapBytes = uint64_t{512} << 20;

inline bool resident_grouped_chunk_shape(const std::vector<int64_t>& chunk_lens) {
    if (chunk_lens.size() < kResidentGroupedMinChunks || chunk_lens.size() > kResidentGroupedMaxChunks) return false;
    for (size_t i = 0; i + 1 < chunk_lens.size(); ++i)
        if (chunk_lens[i] != kResidentGroupedChunkTokens) return false;
    return !chunk_lens.empty() && chunk_lens.back() > 0 && chunk_lens.back() <= kResidentGroupedChunkTokens;
}

inline uint64_t resident_grouped_host_budget_bytes(uint64_t avail_mib) {
    return std::min(grouped_host_budget_bytes(avail_mib), kResidentGroupedHostRbCapBytes);
}

// Resident mode never exposes a grouped KV stage: qsa.cpp must fall back to m.stage and keep grouped_stage_live false.
inline bool resident_grouped_stage_live(bool resident_mode, bool grp_has_staged_qsa) noexcept {
    return !resident_mode && grp_has_staged_qsa;
}

inline const void* resident_grouped_stage_ptr(bool resident_mode, int64_t grp_qsa_count, const void* stage_slots) noexcept {
    return resident_mode ? nullptr : (grp_qsa_count > 0 ? stage_slots : nullptr);
}

/// One super-chunk window [chunk_begin, chunk_end) over the prompt's chunk sequence.
struct SuperWindow {
    size_t chunk_begin = 0;
    size_t chunk_end = 0;
    int64_t tok_begin = 0;
    int64_t tok_count = 0;
};

struct GroupedPlanInput {
    std::vector<int64_t> chunk_lens;
    int64_t pos0 = 0;
    int64_t n_groups = 0;
    int64_t n_qsa_groups = 0;
    uint64_t rb_row_bytes = 0;            ///< D * sizeof(uint16_t)
    uint64_t tap_bytes_per_chunk = 0;     ///< earlier-group drafter tap bytes per chunk (0 when unused)
    uint64_t kv_block_bytes = 0;          ///< bytes of one K+V page (e.g. 4224 for int8, 8192 for fp16)
    int64_t page_size = 4;
    bool disk_kv = false;
    double link_gbps = 0.0;
    double card_bw_gbps = 0.0;
    int64_t qsa_interval = 4;
    uint64_t host_budget_bytes = 0;
};

struct GroupedPlan {
    bool use_grouped = false;
    std::vector<SuperWindow> windows;
    int64_t max_win_tokens = 0;
    size_t max_win_chunks = 0;
    double est_kv_saved_ms = 0.0;
    double est_rb_ms = 0.0;
};

/// Partition `chunk_lens` into super-chunk windows whose host `Rb` + tap footprint fits `budget_bytes`.
inline std::vector<SuperWindow> partition_super_windows(const std::vector<int64_t>& chunk_lens,
                                                        uint64_t rb_row_bytes, uint64_t tap_bytes_per_chunk,
                                                        uint64_t budget_bytes) {
    std::vector<SuperWindow> out;
    if (chunk_lens.empty() || rb_row_bytes == 0 || budget_bytes == 0) return out;
    size_t i = 0;
    int64_t tok_off = 0;
    while (i < chunk_lens.size()) {
        size_t j = i;
        int64_t w_tok = 0;
        uint64_t w_bytes = 0;
        while (j < chunk_lens.size()) {
            const uint64_t add = (uint64_t) chunk_lens[j] * rb_row_bytes + tap_bytes_per_chunk;
            if (j > i && w_bytes + add > budget_bytes) break;
            if (j == i && add > budget_bytes) return {};
            w_bytes += add;
            w_tok += chunk_lens[j];
            ++j;
        }
        out.push_back(SuperWindow{i, j, tok_off, w_tok});
        tok_off += w_tok;
        i = j;
    }
    return out;
}

/// A valid window plan owns every prompt chunk exactly once, in contiguous order (no gaps or overlaps).
inline bool super_windows_cover_chunks(const std::vector<SuperWindow>& windows, size_t n_chunks) {
    if (n_chunks == 0) return false;
    size_t next = 0;
    for (const SuperWindow& w : windows) {
        if (w.chunk_begin != next || w.chunk_end <= w.chunk_begin || w.chunk_end > n_chunks) return false;
        next = w.chunk_end;
    }
    return next == n_chunks;
}

/// Resident-KV planning uses only host-Rb partitioning; there is no KV transfer benefit estimate to apply.
inline GroupedPlan plan_resident_grouped(const GroupedPlanInput& in) {
    GroupedPlan plan;
    if (!resident_grouped_chunk_shape(in.chunk_lens) || in.n_groups <= 1 || in.rb_row_bytes == 0 || in.host_budget_bytes == 0)
        return plan;
    const uint64_t budget = std::min(in.host_budget_bytes, kResidentGroupedHostRbCapBytes);
    plan.windows = partition_super_windows(in.chunk_lens, in.rb_row_bytes, in.tap_bytes_per_chunk, budget);
    if (!super_windows_cover_chunks(plan.windows, in.chunk_lens.size())) return GroupedPlan{};
    // A singleton tail can borrow one chunk from its predecessor without increasing the host-Rb cap.
    if (plan.windows.size() > 1 && plan.windows.back().chunk_end - plan.windows.back().chunk_begin == 1) {
        auto& tail = plan.windows.back();
        auto& prev = plan.windows[plan.windows.size() - 2];
        if (prev.chunk_end - prev.chunk_begin < 3) return GroupedPlan{};
        const int64_t moved = in.chunk_lens[tail.chunk_begin - 1];
        const uint64_t tokens = (uint64_t) (tail.tok_count + moved);
        if (in.tap_bytes_per_chunk > budget / 2 ||
            in.rb_row_bytes > (budget - 2 * in.tap_bytes_per_chunk) / tokens) return GroupedPlan{};
        --prev.chunk_end;
        --tail.chunk_begin;
        prev.tok_count -= moved;
        tail.tok_begin -= moved;
        tail.tok_count += moved;
    }
    for (const SuperWindow& w : plan.windows) {
        // A one-chunk window gains no expert locality and would mix normal and grouped paths; fall back cleanly.
        if (w.chunk_end - w.chunk_begin < 2) return GroupedPlan{};
        plan.max_win_tokens = std::max(plan.max_win_tokens, w.tok_count);
        plan.max_win_chunks = std::max(plan.max_win_chunks, w.chunk_end - w.chunk_begin);
    }
    plan.use_grouped = true;
    plan.est_kv_saved_ms = 0.0;
    plan.est_rb_ms = 0.0;
    return plan;
}

// Price only the observed balanced 3840 geometry at the already-supported fixed width.
inline bool prefer_resident_fixed_chunk(int64_t tokens, int64_t balanced, int64_t cap, int64_t head,
                                        uint64_t row_bytes, uint64_t host_budget) {
    constexpr int64_t width = kResidentGroupedChunkTokens;
    if (balanced != 3840 || cap != width || head != 0 || tokens <= 0 ||
        tokens > width * (int64_t) kResidentGroupedMaxChunks)
        return false;
    GroupedPlanInput in;
    in.n_groups = 5;
    in.rb_row_bytes = row_bytes;
    in.host_budget_bytes = host_budget;
    for (int64_t left = tokens; left > 0; left -= width)
        in.chunk_lens.push_back(std::min(left, width));
    return plan_resident_grouped(in).use_grouped;
}

/// Decides whether layer-grouped prefill beats chunk-major prefill under the hardware bandwidth and host RAM budget.
inline GroupedPlan plan_layer_grouped(const GroupedPlanInput& in) {
    GroupedPlan plan;
    if (in.chunk_lens.size() < 2 || in.n_groups < 1 || in.n_qsa_groups <= 0 || in.kv_block_bytes == 0 ||
        in.page_size <= 0)
        return plan;

    if (in.n_groups == 1) {
        // Single-group persistent staging: all QSA layers stay live in VRAM across the prompt (zero host Rb traffic).
        int64_t total_tok = 0;
        for (int64_t cl : in.chunk_lens) total_tok += cl;
        plan.windows.push_back(SuperWindow{0, in.chunk_lens.size(), 0, total_tok});
        plan.max_win_tokens = total_tok;
        plan.max_win_chunks = in.chunk_lens.size();
    } else {
        if (in.rb_row_bytes == 0 || in.host_budget_bytes == 0) return plan;
        plan.windows = partition_super_windows(in.chunk_lens, in.rb_row_bytes, in.tap_bytes_per_chunk,
                                               in.host_budget_bytes);
        if (plan.windows.empty()) return plan;

        bool any_multi = false;
        for (const SuperWindow& w : plan.windows) {
            if (w.chunk_end - w.chunk_begin >= 2) any_multi = true;
            plan.max_win_tokens = std::max(plan.max_win_tokens, w.tok_count);
            plan.max_win_chunks = std::max(plan.max_win_chunks, w.chunk_end - w.chunk_begin);
        }
        if (!any_multi) {
            plan.windows.clear();
            return plan;
        }
    }

    const double kv_bytes_per_tok = (double) in.kv_block_bytes / (double) in.page_size;
    double total_kv_saved_bytes = 0.0;
    double total_kv_written_bytes = 0.0;
    double total_rb_bytes = 0.0;

    for (const SuperWindow& w : plan.windows) {
        const size_t m = w.chunk_end - w.chunk_begin;
        if (m < 2) continue;
        int64_t c_off = w.tok_begin;
        for (size_t idx = w.chunk_begin; idx < w.chunk_end; ++idx) {
            if (idx > w.chunk_begin)
                total_kv_saved_bytes += (double) in.n_qsa_groups * (double) (in.pos0 + c_off) * kv_bytes_per_tok;
            total_kv_written_bytes += (double) in.n_qsa_groups * (double) in.chunk_lens[idx] * kv_bytes_per_tok;
            c_off += in.chunk_lens[idx];
        }
        if (in.n_groups > 1) {
            // D2H + H2D across (n_groups - 1) inter-group boundaries plus any saved drafter taps.
            total_rb_bytes += 2.0 * (double) (in.n_groups - 1) * (double) w.tok_count * (double) in.rb_row_bytes;
            total_rb_bytes += 2.0 * (double) m * (double) in.tap_bytes_per_chunk;
        }
    }

    const double link_gbps = in.link_gbps > 0.0 ? in.link_gbps : 28.0;
    const double bw_gbps = in.card_bw_gbps > 0.0 ? std::clamp(in.card_bw_gbps, 200.0, 4000.0) : 1800.0;
    const int64_t gdn_ahead = std::max<int64_t>(0, (in.qsa_interval > 0 ? in.qsa_interval : 4) - 1);
    plan.est_rb_ms = total_rb_bytes / (link_gbps * 1e6);
    if (in.disk_kv) {
        // Disk staging reads run synchronously on the compute stream (NVMe + scale memcpy + unpack sync),
        // and async stage flush hides synchronous NVMe write stalls behind intervening GDN layers.
        constexpr double kDiskReadGbps = 3.5;
        constexpr double kDiskWriteGbps = 3.0;
        plan.est_kv_saved_ms = (total_kv_saved_bytes / kDiskReadGbps + total_kv_written_bytes / kDiskWriteGbps) / 1e6;
        plan.use_grouped = plan.est_kv_saved_ms > plan.est_rb_ms;
    } else {
        // RAM-streamed KV overlaps history staging on `history_copy` behind the intervening GDN layers
        // (same hardware-bandwidth hide window as `Chunk::use_sparse_history`). Only count the exposed
        // staging time that exceeds that overlap window.
        constexpr double kGdnLayerWeightGb = 1.55;
        double exposed_kv_ms = 0.0;
        for (const SuperWindow& w : plan.windows) {
            const size_t m = w.chunk_end - w.chunk_begin;
            if (m < 2) continue;
            int64_t c_off = w.tok_begin;
            for (size_t idx = w.chunk_begin; idx < w.chunk_end; ++idx) {
                const int64_t cl = in.chunk_lens[idx];
                if (idx > w.chunk_begin) {
                    const double gdn_layer_ms =
                        (kGdnLayerWeightGb / bw_gbps) * 1e3 + 0.0004 * (double) cl * (1800.0 / bw_gbps);
                    const double hide_ms = (double) gdn_ahead * gdn_layer_ms;
                    const double layer_dma_ms = ((double) (in.pos0 + c_off) * kv_bytes_per_tok) / (link_gbps * 1e6);
                    exposed_kv_ms += (double) in.n_qsa_groups * std::max(0.0, layer_dma_ms - hide_ms);
                }
                c_off += cl;
            }
        }
        plan.est_kv_saved_ms = exposed_kv_ms;
        plan.use_grouped = plan.est_kv_saved_ms > plan.est_rb_ms;
    }
    return plan;
}

// Fresh, uniform disk prompts only: fill the largest windows towards the end, without growing the allocation.
// A singleton follows a different execution path, so neither plan may contain one.
inline bool prefer_reverse_disk_windows(const GroupedPlanInput& in, GroupedPlan& plan) {
    constexpr int64_t kChunk = 4096;
    if (!in.disk_kv || !plan.use_grouped || in.pos0 != 0 || in.n_groups <= 1 ||
        in.tap_bytes_per_chunk != 0 || in.rb_row_bytes == 0 || in.n_qsa_groups <= 0 ||
        in.kv_block_bytes == 0 || in.chunk_lens.size() < 8 || plan.windows.size() <= 1 ||
        in.page_size <= 0 || kChunk % in.page_size != 0 ||
        in.chunk_lens.back() <= 0 || in.chunk_lens.back() > kChunk ||
        !std::all_of(in.chunk_lens.begin(), in.chunk_lens.end() - 1, [](int64_t n) { return n == kChunk; }))
        return false;
    for (const auto& w : plan.windows)
        if (w.chunk_end - w.chunk_begin < 2) return false;

    const std::vector<int64_t> reversed(in.chunk_lens.rbegin(), in.chunk_lens.rend());
    if (plan.max_win_tokens <= 0 || (uint64_t) plan.max_win_tokens > in.host_budget_bytes / in.rb_row_bytes)
        return false;
    // Do not let the short tail buy a wider window than the already-accepted forward allocation.
    const uint64_t original_bytes = (uint64_t) plan.max_win_tokens * in.rb_row_bytes;
    auto windows = partition_super_windows(reversed, in.rb_row_bytes, 0, original_bytes);
    if (windows.size() != plan.windows.size()) return false;
    const size_t count = in.chunk_lens.size();
    const int64_t total = plan.windows.back().tok_begin + plan.windows.back().tok_count;
    std::reverse(windows.begin(), windows.end());
    for (auto& w : windows) {
        w = {count - w.chunk_end, count - w.chunk_begin, total - w.tok_begin - w.tok_count, w.tok_count};
    }
    if (windows.front().chunk_end == 1) {
        auto& first = windows[0];
        auto& next = windows[1];
        if (next.chunk_end - next.chunk_begin < 3) return false;
        const int64_t moved = in.chunk_lens[first.chunk_end];
        ++first.chunk_end;
        ++next.chunk_begin;
        first.tok_count += moved;
        next.tok_begin += moved;
        next.tok_count -= moved;
    }
    if (!super_windows_cover_chunks(windows, count)) return false;
    int64_t max_tokens = 0, old_history = 0, new_history = 0;
    size_t max_chunks = 0;
    for (size_t i = 0; i < windows.size(); ++i) {
        const auto& w = windows[i];
        if (w.chunk_end - w.chunk_begin < 2 || w.tok_count > plan.max_win_tokens ||
            (uint64_t) w.tok_count > in.host_budget_bytes / in.rb_row_bytes)
            return false;
        max_tokens = std::max(max_tokens, w.tok_count);
        max_chunks = std::max(max_chunks, w.chunk_end - w.chunk_begin);
        old_history += plan.windows[i].tok_begin;
        new_history += w.tok_begin;
    }
    if (new_history >= old_history) return false;
    plan.windows = std::move(windows);
    plan.max_win_tokens = max_tokens;
    plan.max_win_chunks = max_chunks;
    // Same group count and no taps: Rb traffic is unchanged, and skipped history reload grows by this amount.
    plan.est_kv_saved_ms += (double) (old_history - new_history) * (double) in.n_qsa_groups *
                            ((double) in.kv_block_bytes / (double) in.page_size) / 3.5e6;
    return true;
}

}  // namespace basalt::prefill::detail
