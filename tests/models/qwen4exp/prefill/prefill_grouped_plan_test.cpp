// prefill_grouped_plan_test - CPU unit tests for layer-grouped prefill planning (group partitioning,
// drafter tap layer mapping, host RAM budget clamping, super-window partitioning, and bandwidth crossover).
#include "models/qwen4exp/prefill/grouped_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace {
using namespace basalt::prefill::detail;

int fail(const char* msg, int line) {
    std::fprintf(stderr, "FAIL (line %d): %s\n", line, msg);
    return 1;
}

#define CHECK(cond) do { if (!(cond)) return fail(#cond, __LINE__); } while (0)

int test_disk_group_cap() {
    CHECK(disk_group_extra_limit(0, 0) == 0);
    CHECK(disk_group_extra_limit(1, 10) == 0);
    CHECK(disk_group_extra_limit(10, 0) == 9);
    CHECK(disk_group_extra_limit(10, 1) == 0);
    CHECK(disk_group_extra_limit(10, 10) == 9);
    CHECK(disk_group_extra_limit(10, 11) == 9);
    for (int cap : {0, 1, 3, 10, 11}) {
        const auto groups = build_layer_groups(0, 40, 4, 1 + disk_group_extra_limit(10, cap));
        CHECK(groups.size() == (cap == 1 ? 10u : cap == 3 ? 4u : 1u));
        CHECK(groups.front().lb == 0 && groups.back().le == 40);
        for (size_t i = 1; i < groups.size(); ++i) CHECK(groups[i - 1].le == groups[i].lb);
    }
    return 0;
}

int test_build_layer_groups() {
    // Qwen4-35B-A3B: 40 layers, qsa_interval = 4 -> 10 groups [0..4), [4..8), ..., [36..40)
    const auto g40 = build_layer_groups(0, 40, 4);
    CHECK(g40.size() == 10);
    for (int64_t i = 0; i < 10; ++i) {
        CHECK(g40[(size_t) i].lb == i * 4);
        CHECK(g40[(size_t) i].le == (i + 1) * 4);
        CHECK(g40[(size_t) i].qsa_begin == i);
        CHECK(g40[(size_t) i].qsa_end == i + 1);
    }

    // Multi-QSA grouping (S=2, S=5, S=10): cuts group boundaries proportionally to spare staging pools.
    const auto g40_s2 = build_layer_groups(0, 40, 4, 2);
    CHECK(g40_s2.size() == 5);
    CHECK(g40_s2[0].lb == 0 && g40_s2[0].le == 8 && g40_s2[0].qsa_begin == 0 && g40_s2[0].qsa_end == 2);
    CHECK(g40_s2[4].lb == 32 && g40_s2[4].le == 40 && g40_s2[4].qsa_begin == 8 && g40_s2[4].qsa_end == 10);

    const auto g40_s10 = build_layer_groups(0, 40, 4, 10);
    CHECK(g40_s10.size() == 1);
    CHECK(g40_s10[0].lb == 0 && g40_s10[0].le == 40 && g40_s10[0].qsa_begin == 0 && g40_s10[0].qsa_end == 10);

    // Trailing GDN layers after the last QSA layer form a final non-QSA group.
    const auto g42 = build_layer_groups(0, 42, 4);
    CHECK(g42.size() == 11);
    CHECK(g42[10].lb == 40 && g42[10].le == 42);
    CHECK(g42[10].qsa_begin == g42[10].qsa_end);

    // Sub-range keeps global QSA ordinals.
    const auto sub = build_layer_groups(4, 12, 4);
    CHECK(sub.size() == 2);
    CHECK(sub[0].lb == 4 && sub[0].le == 8 && sub[0].qsa_begin == 1 && sub[0].qsa_end == 2);
    CHECK(sub[1].lb == 8 && sub[1].le == 12 && sub[1].qsa_begin == 2 && sub[1].qsa_end == 3);

    CHECK(build_layer_groups(0, 0, 4).empty());
    return 0;
}

int test_tap_write_layer() {
    // block_input (hc_mean = false): writes at target + 1, except target == n_layers - 1 writes at n_layers - 1.
    CHECK(tap_write_layer(3, 40, false) == 4);
    CHECK(tap_write_layer(15, 40, false) == 16);
    CHECK(tap_write_layer(39, 40, false) == 39);
    // hc_mean = true: writes at target layer itself.
    CHECK(tap_write_layer(3, 40, true) == 3);
    CHECK(tap_write_layer(39, 40, true) == 39);
    return 0;
}

int test_host_budget() {
    CHECK(grouped_host_budget_bytes(0) == 0);
    CHECK(grouped_host_budget_bytes(4096) == 0);
    CHECK(grouped_host_budget_bytes(2048) == 0);
    // 16 GiB free -> (16384 - 4096) / 4 = 3072 MiB
    CHECK(grouped_host_budget_bytes(16384) == (3072ull << 20));
    // Tight above headroom: take at most a quarter of the remaining 104 MiB.
    CHECK(grouped_host_budget_bytes(4200) == (26ull << 20));
    // Large host -> capped at 8 GiB
    CHECK(grouped_host_budget_bytes(92160) == (8192ull << 20));
    return 0;
}

int test_partition_super_windows() {
    const uint64_t rb_row = 10240ull * 2ull;  // 20 KiB/tok
    // 4 chunks of 8192 tokens = 160 MiB/chunk; budget = 350 MiB fits 2 chunks per window -> 2 windows
    const std::vector<int64_t> chunks = {8192, 8192, 8192, 8192};
    const auto wins = partition_super_windows(chunks, rb_row, 0, 350ull << 20);
    CHECK(wins.size() == 2);
    CHECK(wins[0].chunk_begin == 0 && wins[0].chunk_end == 2 && wins[0].tok_begin == 0 && wins[0].tok_count == 16384);
    CHECK(wins[1].chunk_begin == 2 && wins[1].chunk_end == 4 && wins[1].tok_begin == 16384 && wins[1].tok_count == 16384);

    // Budget smaller than one chunk -> empty (caller falls back to chunk-major).
    CHECK(partition_super_windows(chunks, rb_row, 0, 100ull << 20).empty());

    // Variable head chunk + trailing tail chunk preserves exact token offsets (40 + 160 = 200 MiB, 160 + 19.5 = 179.5 MiB).
    const std::vector<int64_t> var = {2048, 8192, 8192, 1000};
    const auto wv = partition_super_windows(var, rb_row, 0, 250ull << 20);
    CHECK(wv.size() == 2);
    CHECK(wv[0].chunk_begin == 0 && wv[0].chunk_end == 2 && wv[0].tok_begin == 0 && wv[0].tok_count == 10240);
    CHECK(wv[1].chunk_begin == 2 && wv[1].chunk_end == 4 && wv[1].tok_begin == 10240 && wv[1].tok_count == 9192);
    return 0;
}

int test_resident_grouped_shape_and_budget() {
    const std::vector<int64_t> full(8, 4096);
    std::vector<int64_t> tail = full;
    tail.back() = 4095;
    CHECK(resident_grouped_chunk_shape(full));
    CHECK(resident_grouped_chunk_shape(tail));
    std::vector<int64_t> short_chunks(7, 4096);
    CHECK(!resident_grouped_chunk_shape(short_chunks));
    CHECK(resident_grouped_chunk_shape(std::vector<int64_t>(33, 4096)));
    CHECK(resident_grouped_chunk_shape(std::vector<int64_t>(34, 4096)));
    CHECK(resident_grouped_chunk_shape(std::vector<int64_t>(64, 4096)));
    CHECK(resident_grouped_chunk_shape(std::vector<int64_t>(65, 4096)));
    CHECK(!resident_grouped_chunk_shape(std::vector<int64_t>(66, 4096)));
    std::vector<int64_t> early_short = full;
    early_short[0] = 4095;
    CHECK(!resident_grouped_chunk_shape(early_short));
    std::vector<int64_t> empty_tail = full;
    empty_tail.back() = 0;
    CHECK(!resident_grouped_chunk_shape(empty_tail));
    CHECK(resident_grouped_host_budget_bytes(16384) == (512ull << 20));
    CHECK(resident_grouped_host_budget_bytes(4200) == (26ull << 20));
    CHECK(resident_grouped_host_budget_bytes(4096) == 0);
    constexpr uint64_t row = 16384, budget = 512ull << 20;
    CHECK(prefer_resident_fixed_chunk(34002, 3840, 4096, 0, row, budget));
    CHECK(!prefer_resident_fixed_chunk(34002, 3840, 3840, 0, row, budget));
    CHECK(!prefer_resident_fixed_chunk(34002, 4096, 4096, 0, row, budget));
    CHECK(!prefer_resident_fixed_chunk(34002, 3840, 4096, 256, row, budget));
    CHECK(!prefer_resident_fixed_chunk(34002, 3840, 4096, 0, row, 64ull << 20));
    CHECK(!prefer_resident_fixed_chunk(28672, 3840, 4096, 0, row, budget));
    CHECK(!prefer_resident_fixed_chunk(266241, 3840, 4096, 0, row, budget));
    CHECK(!prefer_resident_fixed_chunk(34002, 3840, 4096, 0, 0, budget));
    return 0;
}

int test_resident_layer_groups() {
    // 8 chunks x 4096 tokens, 2 QSA layers per group -> 5 contiguous 8-layer groups covering layers 0..40.
    const auto groups = build_layer_groups(0, 40, 4, kResidentGroupedQsaPerGroup);
    CHECK(groups.size() == 5);
    int64_t expected_layer = 0;
    for (size_t i = 0; i < groups.size(); ++i) {
        CHECK(groups[i].lb == (int64_t) i * 8 && groups[i].le == (int64_t) (i + 1) * 8);
        CHECK(groups[i].qsa_begin == (int64_t) i * 2 && groups[i].qsa_end == (int64_t) (i + 1) * 2);
        for (int64_t l = groups[i].lb; l < groups[i].le; ++l) CHECK(l == expected_layer++);
        if (i > 0) CHECK(groups[i - 1].le == groups[i].lb);
    }
    CHECK(expected_layer == 40);
    // A non-zero sub-range keeps global QSA ordinals and contiguous layer order.
    const auto sub = build_layer_groups(8, 32, 4, kResidentGroupedQsaPerGroup);
    CHECK(sub.size() == 3);
    CHECK(sub.front().lb == 8 && sub.front().qsa_begin == 2 && sub.front().qsa_end == 4);
    CHECK(sub.back().le == 32 && sub.back().qsa_end == 8);
    for (size_t i = 1; i < sub.size(); ++i) CHECK(sub[i - 1].le == sub[i].lb);
    return 0;
}

int test_resident_plan_and_rb_ownership() {
    GroupedPlanInput in;
    in.chunk_lens.assign(8, 4096);
    in.n_groups = 5;
    in.n_qsa_groups = 10;
    in.rb_row_bytes = 10240ull * 2ull;
    in.kv_block_bytes = 4224ull;
    in.page_size = 4;
    in.disk_kv = false;
    in.host_budget_bytes = resident_grouped_host_budget_bytes(16384);
    auto p = plan_resident_grouped(in);
    CHECK(p.use_grouped);
    CHECK(p.windows.size() == 2);
    CHECK(super_windows_cover_chunks(p.windows, in.chunk_lens.size()));
    CHECK(p.windows[0].chunk_begin == 0 && p.windows[0].chunk_end == 6 && p.windows[0].tok_count == 24576);
    CHECK(p.windows[1].chunk_begin == 6 && p.windows[1].chunk_end == 8 && p.windows[1].tok_begin == 24576);
    CHECK(p.max_win_chunks == 6 && p.max_win_tokens == 24576);
    CHECK((uint64_t) p.max_win_tokens * in.rb_row_bytes <= in.host_budget_bytes);
    CHECK((uint64_t) p.max_win_tokens * in.rb_row_bytes <= (512ull << 20));
    CHECK(p.est_kv_saved_ms == 0.0 && p.est_rb_ms == 0.0);

    // Short tail and non-zero prompt start preserve exact chunk ownership and offsets.
    auto tail = in;
    tail.chunk_lens.back() = 4095;
    tail.pos0 = 100000;
    const auto pt = plan_resident_grouped(tail);
    CHECK(pt.use_grouped && super_windows_cover_chunks(pt.windows, tail.chunk_lens.size()));
    CHECK(pt.windows.size() == 2 && pt.max_win_chunks == 6 && pt.max_win_tokens == 24576);
    CHECK(pt.windows.back().tok_begin == 24576 && pt.windows.back().tok_count == 8191);

    // A window plan that would overlap or skip a chunk is rejected as invalid ownership.
    std::vector<SuperWindow> overlap = {{0, 2, 0, 8192}, {1, 3, 8192, 8192}};
    CHECK(!super_windows_cover_chunks(overlap, 4));

    // One chunk cannot fit -> no plan; one chunk per window -> no locality gain, fallback.
    auto tight = in;
    tight.host_budget_bytes = 40ull << 20;
    CHECK(!plan_resident_grouped(tight).use_grouped);
    auto singleton = in;
    singleton.host_budget_bytes = 100ull << 20;
    CHECK(!plan_resident_grouped(singleton).use_grouped);
    // Actual 128K resident layout: 32 full chunks plus short tail; rebalance 8+8+8+8+1 to 8+8+8+7+2.
    auto long_read = in;
    long_read.chunk_lens.assign(33, 4096);
    long_read.chunk_lens.back() = 231;
    long_read.pos0 = 37;
    long_read.rb_row_bytes = 8192ull * 2ull;
    const auto pl = plan_resident_grouped(long_read);
    CHECK(pl.use_grouped && pl.windows.size() == 5 && pl.max_win_chunks == 8);
    CHECK(super_windows_cover_chunks(pl.windows, long_read.chunk_lens.size()));
    CHECK(pl.windows[3].chunk_end - pl.windows[3].chunk_begin == 7);
    CHECK(pl.windows[4].chunk_end - pl.windows[4].chunk_begin == 2);
    CHECK(pl.windows[4].tok_count == 4096 + 231 && pl.windows[4].tok_begin == 31 * 4096);
    for (const auto& w : pl.windows) CHECK((uint64_t) w.tok_count * long_read.rb_row_bytes <= long_read.host_budget_bytes);
    // Actual 256K full window count and the just-over-256K tail boundary.
    long_read.chunk_lens.assign(64, 4096);
    auto p256 = plan_resident_grouped(long_read);
    CHECK(p256.use_grouped && p256.windows.size() == 8 && p256.max_win_chunks == 8);
    CHECK(super_windows_cover_chunks(p256.windows, 64));
    for (const auto& w : p256.windows) CHECK(w.tok_count == 32768);
    long_read.chunk_lens.push_back(1);
    p256 = plan_resident_grouped(long_read);
    CHECK(p256.use_grouped && p256.windows.size() == 9 && p256.max_win_chunks == 8);
    CHECK(super_windows_cover_chunks(p256.windows, 65));
    CHECK(p256.windows[7].chunk_end - p256.windows[7].chunk_begin == 7);
    CHECK(p256.windows[8].tok_begin == 63 * 4096 && p256.windows[8].tok_count == 4097);
    for (const auto& w : p256.windows) CHECK((uint64_t) w.tok_count * long_read.rb_row_bytes <= long_read.host_budget_bytes);
    // A previous two-chunk window may not become a singleton during rebalance.
    long_read.chunk_lens.assign(9, 4096);
    long_read.host_budget_bytes = 128ull << 20;
    CHECK(!plan_resident_grouped(long_read).use_grouped);
    return 0;
}

int test_resident_empty_stage_binding() {
    const int sentinel = 0;
    CHECK(!resident_grouped_stage_live(true, true));
    CHECK(resident_grouped_stage_ptr(true, 2, &sentinel) == nullptr);
    CHECK(resident_grouped_stage_live(false, true));
    CHECK(resident_grouped_stage_ptr(false, 2, &sentinel) == &sentinel);
    CHECK(!resident_grouped_stage_live(false, false));
    CHECK(resident_grouped_stage_ptr(false, 0, &sentinel) == nullptr);
    return 0;
}

int test_plan_crossover() {
    GroupedPlanInput base;
    base.n_groups = 10;
    base.n_qsa_groups = 10;
    base.rb_row_bytes = 10240ull * 2ull;
    base.kv_block_bytes = 4224ull;  // int8: 1056 B/tok
    base.page_size = 4;
    base.host_budget_bytes = 8192ull << 20;

    // Single chunk never uses layer-grouped.
    {
        auto in = base;
        in.disk_kv = true;
        in.link_gbps = 200.0;
        in.chunk_lens = {8192};
        CHECK(!plan_layer_grouped(in).use_grouped);
    }

    // Disk KV on UMA (200 GB/s): wins from 16K (2 chunks) onward.
    {
        auto in = base;
        in.disk_kv = true;
        in.link_gbps = 200.0;
        in.chunk_lens.assign(8, 8192);  // 64K
        const auto p = plan_layer_grouped(in);
        CHECK(p.use_grouped);
        CHECK(p.windows.size() == 1);
        CHECK(p.est_kv_saved_ms > p.est_rb_ms * 4.0);
    }

    // Disk KV on discrete PCIe 4 (28 GB/s): 2 chunks (16K) stays chunk-major; 8 chunks (64K) activates grouped.
    {
        auto in = base;
        in.disk_kv = true;
        in.link_gbps = 28.0;
        in.chunk_lens.assign(2, 8192);
        CHECK(!plan_layer_grouped(in).use_grouped);
        in.chunk_lens.assign(8, 8192);
        CHECK(plan_layer_grouped(in).use_grouped);
    }

    // RAM-streamed INT8 KV: 64K and 128K stay chunk-major (history_copy hides staging behind GDN);
    // on a discrete GPU (1800 GB/s, 28 GB/s PCIe 4), ultra-long 1280K exceeds the GDN hide window and activates.
    {
        auto in = base;
        in.disk_kv = false;
        in.link_gbps = 28.0;
        in.card_bw_gbps = 1800.0;
        in.chunk_lens.assign(8, 8192);    // 64K
        CHECK(!plan_layer_grouped(in).use_grouped);
        in.chunk_lens.assign(16, 8192);   // 128K
        CHECK(!plan_layer_grouped(in).use_grouped);
        in.chunk_lens.assign(160, 8192);  // 1280K
        in.host_budget_bytes = 32768ull << 20;
        CHECK(plan_layer_grouped(in).use_grouped);
    }

    // RAM-streamed FP16 KV (2x KV bytes): on an integrated GPU with slower GDN compute (273 GB/s, 59 GB/s link),
    // 256K stays chunk-major because 3 GDN layers hide the 512 MiB transfer; on discrete (1800 GB/s, 28 GB/s), 640K activates.
    {
        auto in = base;
        in.disk_kv = false;
        in.kv_block_bytes = 8192ull;
        in.link_gbps = 59.0;
        in.card_bw_gbps = 273.0;
        in.chunk_lens.assign(32, 8192);   // 256K on UMA stays chunk-major
        CHECK(!plan_layer_grouped(in).use_grouped);
        in.link_gbps = 28.0;
        in.card_bw_gbps = 1800.0;
        in.chunk_lens.assign(80, 8192);   // 640K on discrete activates
        in.host_budget_bytes = 16384ull << 20;
        CHECK(plan_layer_grouped(in).use_grouped);
    }

    // Deep multi-turn continuation (pos0 = 1M, 4 new chunks) on discrete PCIe 4 activates for RAM-streamed INT8.
    {
        auto in = base;
        in.disk_kv = false;
        in.pos0 = 1048576;
        in.link_gbps = 28.0;
        in.card_bw_gbps = 1800.0;
        in.chunk_lens.assign(4, 8192);
        CHECK(plan_layer_grouped(in).use_grouped);
    }

    // Zero host RAM budget disables multi-group mode cleanly, while single-group persistent staging needs zero host Rb.
    {
        auto in = base;
        in.disk_kv = true;
        in.link_gbps = 200.0;
        in.chunk_lens.assign(16, 8192);
        in.host_budget_bytes = 0;
        CHECK(!plan_layer_grouped(in).use_grouped);
        in.n_groups = 1;
        const auto p1 = plan_layer_grouped(in);
        CHECK(p1.use_grouped);
        CHECK(p1.windows.size() == 1);
        CHECK(p1.est_rb_ms == 0.0);
    }
    return 0;
}


int test_reverse_disk_windows() {
    const auto history = [](const GroupedPlan& p) {
        int64_t tokens = 0;
        for (const auto& w : p.windows) tokens += w.tok_begin;
        return tokens;
    };
    GroupedPlanInput in;
    in.n_groups = 10;
    in.n_qsa_groups = 10;
    in.rb_row_bytes = 16384;
    in.kv_block_bytes = 4096;
    in.page_size = 4;
    in.disk_kv = true;
    in.link_gbps = 28.0;
    in.host_budget_bytes = 1057ull << 20;
    in.chunk_lens.assign(180, 4096);
    in.chunk_lens.back() = 4086;
    auto original = plan_layer_grouped(in);
    auto next = original;
    CHECK(original.use_grouped && original.windows.size() == 12);
    CHECK(original.windows.front().chunk_end == 16 && original.windows.back().chunk_begin == 176);
    CHECK(prefer_reverse_disk_windows(in, next));
    CHECK(next.windows.size() == 12 && next.windows.front().chunk_end == 4);
    CHECK(next.windows.back().chunk_begin == 164 && next.max_win_tokens == original.max_win_tokens);
    CHECK(history(original) * 1024 * 10 == 44291850240ll);
    CHECK(history(next) * 1024 * 10 == 38755368960ll);
    CHECK((history(original) - history(next)) * 1024 * 10 == 5536481280ll);
    CHECK(next.est_rb_ms == original.est_rb_ms && next.est_kv_saved_ms > original.est_kv_saved_ms);

    // Actual cap=2 run: the partial tail fits under the free budget with an extra chunk,
    // but not within the original 16-chunk allocation. Repartition against that allocation.
    auto short_tail = in;
    short_tail.chunk_lens.assign(67, 4096);
    short_tail.chunk_lens.back() = 3563;
    short_tail.host_budget_bytes = 1085ull << 20;
    const auto before_tail = plan_layer_grouped(short_tail);
    auto after_tail = before_tail;
    CHECK(before_tail.windows.size() == 5 && before_tail.max_win_chunks == 16);
    CHECK(prefer_reverse_disk_windows(short_tail, after_tail));
    CHECK(after_tail.windows.front().chunk_end == 3 && after_tail.max_win_tokens == before_tail.max_win_tokens);
    CHECK(history(before_tail) - history(after_tail) == 212992);

    auto continuation = in;
    continuation.pos0 = 1;
    auto rejected = plan_layer_grouped(continuation);
    CHECK(!prefer_reverse_disk_windows(continuation, rejected));
    auto ram = in;
    ram.disk_kv = false;
    rejected = plan_layer_grouped(ram);
    CHECK(!prefer_reverse_disk_windows(ram, rejected));
    auto taps = in;
    taps.tap_bytes_per_chunk = 4096;
    rejected = plan_layer_grouped(taps);
    CHECK(!prefer_reverse_disk_windows(taps, rejected));

    // Independently enumerate optimal partitions with the original number of windows and allocation cap.
    constexpr int64_t inf = std::numeric_limits<int64_t>::max() / 4;
    size_t changed = 0;
    for (int n = 8; n <= 48; ++n) for (int width = 2; width <= 20; ++width)
      for (int tail : {1, 1024, 4095, 4096}) {
        in.chunk_lens.assign(n, 4096);
        in.chunk_lens.back() = tail;
        in.host_budget_bytes = ((uint64_t) width * 4096 + 2048) * in.rb_row_bytes;
        const auto before = plan_layer_grouped(in);
        auto after = before;
        if (!prefer_reverse_disk_windows(in, after)) {
            CHECK(history(before) == history(after));
            continue;
        }
        ++changed;
        CHECK(after.windows.size() == before.windows.size());
        CHECK(after.max_win_tokens <= before.max_win_tokens);
        CHECK(super_windows_cover_chunks(after.windows, in.chunk_lens.size()));
        std::vector<int64_t> prefix(n + 1);
        for (int i = 0; i < n; ++i) prefix[i + 1] = prefix[i] + in.chunk_lens[i];
        std::vector<std::vector<int64_t>> dp(after.windows.size() + 1, std::vector<int64_t>(n + 1, inf));
        dp[0][0] = 0;
        for (size_t r = 1; r < dp.size(); ++r) for (int i = 0; i <= n; ++i)
          for (int j = i + 2; j <= n; ++j) {
            if (prefix[j] - prefix[i] > before.max_win_tokens) break;
            if (dp[r - 1][i] < inf)
                dp[r][j] = std::min(dp[r][j], dp[r - 1][i] + prefix[i]);
          }
        for (const auto& w : after.windows) {
            CHECK(w.chunk_end - w.chunk_begin >= 2);
            CHECK(w.tok_begin == prefix[w.chunk_begin]);
            CHECK(w.tok_count == prefix[w.chunk_end] - prefix[w.chunk_begin]);
            CHECK((uint64_t) w.tok_count * in.rb_row_bytes <= in.host_budget_bytes);
        }
        CHECK(history(after) < history(before));
        CHECK(history(after) == dp.back().back());
    }
    CHECK(changed > 0);
    std::printf("reverse disk oracle: %zu improved partitions, original budget intact\n", changed);
    return 0;
}

}  // namespace

int main() {
    if (test_disk_group_cap() != 0) return 1;
    if (test_build_layer_groups() != 0) return 1;
    if (test_tap_write_layer() != 0) return 1;
    if (test_host_budget() != 0) return 1;
    if (test_partition_super_windows() != 0) return 1;
    if (test_resident_grouped_shape_and_budget() != 0) return 1;
    if (test_resident_layer_groups() != 0) return 1;
    if (test_resident_plan_and_rb_ownership() != 0) return 1;
    if (test_resident_empty_stage_binding() != 0) return 1;
    if (test_plan_crossover() != 0) return 1;
    if (test_reverse_disk_windows() != 0) return 1;
    std::printf("prefill_grouped_plan_test: ok\n");
    return 0;
}
