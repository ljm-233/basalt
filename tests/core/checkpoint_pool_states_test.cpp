// tests/core/checkpoint_pool_states_test.cpp - whole-state accounting in CheckpointPool (CPU only).
#include "basalt/core/conversation_pool.hpp"

#include <cstddef>
#include <cstdio>
#include <vector>

namespace {

using basalt::core::CheckpointBytes;
using CheckpointPool = basalt::core::CheckpointBytes::allocator_type;

int g_fail = 0;
#define CHECK(c)                                                                         \
    do {                                                                                 \
        if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } \
    } while (0)

void test_states_in_piece_boundaries() {
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t s = 2 * MiB + 1;
    constexpr size_t step = (s + CheckpointPool::kAlign - 1) / CheckpointPool::kAlign * CheckpointPool::kAlign;

    CHECK(CheckpointPool::states_in_piece(0, s) == 0);
    CHECK(CheckpointPool::states_in_piece(s, 0) == 0);
    CHECK(CheckpointPool::states_in_piece(MiB, s) == 0);
    CHECK(CheckpointPool::states_in_piece(s - 1, s) == 0);
    CHECK(CheckpointPool::states_in_piece(s, s) == 1);
    // Split in CheckpointPool::take rounds the first slice up to kAlign, so 2*s holds only 1 unaligned state.
    CHECK(CheckpointPool::states_in_piece(2 * s, s) == 1);
    CHECK(CheckpointPool::states_in_piece(step + s - 1, s) == 1);
    CHECK(CheckpointPool::states_in_piece(step + s, s) == 2);
    CHECK(CheckpointPool::states_in_piece(2 * step + s - 1, s) == 2);
    CHECK(CheckpointPool::states_in_piece(2 * step + s, s) == 3);
    // The older inline allocator bypasses the pool for sub-kMinBytes requests.
    CHECK(CheckpointPool::states_in_piece(MiB + 4095, 1000) == 0);
    CHECK(CheckpointPool::states_in_piece(MiB + 4096, 1000) == 0);
}

void test_pin_refusal_and_active_accounting() {
    constexpr size_t MiB = size_t(1) << 20;
    const size_t s = 3 * MiB + 7;  // deliberately larger than the earlier pool's pieces
    const basalt::core::HostPin refused{[](void*, size_t) { return false; }, [](void*) {}};
    const size_t old_locked = CheckpointPool::locked_bytes();
    const size_t before = CheckpointPool::reserved_states(s);
    CHECK(CheckpointBytes::allocator_type::reserve(s, 2, &refused));
    CHECK(CheckpointPool::locked_bytes() == old_locked);
    CHECK(CheckpointPool::reserved_states(s) == before + 2);
    {
        CheckpointBytes a, b;
        a.resize(s);
        b.resize(s);
        CHECK(CheckpointPool::reserved_states(s) == before);
        CHECK(CheckpointPool::locked_bytes() == old_locked);
    }
    CHECK(CheckpointPool::reserved_states(s) == before + 2);
}

void test_live_pool_whole_state_accounting() {
    constexpr size_t MiB = size_t(1) << 20;
    constexpr size_t s = 2 * MiB + 1;
    constexpr size_t step = (s + CheckpointPool::kAlign - 1) / CheckpointPool::kAlign * CheckpointPool::kAlign;

    CHECK(CheckpointPool::reserved_states(s) == 0);

    // 14 blocks of 1 MiB sum to 14 MiB (~6 * s), yet zero can hold an s-byte state.
    CHECK(CheckpointBytes::allocator_type::reserve(MiB, 14));
    CHECK(CheckpointPool::reserved_bytes() == 14 * MiB);
    CHECK(CheckpointPool::reserved_states(s) == 0);

    // A single free piece of 2*s serves only 1 state; taking 2 simultaneously forces 1 fresh unreserved allocation.
    CHECK(CheckpointBytes::allocator_type::reserve(2 * s, 1));
    CHECK(CheckpointPool::reserved_states(s) == 1);
    {
        CheckpointBytes a, b;
        a.resize(s);
        b.resize(s);
        CHECK(CheckpointPool::reserved_states(s) == 0);
    }
    CHECK(CheckpointBytes::allocator_type::release_pooled() == s);
    CHECK(CheckpointPool::reserved_states(s) == 1);

    // A single free piece of round_up(s, 4096) + s serves 2 simultaneous states with zero fresh allocations.
    CHECK(CheckpointBytes::allocator_type::reserve(step + s, 1));
    CHECK(CheckpointPool::reserved_states(s) == 3);
    {
        CheckpointBytes a, b, c;
        a.resize(s);
        b.resize(s);
        c.resize(s);
        CHECK(CheckpointPool::reserved_states(s) == 0);
    }
    CHECK(CheckpointBytes::allocator_type::release_pooled() == 0);
    CHECK(CheckpointPool::reserved_states(s) == 3);

    // Top up to 25 simultaneous whole states of size s: zero fresh allocations across all 25 checkouts.
    constexpr size_t want = 25;
    const size_t have = CheckpointPool::reserved_states(s);
    CHECK(have == 3);
    CHECK(CheckpointBytes::allocator_type::reserve(s, want - have));
    CHECK(CheckpointPool::reserved_states(s) == want);
    {
        std::vector<CheckpointBytes> live(want);
        for (auto& b : live) b.resize(s);
        CHECK(CheckpointPool::reserved_states(s) == 0);
    }
    CHECK(CheckpointBytes::allocator_type::release_pooled() == 0);
    CHECK(CheckpointPool::reserved_states(s) == want);
}

}  // namespace

int main() {
    test_states_in_piece_boundaries();
    test_live_pool_whole_state_accounting();
    test_pin_refusal_and_active_accounting();
    if (g_fail) return 1;
    std::printf("checkpoint_pool_states_test: ok\n");
    return 0;
}
