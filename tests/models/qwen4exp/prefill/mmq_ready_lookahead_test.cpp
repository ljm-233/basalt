#include "mmq_ready_lookahead.hpp"
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace basalt::prefill;
static void require(bool ok) { if (!ok) std::abort(); }
constexpr size_t group = 16, slots = 32;
using Walk = std::vector<size_t>;

// Independent slot-use oracle: release only on a group's final compute submission.
static Walk walk(size_t n, unsigned mask, unsigned delay, bool candidate, bool all_ready, Walk* frontiers = nullptr, bool required_first = false) {
    std::vector<int> slot(n, -1);
    std::array<int, slots> owner;
    owner.fill(-1);
    size_t staged = 0, next = 0;
    Walk issue_order;
    auto resident = [&](size_t i) { return (i * 13 + mask) % 7 < mask % 7; };
    for (size_t j = 0; j < n; ++j) {
        while (staged < n && staged <= j + slots - group - 1) {
            const int state = all_ready || resident(staged) || (staged + delay) % 5 == 0
                ? kStagerReadyReady : ((staged + delay) % 2 ? kStagerReadyWaiter : kStagerReadyUnready);
            if (candidate && mmq_ahead_future(j, staged, group) && !mmq_ahead_admit_future(required_first, state)) break;
            if (candidate && required_first) require(staged / group == j / group);
            if (!resident(staged)) {
                const size_t s = next++ % slots;
                require(owner[s] == -1);
                owner[s] = (int) staged;
                slot[staged] = (int) s;
                issue_order.push_back(staged);
            }
            ++staged;
        }
        require(staged > j);
        if (!resident(j)) require(slot[j] >= 0 && owner[(size_t) slot[j]] == (int) j);
        if ((j + 1) % group == 0 || j + 1 == n) {
            if (frontiers) frontiers->push_back(staged);
            for (size_t k = j / group * group; k <= j; ++k)
                if (slot[k] >= 0) { require(owner[(size_t) slot[k]] == (int) k); owner[(size_t) slot[k]] = -1; }
        }
    }
    require(staged == n);
    for (int v : owner) require(v == -1);
    return issue_order;
}

int main() {
    require(!mmq_ahead_future(0, 15, group) && mmq_ahead_future(0, 16, group));
    require(mmq_ahead_future(15, 16, group) && !mmq_ahead_future(16, 31, group));
    require(mmq_ahead_future(16, 32, group));
    require(mmq_ahead_ready(kStagerReadyReady));
    require(!mmq_ahead_ready(kStagerReadyUnready) && !mmq_ahead_ready(kStagerReadyWaiter));
    const int32_t mapped[] = {-1, 32, -1, 63};
    require(mmq_ahead_mapping_clear(false, nullptr, 0, 99));
    require(mmq_ahead_mapping_clear(false, mapped, 4, 1));
    require(mmq_ahead_mapping_clear(true, mapped, 4, 0));
    require(!mmq_ahead_mapping_clear(true, mapped, 4, 1));
    require(mmq_ahead_mapping_clear(true, mapped, 4, 2));
    require(!mmq_ahead_mapping_clear(true, mapped, 4, 3));
    require(!mmq_ahead_mapping_clear(true, mapped, 4, 4));
    require(!mmq_ahead_mapping_clear(true, nullptr, 4, 0));
    require(mmq_ahead_admit_future(false, kStagerReadyReady));
    require(!mmq_ahead_admit_future(true, kStagerReadyReady));
    require(!mmq_ahead_admit_future(false, kStagerReadyUnready));
    require(!mmq_ahead_admit_future(true, kStagerReadyWaiter));
    Walk original, limited, ready_original, ready_limited, priority;
    require(walk(40, 0, 0, false, false, &original) == walk(40, 0, 0, true, false, &limited));
    require(original.front() == 31 && limited.front() == 16);
    require(walk(40, 0, 0, false, true, &ready_original) == walk(40, 0, 0, true, true, &ready_limited));
    require(ready_original == ready_limited);
    require(walk(40, 0, 0, false, true) == walk(40, 0, 0, true, true, &priority, true));
    require(priority == Walk({16, 32, 40}));
    unsigned cases = 0;
    for (size_t n = 0; n <= 256; ++n)
        for (unsigned mask = 0; mask < 7; ++mask)
            for (unsigned delay = 0; delay < 10; ++delay) {
                require(walk(n, mask, delay, false, false) == walk(n, mask, delay, true, false));
                require(walk(n, mask, delay, false, true) == walk(n, mask, delay, true, true));
                require(walk(n, mask, delay, false, false) == walk(n, mask, delay, true, false, nullptr, true));
                require(walk(n, mask, delay, false, true) == walk(n, mask, delay, true, true, nullptr, true));
                cases += 4;
            }
    std::printf("ready-only lookahead: %u order and slot cases PASS\n", cases);
}
