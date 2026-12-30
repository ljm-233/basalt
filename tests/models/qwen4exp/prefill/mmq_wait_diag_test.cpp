// Build against the header from an isolated copy with candidate.patch applied.
// Synthetic values are arbitrary clock ticks, never performance measurements.
#include "mmq_wait_diag.hpp"
#include <cstdio>
#include <cstdlib>

namespace d = basalt::prefill::mmq_diag;
using d::U;
static void require(bool ok) { if (!ok) std::abort(); }

static d::Snap snap(U gen, U n, U issued, U count, U ns) {
    return {(gen << 32) | (n << 16) | n, issued, count, ns};
}

// The native walk stages a prefix. The producer may have claimed all jobs already.
static d::Part simulate(unsigned n, unsigned delay, bool holes, int mixed = -1, U fallback = 0) {
    auto resident = [=](unsigned i) { return holes && i % 5 == 2; };
    U jobs = 0;
    for (unsigned i = 0; i < n; ++i) jobs += !resident(i);
    d::Part p{};
    p.gen = 47;
    p.fallback0 = 11;
    auto s = snap(p.gen, jobs, 0, 600, 900);
    d::Meter m{s, jobs};
    require(m.fresh(p.gen));
    unsigned k = 0;
    U clock = 1000;
    for (unsigned j = 0; j < n; ++j) {
        if (!(j % 16)) m.open(clock);
        while (k < n && k <= j + 15) {
            if (resident(k)) {
                m.staged(-1, -1, false);
            } else {
                if (k == delay) { s.ns += 5; ++s.count; clock += 5; }
                m.staged(int(s.issued), int(s.issued % 32), int(k) != mixed);
                ++s.issued;
                clock += 13; // submission outside Ready
            }
            ++k;
        }
        if (!(j % 16)) m.sample(s, true);
        ++clock;
        if (j % 16 == 15 || j + 1 == n) {
            m.sample(s, false);
            m.close(clock);
            clock += 71; // products outside pre
        }
    }
    m.accept(p, n, p.fallback0 + fallback);
    return p;
}

int main() {
    for (unsigned n : {1u, 15u, 16u, 17u, 31u, 32u, 33u, 65u, 255u, 256u}) {
        for (bool holes : {false, true}) for (unsigned k = 0; k < n; ++k) {
            const auto p = simulate(n, k, holes);
            const bool job = !holes || k % 5 != 2;
            const bool future = k >= 16 && k % 16 != 15;
            require(!p.reason && p.eligible == 1 && p.times.groups == (n + 15) / 16);
            require(p.times.future.ns == (job && future ? 5u : 0u));
            require(p.times.required.ns == (job && !future ? 5u : 0u));
            require(p.times.blocked == U(job && future));
        }
    }
    require(simulate(32, 16, false, 31).mixed == 1);
    const auto fallback = simulate(33, 16, false, -1, 1);
    require(fallback.fallback == 1 && fallback.mixed && !fallback.times.groups);
    const auto s = snap(9, 1, 0, 8, 50);
    d::Meter base{s, 1};
    require(!base.fresh(10) && !(d::Meter{s, 0}.fresh(9)));
    for (int i = 0; i < 8; ++i) {
        d::Meter m = base;
        d::Part p;
        auto z = snap(9, 1, 1, 9, 55);
        if (i == 0) z.head ^= U(1) << 32;
        if (i == 1) z.head = U(9) << 32;
        if (i == 2) z.issued = 0;
        if (i == 3) z.count = 10;
        if (i == 4) z.ns = 49;
        if (i == 5) z.count = 8;
        m.open(20);
        m.staged(i == 6 ? 1 : 0, 0, true);
        m.sample(z, true);
        m.sample(z, false);
        m.close(i == 7 ? 21 : 30);
        m.accept(p, 1, 0);
        require(p.reason && !p.eligible && !p.times.groups);
    }
    for (int slot : {0, 32}) { // direct vs ahead, never a file-only group
        d::Meter m = base;
        d::Part p;
        m.open(0);
        m.staged(-1, slot, false);
        m.staged(0, 0, true);
        auto z = snap(9, 1, 1, 8, 50);
        m.sample(z, true);
        m.sample(z, false);
        m.close(1);
        m.accept(p, 2, 0);
        require(p.mixed && !p.eligible);
    }
    d::Part a, b;
    require(a.complete(32, 40, true) && !a.complete(32, 40, false));
    a.layers = 40; a.rows = 40 * 32; a.eligible = 40;
    require(a.complete(32, 40, false) && !a.complete(31, 40, false));
    { d::Bind x(&a);
      require(d::active == &a);
      { d::Bind y(&b); require(!d::active && a.reason && b.reason); }
      require(d::active == &a); }
    require(!d::active);
    b.reason = d::no_profile;
    { d::Bind y(&b); require(!d::active); }
    std::puts("PASS: B114 diagnostic arithmetic and scope only");
}
