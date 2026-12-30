#ifdef NDEBUG
#undef NDEBUG
#endif
// Host-only deterministic contract test for B109 narrow admission wiring.
// No CUDA, no model. Root compiles/runs separately.
#include "basalt/models/qwen4exp/decode/window_admission.hpp"
#include <cassert>
#include <cstdint>

using namespace basalt::core;

int main() {
    WindowAdmission a;
    auto g1 = a.open();
    assert(g1 && *g1 == 1);
    auto w = a.acquire(*g1, WindowAdmission::Kind::FlagWrite);
    assert(w);
    // Retirement must stop new admission, but cannot publish while a FlagWrite is held.
    const auto retired = a.retire();
    assert(retired.retired && retired.writers == 1);
    assert(!a.acquire(*g1, WindowAdmission::Kind::FlagWrite));
    assert(!a.claim_terminal());   // writer still holds the gate
    w.reset();                     // writer exits
    auto terminal = a.claim_terminal();
    assert(terminal);
    // Second terminal claimant never owns publication.
    assert(!a.claim_terminal());
    terminal.complete();
    assert(a.terminal_status() == WindowAdmission::Terminal::Published);
    assert(!a.claim_terminal());

    // Submission ticket blocks the submission phase of external retirement, not terminal publication.
    WindowAdmission b;
    auto g2 = b.open();
    assert(g2 && *g2 == 1);
    auto s = b.acquire(*g2, WindowAdmission::Kind::Submission);
    assert(s);
    const auto r2 = b.retire();
    assert(r2.retired && r2.submissions == 1);
    auto t2 = b.claim_terminal();
    assert(t2);
    t2.complete();
    assert(b.snapshot().submissions == 1);
    s.reset();
    assert(b.snapshot().submissions == 0);
    assert(!b.acquire(*g2, WindowAdmission::Kind::Submission));

    // Generation change: old tickets cannot enter a new generation.
    WindowAdmission c;
    auto g3 = c.open();
    assert(g3 && *g3 == 1);
    assert(c.close(*g3));
    auto g4 = c.open();
    assert(g4 && *g4 == 2);
    assert(!c.acquire(*g3, WindowAdmission::Kind::FlagWrite));
    auto late = c.acquire(*g4, WindowAdmission::Kind::FlagWrite);
    assert(late);
    late.reset();
    assert(c.retire().retired);
    // A late PLE/flag writer cannot obtain a ticket after retirement and must not write.
    uint32_t word = 0;
    auto denied = c.acquire(*g4, WindowAdmission::Kind::FlagWrite);
    assert(!denied);
    if (denied) word = UINT32_MAX;
    assert(word == 0);
    auto t4 = c.claim_terminal();
    assert(t4);
    word = UINT32_MAX;
    t4.complete();
    assert(word == UINT32_MAX && !c.claim_terminal());
    return 0;
}
