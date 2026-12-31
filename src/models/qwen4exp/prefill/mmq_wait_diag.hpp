#pragma once

#include <algorithm>
#include <cstdint>

namespace basalt::prefill::mmq_diag {
using U = unsigned long long;
constexpr U width = 16;
enum Reason : unsigned { unsupported = 1, no_profile = 2, incomplete = 4, inconsistent = 8 };

struct Phase {
    U jobs = 0, misses = 0, ns = 0;
    void add(Phase p) noexcept { jobs += p.jobs; misses += p.misses; ns += p.ns; }
};
struct Times {
    Phase required, future;
    U groups = 0, blocked = 0, pre = 0, worst = 0;
    void add(const Times& x) noexcept {
        required.add(x.required);
        future.add(x.future);
        groups += x.groups;
        blocked += x.blocked;
        pre += x.pre;
        worst = std::max(worst, x.worst);
    }
};
struct Part {
    unsigned reason = 0;
    U layers = 0, rows = 0, streamed = 0, mixed = 0, empty = 0, eligible = 0, fallback = 0;
    U gen = 0, jobs = 0, fallback0 = 0;
    Times times;
    bool complete(U n, U depth, bool window) const noexcept {
        if (window) return layers == 0;
        return depth && layers && layers % depth == 0 && rows == n * depth &&
               layers == streamed + mixed + empty + eligible;
    }
};

// One serial slot_read. Readers never run on the I/O workers.
inline thread_local Part* active = nullptr;
struct Bind {
    Part* prior = active;
    explicit Bind(Part* p) noexcept {
        if (prior) prior->reason |= inconsistent;
        if (p && prior) p->reason |= inconsistent;
        active = p && !p->reason ? p : nullptr;
    }
    Bind(const Bind&) = delete;
    Bind& operator=(const Bind&) = delete;
    ~Bind() { active = prior; }
};

struct Snap { U head, issued, count, ns; };
struct Meter {
    Snap last;
    U limit;
    Times t{};
    U begin = 0, ns0 = 0, old = 0, missed = 0, prefix = 0;
    bool mixed = false, valid = true;

    bool fresh(U expected) const noexcept {
        return limit && limit <= 65535 && (last.head >> 32) == expected &&
               ((last.head >> 16) & 65535) == limit && (last.head & 65535) <= limit && last.issued == 0;
    }
    void staged(int job, int slot, bool file_pinned_ring) noexcept {
        if (job < -1 || slot < -1) valid = false;
        if (job < 0) {
            if (slot >= 0) mixed = true;
            return;
        }
        if (U(job) != prefix || slot < 0) valid = false;
        if (!file_pinned_ring) mixed = true;
        ++prefix;
    }
    void open(U now) noexcept {
        begin = now;
        ns0 = last.ns;
        old = t.future.ns;
        missed = t.future.misses;
    }
    void sample(Snap s, bool middle) noexcept {
        const U claim = s.head & 65535;
        if ((last.head >> 16) != (s.head >> 16) || ((s.head >> 16) & 65535) != limit ||
            claim < (last.head & 65535) || claim < prefix || claim > limit ||
            s.issued != prefix || s.issued < last.issued || s.count < last.count || s.ns < last.ns) {
            valid = false;
            return;
        }
        const Phase d{s.issued - last.issued, s.count - last.count, s.ns - last.ns};
        if (d.misses > d.jobs || (!d.misses && d.ns)) valid = false;
        (middle ? t.required : t.future).add(d);
        last = s;
    }
    void close(U now) noexcept {
        if (now < begin || last.ns - ns0 > now - begin) { valid = false; return; }
        t.pre += now - begin;
        ++t.groups;
        t.blocked += t.future.misses != missed;
        t.worst = std::max(t.worst, t.future.ns - old);
    }
    void accept(Part& p, U entries, U fallbacks) const noexcept {
        if (!valid || prefix != limit || last.issued != limit || t.groups != (entries + width - 1) / width ||
            t.required.jobs + t.future.jobs != limit || fallbacks < p.fallback0 ||
            fallbacks - p.fallback0 > limit) {
            p.reason |= inconsistent;
        } else if (mixed || fallbacks != p.fallback0) {
            p.fallback += fallbacks - p.fallback0;
            ++p.mixed;
        } else {
            ++p.eligible;
            p.times.add(t);
        }
    }
};
}  // namespace basalt::prefill::mmq_diag
