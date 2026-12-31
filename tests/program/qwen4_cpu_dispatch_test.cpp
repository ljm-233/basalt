// CPU-only receipt arithmetic; Release checks must not depend on assert.
#include "solo_dispatch_profile.hpp"

#include <cstdio>
#include <limits>
using basalt::models::qwen4exp::serve::SoloDispatchProfile;

#define CHECK(x) do { if (!(x)) { std::printf("FAIL %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main() {
    using S = SoloDispatchProfile::Snapshot;
    SoloDispatchProfile p;
    CHECK(!p.enabled && p.windows == 0);
    p.enabled = true;
    p.add(S{{100,20,30,60,220},400},S{{101,22,33,64,231},440});
    CHECK(p.sum.ms[0] == 1 && p.sum.ms[4] == 11 && p.sum.calls == 40 && p.windows == 1);
    p.add(S{{501,22,33,64,231},440},S{{502,23,37,74,247},480});
    CHECK(p.sum.ms[0] == 2 && p.sum.ms[1] == 3 && p.sum.ms[2] == 7 && p.sum.ms[3] == 14 && p.sum.ms[4] == 27);
    p.add(S{{0,2,0,0,0},10},S{{1,1,1,1,1},20});
    p.add(S{{0,0,0,0,0},40},S{{1,1,1,1,1},20});
    p.add(S{},S{{1,1,1,std::numeric_limits<double>::infinity(),1},20});
    CHECK(p.invalid == 3 && p.windows == 2 && p.sum.calls == 80 && p.sum.ms[0] == 2);
    p.add(S{},S{});
    CHECK(p.windows == 3 && p.sum.calls == 80);
    p.clear();
    CHECK(p.enabled && p.invalid == 0 && p.windows == 0 && p.sum.calls == 0 && p.sum.ms[4] == 0);
    return 0;
}
