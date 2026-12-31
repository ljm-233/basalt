#include "models/qwen4exp/prefill/fused_stage_reuse.hpp"
#include <cstdio>
#include <set>
using basalt::prefill::FusedStageReuse;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "FAIL %s:%d\n", #x, __LINE__); return 1; } } while (0)
int main() {
    for (int ring : {1, 32, 64, 192, 224, 256, 384})
        for (size_t k = 0; k < 2048; ++k) CHECK(FusedStageReuse::slot_for(k, ring, false) == (int) (k % ring));
    std::set<int> sticky, normal;
    for (size_t k = 0; k < 32; ++k) sticky.insert(FusedStageReuse::slot_for(k, 256, true));
    CHECK(sticky.size() == 32 && *sticky.begin() == 224 && *sticky.rbegin() == 255);
    for (size_t k = 32; k < 256; ++k) normal.insert(FusedStageReuse::slot_for(k, 256, true));
    CHECK(normal.size() == 224 && *normal.begin() == 0 && *normal.rbegin() == 223);
    for (size_t start = 0; start < 2048; ++start) {
        std::set<int> active;
        for (size_t k = start; k < start + 224; ++k)
            CHECK(active.insert(FusedStageReuse::slot_for(k, 256, true)).second);
    }
    int src{}, other{}, lay{}, geom{}; uint8_t host[32]{}, dev[32]{};
    FusedStageReuse state;
    state.configure(&src, &lay, &geom, 4, 8, 256);
    CHECK(state.scope_matches(&src, &lay, &geom, 4, 8, 256));
    CHECK(!state.scope_matches(&other, &lay, &geom, 4, 8, 256));
    CHECK(!state.scope_matches(&src, &lay, &geom, 4, 9, 256));
    std::array<FusedStageReuse::Key, 32> keys{};
    for (size_t i=0;i<keys.size();++i) {
        keys[i] = {4, (int32_t)i, &host[i], &dev[i], &src, &lay, &geom, 1392640, (int)(224+i)};
        CHECK(!state.matches(i,keys[i]));
    }
    state.commit(keys,31); CHECK(!state.valid);
    state.commit(keys,32); CHECK(state.valid);
    for (size_t i=0;i<keys.size();++i) {
        CHECK(state.matches(i,keys[i])); auto changed=keys[i];
        changed.stage=&dev[(i+1)%32]; CHECK(!state.matches(i,changed));
        changed=keys[i]; ++changed.bytes; CHECK(!state.matches(i,changed));
        changed=keys[i]; changed.source=&other; CHECK(!state.matches(i,changed));
        changed=keys[i]; changed.slot=(changed.slot+1)%256; CHECK(!state.matches(i,changed));
    }
    state.invalidate(); CHECK(!state.matches(0,keys[0]));
    state.configure(&other, &lay, &geom, 4, 8, 256); CHECK(!state.valid);
    std::puts("grouped_fused_stage_reuse_test: native mapping/ownership PASS");
}
