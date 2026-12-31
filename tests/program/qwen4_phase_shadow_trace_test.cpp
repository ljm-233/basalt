// Host-only receipt bound test. Release checks must not depend on assert.
#include "basalt/models/qwen4exp/phase_shadow_trace.hpp"

#include <cstdio>
#include <string>
#include <vector>

namespace sh = basalt::core::phase_shadow;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %d: %s\n", __LINE__, #x); return 1; } } while (0)

int main(int argc, char** argv) {
    if (argc == 1) {
        CHECK(!sh::enabled());
        sh::RequestScope off(sh::enabled());
        CHECK(sh::current_request_epoch() == 0);
        return 0;
    }
    CHECK(argc == 2);
    CHECK(std::freopen(argv[1], "w+", stderr) != nullptr);
    basalt::core::diagnostics().exp["phase_shadow_trace"] = 1.0;
    CHECK(sh::enabled());
    sh::RequestScope request(sh::enabled());
    int engine = 0, other = 0;
    struct Case {
        uint32_t count, wanted;
        bool nowait, missing, mixed, complete;
        uint32_t ok, fail, unknown, emitted, truncated;
    };
    const Case cases[] = {
        {0,0,false,false,false,true,0,0,0,0,0},
        {1,1,false,false,false,true,1,0,0,1,0},
        {128,128,false,false,true,true,64,64,0,128,0},
        {129,129,false,false,false,false,0,0,129,128,1},
        {256,128,false,false,false,false,0,0,256,128,128},
        {128,128,true,false,false,false,0,0,128,128,0},
        {2,2,false,true,false,false,0,0,2,2,0},
        {7,3,false,false,false,false,0,0,7,7,0},
        {0,2,false,false,false,false,0,0,2,0,0},
    };
    for (const Case& c : cases) {
        sh::plan_begin(&engine, 1, sh::next_decision_id());
        for (uint32_t i = 0; i < c.wanted; ++i)
            sh::plan_add(&engine, i % 40, i % 256, (i+1) % 256, i % 40, i, false, false, false);
        std::vector<uint8_t> status(c.missing ? 0 : c.count, 1);
        if (c.mixed) for (size_t i = 1; i < status.size(); i += 2) status[i] = 0;
        const auto pc = sh::classify_publish(c.nowait, false, status.size(), status.data(), c.count);
        sh::plan_publish_end(&other, pc, status.data(), status.size(), c.count, sh::now());
        CHECK(sh::plan.open && sh::plan.engine == &engine);
        sh::plan_publish_end(&engine, pc, status.data(), status.size(), c.count, sh::now());
        CHECK(!sh::plan.open && sh::plan.engine == nullptr);
    }
    request.finish(1,0,0,0,0,"stop");
    CHECK(std::fflush(stderr) == 0);
    std::rewind(stderr);
    char buf[1024];
    size_t which = 0;
    uint32_t landed = 0, successes = 0, failures = 0, unknowns = 0;
    while (std::fgets(buf, sizeof buf, stderr)) {
        std::string line(buf);
        if (!line.empty() && line.back() == '\n') line.back() = ' ';
        if (line.rfind("phase_shadow landed ", 0) == 0) {
            CHECK(++landed <= sh::kMaxPlanItems);
            successes += line.find(" status=ok ") != std::string::npos;
            failures += line.find(" status=fail ") != std::string::npos;
            unknowns += line.find(" status=unknown ") != std::string::npos;
        }
        if (line.rfind("phase_shadow plan_end ", 0) != 0) continue;
        CHECK(which < sizeof cases / sizeof cases[0]);
        const Case& c = cases[which++];
        const auto field = [&](const char* key, uint32_t n) {
            return line.find(std::string(" ") + key + "=" + std::to_string(n) + " ") != std::string::npos;
        };
        CHECK(field("count", c.count) && field("complete", c.complete));
        CHECK(field("ok", c.ok) && field("fail", c.fail) && field("unknown", c.unknown));
        CHECK(field("landed_emitted", c.emitted) && field("landed_truncated", c.truncated));
        CHECK(landed == c.emitted && successes == c.ok && failures == c.fail);
        CHECK(unknowns == (c.complete ? 0u : c.emitted));
        landed = successes = failures = unknowns = 0;
    }
    CHECK(!std::ferror(stderr) && which == sizeof cases / sizeof cases[0] && landed == 0);
    std::printf("PASS: %zu native publication cases, full accounting and bounded emitted rows\n", which);
    return 0;
}
