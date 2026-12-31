#include "kv_prefill_headroom.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
using basalt::models::qwen4exp::serve::prefill_headroom_target;
int main() {
    auto check=[](bool ok){ if(!ok) std::abort(); };
    // B156 96K: exact observed room/targets; minimum byte costs from the matched native KV geometry.
    // Endpoints alone disprove a trim-without-eviction opportunity. No interpolated byte costs are assumed.
    struct Replay {
        int64_t had, minimum, target, room, min_bytes, target_bytes;
        const char* label;
    };
    const Replay replay[] = {
        {64440, 96220, 100188, 193134592, 232783872, 266338304, "B156 turn 2 prefill"},
        {96480, 96481, 100449, 196608, 2097152, 33554432, "B156 turn 4 decode"},
    };
    for (const auto& r : replay) {
        check(r.room < r.min_bytes && r.min_bytes <= r.target_bytes);
        auto fits = [&](int64_t c) {
            check(c == r.minimum || c == r.target);
            return (c == r.minimum ? r.min_bytes : r.target_bytes) <= r.room;
        };
        const auto chosen = prefill_headroom_target(r.had, r.minimum, r.target, fits);
        if (chosen != r.target) {
            std::fprintf(stderr, "%s: selected %lld, expected original target %lld\n", r.label,
                         (long long) chosen, (long long) r.target);
            return 1;
        }
    }
    unsigned cases=0;
    for (long long had : {0LL,128520LL,300372LL}) for (long long n : {0LL,1LL,4095LL,4096LL,19886LL,20001LL})
        for (long long extra : {0LL,1LL,255LL,256LL,3968LL,4096LL,8192LL})
            for (long long delta : {-8000LL,-1LL,0LL,1LL,255LL,256LL,2000LL,8193LL}) {
                const auto min=had+n, target=min+extra, ceiling=min+delta;
                auto fits=[&](int64_t c){return c<=ceiling;};
                const auto candidate=prefill_headroom_target(had,min,target,fits);
                long long oracle=target;
                if (n>=4096 && extra>0 && fits(min) && !fits(target)) {
                    oracle=min;
                    for(long long c=min+1;c<target;++c) if(c%256==0 && fits(c)) oracle=c;
                }
                check(candidate==oracle);check(candidate>=min && candidate<=target);++cases;
            }
    std::printf("KV prefill headroom %u independent grid cases + 2 B156 replays PASS\n",cases);
}
