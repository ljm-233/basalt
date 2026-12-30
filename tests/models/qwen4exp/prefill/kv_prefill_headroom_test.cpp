#include "kv_prefill_headroom.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
using basalt::models::qwen4exp::serve::prefill_headroom_target;
int main() {
    auto check=[](bool ok){ if(!ok) std::abort(); };
    unsigned cases=0;
    for (long long had : {0LL,128520LL,300372LL}) for (long long n : {0LL,1LL,4095LL,4096LL,19886LL,20001LL})
        for (long long extra : {0LL,1LL,255LL,256LL,3968LL,4096LL,8192LL})
            for (long long delta : {-8000LL,-1LL,0LL,1LL,255LL,256LL,2000LL,8193LL}) {
                const auto min=had+n, target=min+extra, ceiling=min+delta;
                auto fits=[&](int64_t c){return c<=ceiling;};
                const auto candidate=prefill_headroom_target(had,min,target,fits);
                long long oracle=target;
                if (n>=4096 && extra>0 && !fits(target)) {
                    oracle=min;
                    if(fits(min)) for(long long c=min+1;c<target;++c) if(c%256==0 && fits(c)) oracle=c;
                }
                check(candidate==oracle);check(candidate>=min && candidate<=target);++cases;
            }
    std::printf("KV prefill headroom %u independent grid cases PASS\n",cases);
}
