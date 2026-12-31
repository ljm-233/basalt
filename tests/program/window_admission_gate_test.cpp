#ifdef NDEBUG
#undef NDEBUG
#endif
#include "basalt/models/qwen4exp/decode/window_admission.hpp"
#include <cassert>
#include <barrier>
#include <cstdio>
#include <thread>
using G=basalt::core::WindowAdmission;
using K=G::Kind;
int main(){
    int count=0;
    {
        G g;auto a=*g.open();assert(!g.open());
        assert(g.enter(a,K::Submission)&&g.enter(a,K::FlagWrite));
        assert(!g.close(a)&&!g.enter(a+1,K::Submission));
        assert(g.leave(a,K::FlagWrite));assert(g.accept(a)&&!g.accept(a));
        assert(g.leave(a,K::Submission)&&g.close(a));
        auto b=*g.open();assert(b==a+1&&!g.enter(a,K::Submission)&&!g.accept(a));
        assert(g.close(b));++count;
    }
    {
        G g;auto a=*g.open();assert(g.enter(a,K::Submission)&&g.enter(a,K::FlagWrite));
        auto s=g.retire();assert(s.retired&&s.writers==1&&s.submissions==1);
        assert(!g.enter(a,K::FlagWrite)&&!g.enter(a,K::Submission)&&!g.accept(a));
        assert(g.leave(a,K::FlagWrite)&&g.snapshot().writers==0);
        assert(!g.close(a));assert(g.leave(a,K::Submission)&&g.close(a)&&!g.open());++count;
    }
    {
        G g;auto a=*g.open();
        for(int i=0;i<4095;++i)assert(g.enter(a,K::FlagWrite));
        assert(!g.enter(a,K::FlagWrite)&&g.enter(a,K::Submission));
        auto s=g.retire();assert(s.writers==4095&&s.submissions==1);
        for(int i=0;i<4095;++i)assert(g.leave(a,K::FlagWrite));
        assert(!g.leave(a,K::FlagWrite)&&g.leave(a,K::Submission)&&g.close(a));++count;
    }
    // Two deterministic orderings and simultaneous races, independent threads.
    for(int i=0;i<64;++i){
        G g;auto a=*g.open();assert(g.enter(a,K::Submission));
        std::barrier ready(2),ordered(2);
        bool accepted=false;G::Snapshot retired{};
        std::thread t([&]{ready.arrive_and_wait();if(i%3==0)ordered.arrive_and_wait();
            accepted=g.accept(a);if(i%3==1)ordered.arrive_and_wait();
        });
        ready.arrive_and_wait();if(i%3==1)ordered.arrive_and_wait();
        retired=g.retire();if(i%3==0)ordered.arrive_and_wait();t.join();
        assert(retired.accepted==accepted&&retired.retired&&retired.submissions==1);
        if(i%3==0)assert(!accepted);else if(i%3==1)assert(accepted);
        assert(!g.enter(a,K::Submission)&&g.leave(a,K::Submission)&&g.close(a)&&!g.open());++count;
    }
    for(K kind:{K::Submission,K::FlagWrite})for(int i=0;i<64;++i){
        G g;auto gen=*g.open();
        std::barrier ready(2),ordered(2);
        bool entered=false;G::Snapshot retired{};
        std::thread t([&]{ready.arrive_and_wait();if(i%3==0)ordered.arrive_and_wait();
            entered=g.enter(gen,kind);if(i%3==1)ordered.arrive_and_wait();
        });
        ready.arrive_and_wait();if(i%3==1)ordered.arrive_and_wait();
        retired=g.retire();if(i%3==0)ordered.arrive_and_wait();t.join();
        assert((kind==K::Submission?retired.submissions:retired.writers)==unsigned(entered));
        if(i%3==0)assert(!entered);else if(i%3==1)assert(entered);
        if(entered){assert(!g.close(gen));assert(g.leave(gen,kind));}
        assert(!g.enter(gen,kind)&&g.close(gen)&&!g.open());++count;
    }
    std::printf("actual host admission header: %d/%d PASS\n",count,count);
}
