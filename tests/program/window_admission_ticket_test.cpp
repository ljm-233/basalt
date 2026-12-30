#ifdef NDEBUG
#undef NDEBUG
#endif
#include "basalt/models/qwen4exp/decode/window_admission.hpp"
#include <cassert>
#include <barrier>
#include <cstdio>
#include <thread>
#include <atomic>
#include <stdexcept>
#include <utility>
using G=basalt::core::WindowAdmission;
using K=G::Kind;
int main(){
    int n=0;
    {
        G g;auto gen=*g.open();auto a=g.acquire(gen,K::Submission);
        assert(a&&g.snapshot().submissions==1);
        auto b=std::move(a);assert(!a&&b&&b.generation()==gen);
        auto c=g.acquire(gen,K::FlagWrite);assert(c&&!c.accept());
        c=std::move(b);assert(!b&&c&&g.snapshot().writers==0&&g.snapshot().submissions==1);
        assert(c.accept()&&!c.accept());c.reset();assert(g.close(gen));++n;
    }
    {
        G g;auto gen=*g.open();
        try {auto a=g.acquire(gen,K::Submission);auto b=g.acquire(gen,K::FlagWrite);assert(a&&b);throw std::runtime_error("fault");}catch(const std::runtime_error&){}
        assert(g.snapshot().submissions==0&&g.snapshot().writers==0&&g.close(gen));++n;
    }
    {
        G g;auto gen=*g.open();auto w=g.acquire(gen,K::FlagWrite);auto sub=g.acquire(gen,K::Submission);
        assert(!g.claim_terminal());(void)g.retire();
        assert(!g.claim_terminal()&&!g.acquire(gen,K::FlagWrite));
        w.reset();auto p=g.claim_terminal();assert(p&&g.terminal_status()==G::Terminal::Publishing&&!g.claim_terminal());
        p.complete();assert(g.terminal_status()==G::Terminal::Published&&g.snapshot().submissions==1);
        assert(!sub.accept()&&!g.claim_terminal());sub.reset();assert(g.close(gen));++n;
    }
    {
        G g;auto gen=*g.open();(void)g.retire();
        {auto p=g.claim_terminal();assert(p);}
        assert(g.terminal_status()==G::Terminal::Failed&&!g.claim_terminal()&&g.close(gen));++n;
    }
    for(int i=0;i<64;++i){
        G g;auto gen=*g.open();(void)g.retire();
        std::barrier start(2);std::atomic<int>winners{0};
        auto f=[&]{start.arrive_and_wait();auto p=g.claim_terminal();if(p){++winners;p.complete();}};
        std::thread t(f);f();t.join();assert(winners==1&&g.terminal_status()==G::Terminal::Published&&g.close(gen));++n;
    }
    std::printf("RAII tickets and single terminal owner: %d/%d PASS\n",n,n);
}
