// Regression: preserve existing checkpoints when an exact pool refuses an ordinary copy. CPU-only.
#include "prompt_parts.hpp"
#include <cstdio>
#include <cstring>
#include <limits>
using C = basalt::core::ConversationCheckpoint;
using Pool = basalt::core::CheckpointBytes::allocator_type;
constexpr size_t R = (1u<<20)+17;
uint64_t room = std::numeric_limits<uint64_t>::max();
uint64_t available(){return room;}
bool pin(void*,size_t n){return n==R;}
void unpin(void*){}
bool unpin_checked(void*){return true;}
const basalt::core::HostPin stub{pin,unpin,unpin_checked};
int main(int argc,char**argv){
 const bool lazy=argc>1&&std::strcmp(argv[1],"lazy")==0;
 if(!Pool::reserve_exact(R,2,&stub,lazy,available))return 10;
 std::vector<C> source(2);source[0].source=C::kRoot;source[0].ids={1};source[1].source=C::kPeriodic;source[1].ids={1,2};
 for(size_t i=0;i<source.size();++i){if(!Pool::resize_checkpoint(source[i].state_a,R))return 11;source[i].state_a.front()=41+i;source[i].state_a.back()=91+i;}
 room=0; bool refused=false;
 try{auto out=basalt::program::serve::share_chain(source);(void)out;}catch(const std::bad_alloc&){refused=true;}
 bool preserved=source.size()==2&&source[0].source==C::kRoot&&source[1].source==C::kPeriodic&&source[0].state_a.front()==41&&source[1].state_a.front()==42&&source[1].state_a.back()==92;
 std::printf("mode=%s refusal=%d source_count=%zu source_preserved=%d overflow_refused=%zu\n",lazy?"lazy":"eager",refused,source.size(),preserved,Pool::exact_accounting().overflow_refused);
 if(!refused||!preserved)return 1;
 room=std::numeric_limits<uint64_t>::max();auto out=basalt::program::serve::share_chain(source);
 if(source.size()!=1||out.size()!=2||out[0].state_a.front()!=41||out[1].state_a.front()!=42||out[1].state_a.back()!=92||out[1].source!=C::kPeriodic)return 2;
 std::puts("retry transfers stride once; normal checkpoint copy retained");return 0;
}
