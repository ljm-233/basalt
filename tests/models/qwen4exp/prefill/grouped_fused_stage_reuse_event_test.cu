#include "models/qwen4exp/prefill/fused_stage_reuse.hpp"
#include <cuda_runtime.h>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <random>
#include <cstdint>
using basalt::prefill::FusedStageReuse;
#define CUDA(x) do { cudaError_t z=(x); if(z!=cudaSuccess){std::fprintf(stderr,"%s:%d %s\n", #x,__LINE__,cudaGetErrorString(z));std::exit(1);} } while(0)
#define NEED(x) do {if(!(x)) {std::fprintf(stderr,"FAIL %s:%d\n",#x,__LINE__);std::exit(2);}} while(0)
constexpr int R=256, PER=85, N=900, MAX_UPLOADS=100000;
struct Batch { int n; int slot[PER]; uint64_t key[PER]; };
__global__ void read_batch(const uint64_t* slots, Batch b, unsigned* errors) {
    int i=threadIdx.x; if(i<b.n && slots[b.slot[i]]!=b.key[i]) atomicAdd(errors,1u);
}
struct EventTest {
    cudaStream_t copy{},compute{}; std::array<cudaEvent_t,R> copied{},used{};
    std::array<bool,R> live{}; uint64_t* slots{}; uint64_t* host{}; unsigned* errors{};
    int next_upload=0; uint64_t hits=0, batches=0; std::mt19937 rng{5060};
    EventTest(){CUDA(cudaStreamCreateWithFlags(&copy,cudaStreamNonBlocking));CUDA(cudaStreamCreateWithFlags(&compute,cudaStreamNonBlocking));CUDA(cudaMalloc(&slots,R*sizeof(uint64_t)));CUDA(cudaMallocHost(&host,MAX_UPLOADS*sizeof(uint64_t)));CUDA(cudaMalloc(&errors,sizeof(unsigned)));CUDA(cudaMemset(errors,0,sizeof(unsigned)));for(int i=0;i<R;i++){CUDA(cudaEventCreateWithFlags(&copied[i],cudaEventDisableTiming));CUDA(cudaEventCreateWithFlags(&used[i],cudaEventDisableTiming));}}
    void drain(){CUDA(cudaStreamSynchronize(copy));CUDA(cudaStreamSynchronize(compute));}
    void reset(){drain();live.fill(false);next_upload=0;}
    void run(int source,bool active,bool reuse,int n=N,int cancel=-1){
      size_t i=0,cons=0;int depth=active?224:R;std::vector<uint64_t> keys(n);for(int j=0;j<n;j++)keys[j]=(uint64_t(source)<<32)|uint64_t(j+1);
      while (cons<size_t(n)){
        bool mi=i<size_t(n)&&i<cons+size_t(depth);size_t end=std::min(size_t(n),cons+PER);bool mc=end<=i;
        NEED(mi||mc);
        if(mi&&(!mc||(rng()&1))){int sl=FusedStageReuse::slot_for(i,R,active);if(live[sl])CUDA(cudaStreamWaitEvent(copy,used[sl],0));bool hit=active&&reuse&&i<32;
            if(!hit){NEED(next_upload<MAX_UPLOADS);host[next_upload]=keys[i];CUDA(cudaMemcpyAsync(slots+sl,host+next_upload,sizeof(uint64_t),cudaMemcpyHostToDevice,copy));++next_upload;}
            else ++hits;
            CUDA(cudaEventRecord(copied[sl],copy));live[sl]=true;++i;
            if(cancel>=0&&i==size_t(cancel)){drain();live.fill(false);return;}
        }else{
            Batch b{};b.n=int(end-cons);for(size_t j=cons;j<end;j++){int k=int(j-cons);b.slot[k]=FusedStageReuse::slot_for(j,R,active);b.key[k]=keys[j];}
            CUDA(cudaStreamWaitEvent(compute,copied[b.slot[b.n-1]],0));read_batch<<<1,128,0,compute>>>(slots,b,errors);CUDA(cudaGetLastError());
            for(int k=0;k<b.n;k++)CUDA(cudaEventRecord(used[b.slot[k]],compute));cons=end;++batches;
        }
      }
      NEED(i==size_t(n));
    }
    ~EventTest(){drain();for(int i=0;i<R;i++){CUDA(cudaEventDestroy(copied[i]));CUDA(cudaEventDestroy(used[i]));}CUDA(cudaStreamDestroy(copy));CUDA(cudaStreamDestroy(compute));CUDA(cudaFree(slots));CUDA(cudaFreeHost(host));CUDA(cudaFree(errors));}
};
int main(){EventTest t;for(int i=1;i<=12;i++){ t.run(i,true,false);t.run(i,true,true);t.run(i,true,true);t.run(i,false,false,143);t.run(i+100,true,false);t.run(i+100,true,true);t.run(i+100,true,true,900,40);t.run(i+200,true,false);t.run(i+200,true,true);t.reset(); } t.drain();unsigned errors;CUDA(cudaMemcpy(&errors,t.errors,sizeof(errors),cudaMemcpyDeviceToHost));std::printf("scenarios=12 batches=%llu skipped=%llu errors=%u\n",(unsigned long long)t.batches,(unsigned long long)t.hits,errors);NEED(errors==0);}
