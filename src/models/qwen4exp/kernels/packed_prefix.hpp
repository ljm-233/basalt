#pragma once
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
#include <nmmintrin.h>
#endif
namespace packed {
constexpr int64_t tile=16,pad=4096,native=2304,tile_bytes=tile*native;
inline bool supported(){
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
 return __builtin_cpu_supports("sse4.2");
#else
 return false;
#endif
}
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("sse4.2"))) inline uint32_t crc(const uint8_t* p,size_t n){
 uint64_t c=~0u;
 while(n>=8){uint64_t v;std::memcpy(&v,p,8);c=_mm_crc32_u64(c,v);p+=8;n-=8;}
 while(n--)c=_mm_crc32_u8(uint32_t(c),*p++);
 return ~uint32_t(c);
}
#else
inline uint32_t crc(const uint8_t*,size_t){return 0;} // start rejects these hosts
#endif
inline void clear_padding(uint8_t* h,int64_t n){
 for(int64_t b=0;b<n;++b)std::memset(h+size_t(b)*pad+native,0,pad-native);
}
enum class Result { Miss, Hit, Failed, CanonicalFailed, Stale };
// One owner, serialized by existing wait_async_flush. A whole read batch is validated in place.
class Prefix {
 uint64_t epoch_=0;
 int64_t limit_=0;
 std::vector<int64_t> prefix_;
 std::vector<uint32_t> sums_;
 bool live_=false;
 bool range(int l,int64_t b,int64_t n,size_t bytes,int64_t stride)const{
  return l>=0&&size_t(l)<prefix_.size()&&b>=0&&n>0&&b<=limit_&&n<=limit_-b&&
   b%tile==0&&n%tile==0&&uint64_t(n)<=bytes/uint64_t(stride);
 }
 size_t idx(int l,int64_t b)const{return size_t(l)*(size_t(limit_)/tile)+size_t(b/tile);}
 uint64_t offset(int l,int64_t b)const{return (uint64_t(l)*uint64_t(limit_)+uint64_t(b))*native;}
 public:
 bool start(int layers,int64_t limit,int64_t maximum){
  close(); // caller must first join the shared async future
  if(epoch_==UINT64_MAX||!supported()||layers<=0||layers>40||limit<=0||maximum<limit||limit%tile||
     uint64_t(limit/tile)>((16u<<20)/sizeof(uint32_t))/uint64_t(layers))return false;
  try{prefix_.assign(size_t(layers),0);sums_.resize(size_t(layers)*size_t(limit/tile));}
  catch(...){close();return false;}
  limit_=limit;live_=true;return true;
 }
 void close(){live_=false;prefix_.clear();sums_.clear();limit_=0;if(epoch_!=UINT64_MAX)++epoch_;}
 uint64_t epoch()const{return epoch_;}
 bool live()const{return live_;}
 int64_t prefix(int l)const{return l>=0&&size_t(l)<prefix_.size()?prefix_[size_t(l)]:0;}
 // write returns true only after full aligned I/O. Canonical must already be committed.
 template<class Write> Result append(uint64_t e,int l,int64_t b,int64_t n,uint8_t* h,size_t bytes,
                                      bool canonical_ok,Write&& write){
  if(e!=epoch_)return Result::Stale;
  if(!canonical_ok){live_=false;return Result::CanonicalFailed;}
  if(!live_||b>=limit_)return Result::Miss;
  if(!h||!range(l,b,n,bytes,pad)||b!=prefix_[size_t(l)]){live_=false;return Result::Failed;}
  for(int64_t i=0;i<n;++i)std::memmove(h+size_t(i)*native,h+size_t(i)*pad,native);
  bool ok=false;try{ok=write(offset(l,b),h,size_t(n)*native);}catch(...){}
  if(!ok){live_=false;return Result::Failed;}
  for(int64_t i=0;i<n;i+=tile)sums_[idx(l,b+i)]=crc(h+size_t(i)*native,tile_bytes);
  prefix_[size_t(l)]=b+n;
  return Result::Hit;
 }
 // read writes entire packed batch into same mapped buffer. Caller never uses it unless Hit.
 template<class Read> Result read(uint64_t e,int l,int64_t b,int64_t n,uint8_t* h,size_t bytes,Read&& read){
  if(e!=epoch_)return Result::Stale;
  if(!live_||!h||!range(l,b,n,bytes,native)||b+n>prefix_[size_t(l)])return Result::Miss;
  bool ok=false;try{ok=read(offset(l,b),h,size_t(n)*native);}catch(...){}
  if(ok)for(int64_t i=0;i<n;i+=tile)if(crc(h+size_t(i)*native,tile_bytes)!=sums_[idx(l,b+i)]){ok=false;break;}
  if(!ok){live_=false;return Result::Failed;}
  return Result::Hit;
 }
};
}
