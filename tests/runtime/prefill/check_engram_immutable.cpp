#include "deepseek4/deepseek4_engram.h"
#include <cassert>
#include <cstring>
#include <iostream>
#include <numeric>
#include <sys/mman.h>
using namespace luce::common;
int main(){
 DeepSeek4EngramHasher h;std::vector<int32_t>map(129280);std::iota(map.begin(),map.end(),0);
 const std::vector<uint64_t>primes{11,13,17,19,11,13,17,19},offsets{0,11,24,41,0,11,24,41};std::string error;
 assert(h.init_raw({1,14},2,3,0,std::move(map),{3,5,7,11,13,17},primes,offsets,{60,60},&error));
 int32_t tokens[64];uint8_t dead[64]{};for(int i=0;i<64;++i){tokens[i]=i*17;dead[i]=i%13==0;}
 uint32_t expected[512],actual[512];DeepSeek4EngramHistory a,b;h.hash(a,tokens,dead,64,expected);
 const size_t exact=h.immutable_storage_bytes(),bytes=(exact+4095)&~size_t(4095);void*data=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);assert(data!=MAP_FAILED&&mlock(data,bytes)==0);
 auto owner=std::shared_ptr<void>(data,[bytes](void*p){assert(munmap(p,bytes)==0);});std::weak_ptr<void>weak=owner;
 bool rejected=false;try{h.bind_immutable_storage(owner,data,exact-1);}catch(const std::invalid_argument&){rejected=true;}assert(rejected&&!h.immutable_storage_pinned());
 h.bind_immutable_storage(owner,data,bytes);owner.reset();assert(!weak.expired()&&h.immutable_storage_pinned()&&h.immutable_storage_bytes()==exact);
 h.hash(b,tokens,dead,64,actual);assert(!std::memcmp(expected,actual,sizeof(expected))&&!std::memcmp(&a,&b,sizeof(a)));
 // Image markers are positive IDs outside the text vocabulary. They must
 // break n-grams rather than alias the real text token zero after relocation.
 assert(h.compress(-1)==0&&h.compress(129280)==DeepSeek4EngramHistory::kDead&&h.compress(129279)==129279&&h.layer_index(14)==1&&h.rows(1)==60);
 {auto copy=h;h=DeepSeek4EngramHasher{};assert(!weak.expired());DeepSeek4EngramHistory c;copy.hash(c,tokens,dead,64,actual);assert(!std::memcmp(expected,actual,sizeof(expected)));}
 assert(weak.expired());std::cout<<"PASS immutable tokenmap/constants exact hash/dead/history/copy lifetime bytes="<<exact<<" lockedpagecharge="<<bytes<<"\n";
}
