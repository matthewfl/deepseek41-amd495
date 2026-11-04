#include "common/fixed_signature_resource.h"
#include "common/pinned_owner_pool.h"
#include <cassert>
#include <cstdio>
#include <vector>
using namespace luce::common;
int main(){
 auto general=PinnedOwnerPool::create();
 void *payload=mmap(nullptr,8u<<20,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);assert(payload!=MAP_FAILED);
 FixedSignatureResource resource(payload,8u<<20);
 // Reproduce general-control fragmentation and verify signatures do not use it.
 std::vector<void*> fragments;for(int i=0;i<12;++i)fragments.push_back(general->resource()->allocate(1u<<20,16));
 for(int i=0;i<12;i+=2){general->resource()->deallocate(fragments[i],1u<<20,16);fragments[i]=nullptr;}
 std::array<std::pmr::vector<unsigned char>,6> signatures{
  std::pmr::vector<unsigned char>(&resource),std::pmr::vector<unsigned char>(&resource),
  std::pmr::vector<unsigned char>(&resource),std::pmr::vector<unsigned char>(&resource),
  std::pmr::vector<unsigned char>(&resource),std::pmr::vector<unsigned char>(&resource)};
 for(int round=0;round<100;++round){const int slot=round%6;
  {std::pmr::vector<unsigned char> empty(&resource);signatures[slot].swap(empty);}
  signatures[slot].resize((900000+(round%4)*10000),uint8_t(round));
  assert(signatures[slot].front()==uint8_t(round));
 }
 for(auto &signature:signatures){std::pmr::vector<unsigned char> empty(&resource);signature.swap(empty);}
 signatures[0].resize(8u<<20,42);assert(signatures[0].back()==42);
 bool denied=false;try{signatures[1].resize(1);}catch(const std::bad_alloc&){denied=true;}assert(denied);
 {std::pmr::vector<unsigned char> empty(&resource);signatures[0].swap(empty);}
 signatures[1].resize(8u<<20,7);assert(signatures[1].back()==7);
 {std::pmr::vector<unsigned char> empty(&resource);signatures[1].swap(empty);}
 for(void *p:fragments)if(p)general->resource()->deallocate(p,1u<<20,16);
 assert(munmap(payload,8u<<20)==0);
 puts("PASS fixed8MiB signature slab: general PMR fragmentation independent, churn/reuse, full-capacity boundary and hard denial");
}
