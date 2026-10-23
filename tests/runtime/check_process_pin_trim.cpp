// CPU-only observation of glibc trim under global pinning; never unlock heap.
#include "common/process_memory_pin.h"
#include "common/host_heap.h"
#include <cassert>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
static long rss(){std::ifstream f("/proc/self/status");std::string s;while(std::getline(f,s))if(s.rfind("VmRSS:",0)==0)return std::stol(s.substr(6));return -1;}
int main(int argc,char **){
#if defined(__GLIBC__)
 const bool pinned=argc>1;if(pinned)luce::common::pin_process_memory();
 assert(mallopt(M_MMAP_THRESHOLD,64u<<20));assert(mallopt(M_TRIM_THRESHOLD,-1));
 constexpr size_t count=256,bytes=64u<<10;std::vector<void*> blocks;
 const long start=rss();
 for(size_t i=0;i<count;++i){void *p=malloc(bytes);assert(p);memset(p,0x5a,bytes);blocks.push_back(p);}
 const long full=rss();
 // Keep both end owners live so this trim can only discard interior free pages.
 for(size_t i=1;i<count-1;++i)free(blocks[i]);
 const bool trimmed=luce::common::release_unused_host_heap();const long interior=rss();
 assert(((unsigned char*)blocks.front())[0]==0x5a&&((unsigned char*)blocks.back())[bytes-1]==0x5a);
 free(blocks.front());free(blocks.back());const bool final=luce::common::release_unused_host_heap();
 printf("pin=%d start_kB=%ld full_kB=%ld interior_trim_return=%d interior_kB=%ld final_trim_return=%d final_kB=%ld\n",pinned,start,full,trimmed,interior,final,rss());
#endif
}
