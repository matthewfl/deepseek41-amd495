// CPU-only Linux contract test. Does not enable process pinning in the server.
#include "common/process_memory_pin.h"
#include "common/gguf_mmap.h"
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#include <fcntl.h>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>
static size_t resident(void *p,size_t n){std::vector<unsigned char> v(n/4096);assert(mincore(p,n,v.data())==0);size_t count=0;for(auto c:v)count+=bool(c&1);return count;}
static bool mapping_locked(void *address){std::ifstream f("/proc/self/smaps");std::string line;bool selected=false;uintptr_t a=(uintptr_t)address;while(std::getline(f,line)){unsigned long begin=0,end=0;if(std::sscanf(line.c_str(),"%lx-%lx",&begin,&end)==2)selected=begin<=a&&a<end;if(selected&&line.rfind("VmFlags:",0)==0)return line.find(" lo ")!=std::string::npos;}assert(false);return false;}
static long status(const char *key){std::ifstream f("/proc/self/status");std::string s;while(std::getline(f,s))if(s.rfind(key,0)==0)return std::stol(s.substr(std::strlen(key)));return -1;}
int main(){
 assert(sysconf(_SC_PAGESIZE)==4096);rlimit limit{};assert(getrlimit(RLIMIT_MEMLOCK,&limit)==0);assert(limit.rlim_cur==RLIM_INFINITY);
 const size_t n=64u<<20,va=size_t(1)<<30;
 auto *before=(char*)mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);assert(before!=MAP_FAILED);assert(madvise(before,n,MADV_NOHUGEPAGE)==0);before[0]=7;
 auto *reserved=mmap(nullptr,va,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);assert(reserved!=MAP_FAILED);
 const long rss=status("VmRSS:");assert(resident(before,n)==1);
 luce::common::pin_process_memory();
 assert(resident(before,n)==1);assert(resident(reserved,va)==0);
 auto *future=(char*)mmap(nullptr,n,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);assert(future!=MAP_FAILED);assert(madvise(future,n,MADV_NOHUGEPAGE)==0);assert(resident(future,n)==0);future[0]=11;assert(resident(future,n)==1);
 char path[]="/tmp/ds41-pin-XXXXXX";int fd=mkstemp(path);assert(fd>=0);assert(ftruncate(fd,n)==0);
 auto *file=(char*)mmap(nullptr,n,PROT_READ,MAP_PRIVATE,fd,0);assert(file!=MAP_FAILED);assert(resident(file,n)==0);
 assert(mapping_locked(file));assert(luce::common::exclude_fresh_source_mapping_from_pin(file,n));assert(!mapping_locked(file));
 volatile char value=file[0];assert(value==0);assert(!mapping_locked(file));assert(mapping_locked(future));
 // An explicitly retained embedding span may be pinned after source exclusion.
 assert(mlock(file,4096)==0);assert(mapping_locked(file));assert(munlock(file,4096)==0);
 {luce::common::GgufMmap mapped;std::string error;assert(mapped.open(path,error));
  assert(!mapping_locked(const_cast<void*>(mapped.data())));volatile char v=((const char*)mapped.data())[0];assert(v==0);}
 unlink(path);
 // Explicit owner retirement still overrides the global future-lock default.
 assert(munlock(future,n)==0);assert(madvise(future,n,MADV_DONTNEED)==0);assert(resident(future,n)==0);
 const long after=status("VmRSS:"),locked=status("VmLck:");assert(after-rss<16384);assert(status("VmSwap:")==0);
 printf("ONFAULT CPU PASS RSSbefore_kB=%ld RSSafter_kB=%ld VmLck_kB=%ld untouchedVA_bytes=%zu explicit_munlock_reclaims=1 file_touch_requires_admission=1\n",rss,after,locked,va);
 assert(munmap(file,n)==0);close(fd);assert(munmap(future,n)==0);assert(munmap(reserved,va)==0);assert(munmap(before,n)==0);assert(munlockall()==0);
}
