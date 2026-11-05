#define _GNU_SOURCE
#include <sys/mman.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <unistd.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
// Diagnostic-only preload. No allocations, HIP calls, or production counters.
static const size_t sizes[]={48ul<<20,64ul<<20,80ul<<20,112ul<<20};
static _Atomic long maps[4],unmaps[4],locks[4],unlocks[4],live[4],peak[4];
static struct rusage initial;
__attribute__((constructor)) static void begin(void){getrusage(RUSAGE_SELF,&initial);}
static int index_of(size_t bytes){for(int i=0;i<4;++i)if(bytes==sizes[i])return i;return -1;}
void *mmap(void *p,size_t n,int protection,int flags,int fd,off_t offset){
 void *r=(void*)syscall(SYS_mmap,p,n,protection,flags,fd,offset);int i=index_of(n);
 if(r!=MAP_FAILED&&i>=0){atomic_fetch_add(&maps[i],1);long current=atomic_fetch_add(&live[i],1)+1,old=atomic_load(&peak[i]);while(old<current&&!atomic_compare_exchange_weak(&peak[i],&old,current)){} }
 return r;
}
void *mmap64(void *p,size_t n,int protection,int flags,int fd,off64_t offset){return mmap(p,n,protection,flags,fd,(off_t)offset);}
int munmap(void*p,size_t n){int r=(int)syscall(SYS_munmap,p,n);int i=index_of(n);if(!r&&i>=0){atomic_fetch_add(&unmaps[i],1);atomic_fetch_sub(&live[i],1);}return r;}
int mlock(const void*p,size_t n){int r=(int)syscall(SYS_mlock,p,n);int i=index_of(n);if(!r&&i>=0)atomic_fetch_add(&locks[i],1);return r;}
int munlock(const void*p,size_t n){int r=(int)syscall(SYS_munlock,p,n);int i=index_of(n);if(!r&&i>=0)atomic_fetch_add(&unlocks[i],1);return r;}
void ds41_metadata_probe_checkpoint(const char *label){
 struct rusage current;getrusage(RUSAGE_SELF,&current);
 for(int i=0;i<4;++i){char line[384];int n=snprintf(line,sizeof(line),"METADATA_MAPPING label=%s bytes=%zu mmap=%ld munmap=%ld mlock=%ld munlock=%ld live=%ld peak=%ld minor_faults=%ld\n",label,sizes[i],atomic_load(&maps[i]),atomic_load(&unmaps[i]),atomic_load(&locks[i]),atomic_load(&unlocks[i]),atomic_load(&live[i]),atomic_load(&peak[i]),current.ru_minflt-initial.ru_minflt);if(n>0&&(size_t)n<sizeof(line))(void)write(STDERR_FILENO,line,(size_t)n);}
}
__attribute__((destructor)) static void end(void){ds41_metadata_probe_checkpoint("process_exit");}
