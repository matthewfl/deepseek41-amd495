#include "deepseek4/deepseek4_engram.h"
#include <cassert>
#include <atomic>
#include <cstdlib>
#include <new>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <sys/mman.h>
#include <unistd.h>
static std::atomic<size_t>tracked_news{0};static bool track_new=false;
void*operator new(size_t bytes){if(track_new)++tracked_news;if(void*p=std::malloc(bytes))return p;throw std::bad_alloc();}
void operator delete(void*p)noexcept{std::free(p);}
void operator delete(void*p,size_t)noexcept{std::free(p);}
using namespace luce::common;
static size_t locked_bytes(){FILE*f=fopen("/proc/self/status","r");assert(f);char line[256];size_t kb=0;while(fgets(line,sizeof(line),f))if(sscanf(line,"VmLck: %zu kB",&kb)==1)break;fclose(f);return kb*1024;}
int main(){
 const size_t before=locked_bytes();
 const size_t bytes=(DeepSeek4EngramReadScratch::required_bytes(64,2,24)+4095)&~size_t(4095);
 void*data=mmap(nullptr,bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);assert(data!=MAP_FAILED&&mlock(data,bytes)==0);
 assert(locked_bytes()==before+bytes);
 auto owner=std::shared_ptr<void>(data,[bytes](void*p){assert(munmap(p,bytes)==0);});
 char path[]="/tmp/ds41-engram-scratch-XXXXXX";const int fd=mkstemp(path);assert(fd>=0);
 uint8_t row[264];for(int r=0;r<100;++r){for(int j=0;j<256;++j)row[j]=uint8_t((r+j)%120);std::memset(row+256,127,8);assert(write(fd,row,sizeof(row))==sizeof(row));}close(fd);
 DeepSeek4EngramTable table;std::string error;assert(table.open(path,0,100,&error));unlink(path);
 try{
   DeepSeek4EngramReadScratch scratch(owner,data,bytes,64,2,24);
   assert(scratch.batch->kernel_mapping_bytes()<=256*1024);
   uint32_t ids[1536];float expected[1536*256],actual[1536*256];
   for(int pass=0;pass<20;++pass){for(size_t i=0;i<1536;++i)ids[i]=uint32_t((i*37+pass*11)%100);
     assert(table.read(ids,1536,expected,1));track_new=true;const bool ok=table.read(ids,1536,actual,1,&scratch);track_new=false;assert(ok&&tracked_news==0);assert(std::memcmp(expected,actual,sizeof(expected))==0);}
   assert(!table.read(ids,1537,actual,1,&scratch)&&errno==E2BIG);
   std::cout<<"PASS reusable admitted Engram batch exact sorted/duplicate rows,20reuses, bounds; pinnedbytes="<<bytes<<" ringmaps="<<scratch.batch->kernel_mapping_bytes()<<"\n";
 }catch(const std::runtime_error&e){std::cerr<<"UNSUPPORTED "<<e.what()<<" errno="<<errno<<"\n";return 77;}
 owner.reset();assert(locked_bytes()==before);
}
