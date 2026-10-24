// Model-free I/O scheduling diagnostic; no tensor weights decoded or loaded.
#include "common/platform_io.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
using namespace luce::common;
using Clock=std::chrono::steady_clock;
static uint64_t read_bytes(){std::ifstream f("/proc/self/io");std::string k;uint64_t v;while(f>>k>>v)if(k=="read_bytes:")return v;return 0;}
int main(int argc,char**argv){
 if(argc!=3){fprintf(stderr,"usage: screen MODEL_GGUF warm|cold\n");return 2;}
 bool cold=std::string(argv[2])=="cold";assert(cold||std::string(argv[2])=="warm");
 ReadOnlyFile file;std::string error;assert(file.open(argv[1],false,&error));
 int fd=open(argv[1],O_RDONLY);assert(fd>=0);
 size_t bytes=BatchReadScratch::required_bytes(256);void*span=nullptr;assert(!posix_memalign(&span,4096,bytes));
 auto owner=std::shared_ptr<void>(span,free);BatchReadScratch scratch(owner,span,bytes,256);
 constexpr uint64_t offsets[]={4280516608ULL,125816897536ULL},rows[]={384006168ULL,384016682ULL};
 puts("cache,q,trial,order,unique_table0,unique_table1,mode,us,read_bytes_delta,requested_payload_bytes,submitted_page_bytes,byte_identical");
 for(int q:{1,2,3,4,5})for(int trial=0;trial<12;++trial){
  std::array<std::vector<uint64_t>,2> positions;
  std::mt19937 rng(495+q*100+trial);
  for(int t=0;t<2;++t){for(int i=0;i<24*q;++i){uint64_t row=rng()%rows[t];if(i&&i%11==0)row=(positions[t].back()-offsets[t])/264;positions[t].push_back(offsets[t]+row*264);}std::sort(positions[t].begin(),positions[t].end());positions[t].erase(std::unique(positions[t].begin(),positions[t].end()),positions[t].end());}
  size_t count=positions[0].size()+positions[1].size();std::vector<unsigned char>a(count*264),b(a.size()),oracle(a.size());
  std::vector<ReadOnlyFile::ReadRequest> request[2];size_t j=0,page_bytes=0;
  for(int t=0;t<2;++t)for(auto p:positions[t]){assert(p+264<=file.size());assert(pread(fd,oracle.data()+j*264,264,p)==264);for(int mode=0;mode<2;++mode)request[mode].push_back({p,(mode?b:a).data()+j*264,264});page_bytes+=(p%4096+264>4096?8192:4096);++j;}
  for(int order=0;order<2;++order){int mode=(trial+order)%2;
   // Targeted eviction only selected pages; no global cache dropping. Advisory
   // eviction is not called a guaranteed cold cache: /proc/self/io is recorded.
   for(auto&r:request[mode])if(cold){auto begin=r.offset&~uint64_t(4095);auto length=(r.offset%4096+264>4096?8192:4096);assert(!posix_fadvise(fd,begin,length,POSIX_FADV_DONTNEED));}
   if(!cold){for(auto&r:request[mode])assert(pread(fd,r.data,r.size,r.offset)==ssize_t(r.size));}
   const auto before=read_bytes();const auto start=Clock::now();bool ok;
   if(mode)ok=file.read_batch(request[mode].data(),count,256,&scratch);
   else ok=file.read_batch(request[mode].data(),positions[0].size(),256,&scratch)&&file.read_batch(request[mode].data()+positions[0].size(),positions[1].size(),256,&scratch);
   const double us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();const auto delta=read_bytes()-before;
   assert(ok);assert((mode?b:a)==oracle);
   printf("%s,%d,%d,%d,%zu,%zu,%s,%.3f,%llu,%zu,%zu,1\n",cold?"targeted-advisory-cold":"warm",q,trial,order,positions[0].size(),positions[1].size(),mode?"combined":"serial",us,(unsigned long long)delta,count*264,page_bytes);fflush(stdout);
  }
 }
 close(fd);
}
