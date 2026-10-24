// Diagnostic only: compare identical reusable-ring reads across file policies.
#include "common/platform_io.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
#include <fstream>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
using namespace luce::common;
int main(int argc,char **argv) {
 try {
  if(argc<3||argc>4)throw std::runtime_error("usage: batch-read-registration FILE ROUNDS [warm|cold-buffered|cold-direct]");
  const int rounds=std::stoi(argv[2]);if(rounds<1||rounds>1000)throw std::runtime_error("rounds");
  const std::string mode=argc==4?argv[3]:"warm";
  if(mode!="warm"&&mode!="cold-buffered"&&mode!="cold-direct")throw std::runtime_error("unknown cache mode");
  ReadOnlyFile file;std::string error;if(!file.open(argv[1],mode=="cold-direct",&error))throw std::runtime_error(error);
  ReadOnlyFile reference;if(!reference.open(argv[1],false,&error))throw std::runtime_error(error);
  struct AdviceFd { int value;~AdviceFd(){if(value>=0)::close(value);} } advice{::open(argv[1],O_RDONLY|O_CLOEXEC)};
  if(advice.value<0)throw std::runtime_error("advice descriptor");
  if(file.size()<65536)throw std::runtime_error("file too small");
  const size_t bytes=BatchReadScratch::required_bytes();void *raw=nullptr;
  if(posix_memalign(&raw,4096,bytes))throw std::bad_alloc();
  std::shared_ptr<void> owner(raw,[](void *p){std::free(p);});
  std::memset(raw,0,bytes);if(mlock(raw,bytes))throw std::runtime_error("mlock failed");
  BatchReadScratch scratch(owner,raw,bytes);
  constexpr size_t count=72,row_bytes=264;
  std::vector<unsigned char> actual(count*row_bytes),expected(count*row_bytes);
  ReadOnlyFile::ReadRequest requests[count];
  for(size_t i=0;i<count;++i){
   uint64_t mixed=i+17;mixed^=mixed>>30;mixed*=0xbf58476d1ce4e5b9ULL;mixed^=mixed>>27;mixed*=0x94d049bb133111ebULL;mixed^=mixed>>31;
   const uint64_t offset=mixed%(file.size()-8192);
   requests[i]={offset,actual.data()+i*row_bytes,row_bytes};
   if(!reference.read_at(offset,expected.data()+i*row_bytes,row_bytes))throw std::runtime_error("reference read");
  }
  for(int i=0;i<3;++i)if(!file.read_batch(requests,count,256,&scratch))throw std::runtime_error("warm read");
  std::vector<double> times;times.reserve(rounds);
  auto read_bytes=[](){std::ifstream in("/proc/self/io");std::string key;uint64_t value=0;while(in>>key>>value)if(key=="read_bytes:")return value;throw std::runtime_error("read_bytes unavailable");};
  const auto physical_before=read_bytes();
  for(int i=0;i<rounds;++i){
   if(mode!="warm")for(const auto &r:requests)
    if(posix_fadvise(advice.value,r.offset&~uint64_t(4095),8192,POSIX_FADV_DONTNEED))throw std::runtime_error("range cache advice");
   const auto begin=std::chrono::steady_clock::now();
   if(!file.read_batch(requests,count,256,&scratch))throw std::runtime_error("batch read");
   const auto end=std::chrono::steady_clock::now();
   if(actual!=expected)throw std::runtime_error("payload differs from independent pread");
   times.push_back(std::chrono::duration<double,std::micro>(end-begin).count());
  }
  const auto physical_after=read_bytes();
  std::printf("{\"cache_mode\":\"%s\",\"rounds\":%d,\"requests\":%zu,\"payload_equal\":true,\"read_bytes_delta\":%llu,\"batch_us\":[",mode.c_str(),rounds,count,(unsigned long long)(physical_after-physical_before));
  for(size_t i=0;i<times.size();++i)std::printf("%s%.3f",i?",":"",times[i]);
  std::puts("]}");
 }catch(const std::exception &e){std::fprintf(stderr,"batch read screen: %s\n",e.what());return 1;}
}
