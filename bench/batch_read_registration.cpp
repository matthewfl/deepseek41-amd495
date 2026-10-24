// Diagnostic only: compare identical reusable-ring reads across file policies.
#include "common/platform_io.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>
#include <sys/mman.h>
using namespace luce::common;
int main(int argc,char **argv) {
 try {
  if(argc!=3)throw std::runtime_error("usage: batch-read-registration FILE ROUNDS");
  const int rounds=std::stoi(argv[2]);if(rounds<1||rounds>1000)throw std::runtime_error("rounds");
  ReadOnlyFile file;std::string error;if(!file.open(argv[1],false,&error))throw std::runtime_error(error);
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
   const uint64_t offset=((i*104729ULL+17)*264)%(file.size()-8192);
   requests[i]={offset,actual.data()+i*row_bytes,row_bytes};
   if(!file.read_at(offset,expected.data()+i*row_bytes,row_bytes))throw std::runtime_error("reference read");
  }
  for(int i=0;i<3;++i)if(!file.read_batch(requests,count,256,&scratch))throw std::runtime_error("warm read");
  std::vector<double> times;times.reserve(rounds);
  for(int i=0;i<rounds;++i){
   const auto begin=std::chrono::steady_clock::now();
   if(!file.read_batch(requests,count,256,&scratch))throw std::runtime_error("batch read");
   const auto end=std::chrono::steady_clock::now();
   if(actual!=expected)throw std::runtime_error("payload differs from independent pread");
   times.push_back(std::chrono::duration<double,std::micro>(end-begin).count());
  }
  std::printf("{\"rounds\":%d,\"requests\":%zu,\"payload_equal\":true,\"batch_us\":[",rounds,count);
  for(size_t i=0;i<times.size();++i)std::printf("%s%.3f",i?",":"",times[i]);
  std::puts("]}");
 }catch(const std::exception &e){std::fprintf(stderr,"batch read screen: %s\n",e.what());return 1;}
}
