// Captured official n-gram workloads, exact native hasher + registered reader.
#include "deepseek4/deepseek4_engram.h"
#include <nlohmann/json.hpp>
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <memory>
#include <vector>
#include <fcntl.h>
#include <unistd.h>
using namespace luce::common;
using json=nlohmann::json;
static uint64_t read_bytes(){std::ifstream f("/proc/self/io");std::string k;uint64_t v;while(f>>k>>v)if(k=="read_bytes:")return v;return 0;}
int main(int argc,char**argv){
 if(argc!=3)return 2;
 std::ifstream input(argv[1]);json corpus;input>>corpus;auto&m=corpus.at("hash_metadata");
 DeepSeek4EngramHasher hasher;std::string error;
 assert(hasher.init_raw(m.at("layer_ids"),8,4,m.at("pad_id"),m.at("token_map"),m.at("multipliers"),m.at("primes"),m.at("offsets"),m.at("rows"),&error));
 ReadOnlyFile file;assert(file.open(corpus.at("model"),false,&error));
 int fd=open(corpus.at("model").get<std::string>().c_str(),O_RDONLY);assert(fd>=0);
 size_t bytes=BatchReadScratch::required_bytes(256);void*span=nullptr;assert(!posix_memalign(&span,4096,bytes));
 auto owner=std::shared_ptr<void>(span,free);BatchReadScratch scratch(owner,span,bytes,256);
 bool cold=std::string(argv[2])=="cold";assert(cold||std::string(argv[2])=="warm");
 puts("phase,position,stage,cache,order,mode,unique0,unique1,us,read_bytes_delta,byte_identical");
 for(auto&c:corpus.at("cases")){
  DeepSeek4EngramHistory h;for(int j=0;j<3;++j)h.tail[j]=hasher.compress(c.at("history")[j]);
  const auto tokens=c.at("tokens").get<std::vector<int32_t>>();assert(tokens.size()==3);
  std::vector<uint32_t> native(3*48);hasher.hash(h,tokens.data(),nullptr,3,native.data());
  for(int l=0;l<2;++l)for(int t=0;t<3;++t)for(int j=0;j<24;++j)
   assert(native[t*48+l*24+j]==c.at("rows")[l][t][j].get<uint32_t>());
  for(int stage=0;stage<2;++stage){
   std::vector<uint64_t> offsets[2];
   for(int l=0;l<2;++l){
    for(int t=stage?1:0;t<(stage?3:1);++t)for(int j=0;j<24;++j)
     offsets[l].push_back(corpus.at("table_offsets")[l].get<uint64_t>()+uint64_t(native[t*48+l*24+j])*264);
    std::sort(offsets[l].begin(),offsets[l].end());offsets[l].erase(std::unique(offsets[l].begin(),offsets[l].end()),offsets[l].end());
   }
   const size_t n=offsets[0].size()+offsets[1].size();std::vector<unsigned char> out(n*264),oracle(n*264);
   std::vector<ReadOnlyFile::ReadRequest> requests;size_t i=0;
   for(int l=0;l<2;++l)for(auto off:offsets[l]){assert(pread(fd,oracle.data()+i*264,264,off)==264);requests.push_back({off,out.data()+i*264,264});++i;}
   for(int order=0;order<4;++order){
    const int mode=(c.at("position").get<int>()+order)%2;
    for(auto&r:requests){
     if(cold)assert(!posix_fadvise(fd,r.offset&~uint64_t(4095),(r.offset%4096+264>4096?8192:4096),POSIX_FADV_DONTNEED));
     else assert(pread(fd,r.data,r.size,r.offset)==ssize_t(r.size));
    }
    auto before=read_bytes();auto start=std::chrono::steady_clock::now();
    bool ok=mode?file.read_batch(requests.data(),n,256,&scratch):
      file.read_batch(requests.data(),offsets[0].size(),256,&scratch)&&file.read_batch(requests.data()+offsets[0].size(),offsets[1].size(),256,&scratch);
    double us=std::chrono::duration<double,std::micro>(std::chrono::steady_clock::now()-start).count();
    auto delta=read_bytes()-before;assert(ok&&out==oracle);
    printf("%s,%d,%s,%s,%d,%s,%zu,%zu,%.3f,%llu,1\n",c.at("phase").get<std::string>().c_str(),c.at("position").get<int>(),stage?"late":"seed",cold?"targeted-advisory-cold":"warm",order,mode?"combined":"serial",offsets[0].size(),offsets[1].size(),us,(unsigned long long)delta);
   }
  }
 }
 close(fd);fprintf(stderr,"PASS native hasher all rows and raw-byte oracle; scratch_bytes=%zu depth=256\n",bytes);
}
