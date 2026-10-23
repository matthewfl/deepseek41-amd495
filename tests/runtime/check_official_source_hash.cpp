#include "common/official_fp4_index.h"
#include "ds41/expert_store.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <algorithm>
using ds41_official::detail::sha256;
static std::string rejected_hash(const void*,size_t){throw std::runtime_error("hash failure");}
int main(int argc,char**){
 assert(ds41::sha256("",0)=="e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
 assert(ds41::sha256("abc",3)=="ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
 std::string million(1000000,'a');assert(ds41::sha256(million.data(),million.size())=="cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0");
 std::vector<uint8_t> data(18800640);for(size_t i=0;i<data.size();++i)data[i]=uint8_t((i*131+i/127)%256);
 for(size_t n:{size_t(0),size_t(1),size_t(3),size_t(55),size_t(56),size_t(63),size_t(64),size_t(65),size_t(127),size_t(128),size_t(129),size_t(4096),data.size()})
  assert(sha256(data.data(),n)==ds41::sha256(data.data(),n));
 // Exercise the real range reader, preserving descriptor/header checks and
 // propagating a supplied digest failure rather than returning an identity.
 char path[]="/tmp/ds41-source-hash-XXXXXX";int fd=mkstemp(path);assert(fd>=0);
 std::string header=R"({"test":{"dtype":"U8","shape":[1,65],"data_offsets":[0,65]}})";
 uint64_t length=header.size();assert(write(fd,&length,8)==8);assert(write(fd,header.data(),header.size())==ssize_t(header.size()));assert(write(fd,data.data(),65)==65);close(fd);
 struct stat st{};assert(stat(path,&st)==0);ds41_official::PinnedExpertRange r;
 r.path=path;r.tensor="test";r.dtype="U8";r.header_sha256=sha256(header.data(),header.size());r.offset=r.data_start=8+header.size();r.bytes=65;r.file_bytes=st.st_size;r.file_mtime_ns=uint64_t(st.st_mtim.tv_sec)*1000000000ull+st.st_mtim.tv_nsec;r.file_device=st.st_dev;r.file_inode=st.st_ino;r.shape={1,65};
 {ds41_official::OpenRange range(r);std::array<uint8_t,65> out;assert(range.read_into(out.data(),out.size(),ds41::sha256)==sha256(data.data(),65));assert(std::equal(out.begin(),out.end(),data.begin()));
 bool rejected=false;try{range.read_into(out.data(),out.size(),rejected_hash);}catch(const std::runtime_error&){rejected=true;}assert(rejected);
 rejected=false;try{range.read_into(out.data(),out.size(),nullptr);}catch(const std::invalid_argument&){rejected=true;}assert(rejected);}
 unlink(path);
 if(argc>1)for(int mode=0;mode<2;++mode){std::vector<double> samples;std::string digest;for(int i=0;i<3;++i){auto begin=std::chrono::steady_clock::now();digest=mode?ds41::sha256(data.data(),data.size()):sha256(data.data(),data.size());samples.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count());}std::sort(samples.begin(),samples.end());printf("%s bytes=%zu median_ms=%.6f digest=%s\n",mode?"openssl":"scalar",data.size(),samples[1],digest.c_str());}
 puts("PASS official source SHA vectors, padding boundaries, exact reader and fail-closed callback");
}
