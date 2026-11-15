#include "common/official_fp4_index.h"
#include "ds41/hash.hpp"
#include <cassert>
#include <chrono>
#include <cstdio>
#include <algorithm>
#include <sys/mman.h>
#include <sys/vfs.h>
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
 // Real multi-page reads exercise the consumed-page hint. Identity and bytes
 // remain unchanged across repeated reads; boundary geometry excludes headers.
 const auto page=uint64_t(sysconf(_SC_PAGESIZE));assert(page>0);
 using ds41_official::detail::consumed_pages;
 assert(consumed_pages(17,65,page).bytes==0);
 auto pages=consumed_pages(page+17,3*page+123,page);
 assert(pages.offset==2*page && pages.bytes==2*page);
 pages=consumed_pages(page,2*page,page);assert(pages.offset==page&&pages.bytes==2*page);
 assert(consumed_pages(UINT64_MAX-2,8,page).bytes==0);
 assert(consumed_pages(0,1,0).bytes==0);
 // /tmp can be tmpfs, where DONTNEED intentionally retains file pages. Use
 // the build filesystem so the production NVMe cache policy is exercised.
 char large_path[]="./ds41-source-cache-XXXXXX";fd=mkstemp(large_path);assert(fd>=0);
 const size_t payload=3*page+123;
 header="{\"test\":{\"dtype\":\"U8\",\"shape\":[1,"+std::to_string(payload)+"],\"data_offsets\":[0,"+std::to_string(payload)+"]}}";
 length=header.size();assert(write(fd,&length,8)==8);assert(write(fd,header.data(),header.size())==ssize_t(header.size()));
 assert(write(fd,data.data(),payload)==ssize_t(payload));assert(fsync(fd)==0);close(fd);
 assert(stat(large_path,&st)==0);r.path=large_path;r.offset=r.data_start=8+header.size();r.bytes=payload;
 r.file_bytes=st.st_size;r.file_mtime_ns=uint64_t(st.st_mtim.tv_sec)*1000000000ull+st.st_mtim.tv_nsec;
 r.file_device=st.st_dev;r.file_inode=st.st_ino;r.shape={1,payload};r.header_sha256=sha256(header.data(),header.size());
 pages=consumed_pages(r.offset,r.bytes,page);assert(pages.bytes>0&&pages.offset>=r.data_start);
 assert(pages.offset%page==0&&pages.bytes%page==0&&pages.offset+pages.bytes<=r.offset+r.bytes);
 assert(pages.offset>=((r.data_start+page-1)/page)*page);
 {ds41_official::OpenRange range(r);std::vector<uint8_t> out(payload);
  for(int repeat=0;repeat<3;++repeat) {
   assert(range.read_into(out.data(),out.size(),ds41::sha256)==sha256(data.data(),payload));
   assert(std::equal(out.begin(),out.end(),data.begin()));range.check();
   int probe=open(large_path,O_RDONLY|O_CLOEXEC);assert(probe>=0);
   struct statfs fs{};assert(fstatfs(probe,&fs)==0);
   if(fs.f_type==0xEF53) { // ext-family NVMe filesystem used by this server
    void *mapping=mmap(nullptr,r.file_bytes,PROT_NONE,MAP_PRIVATE,probe,0);
    assert(mapping!=MAP_FAILED);
    std::vector<unsigned char> resident((r.file_bytes+page-1)/page);
    assert(mincore(mapping,r.file_bytes,resident.data())==0);
    for(uint64_t pos=pages.offset;pos<pages.offset+pages.bytes;pos+=page)
     assert(!(resident[pos/page]&1));
    assert(munmap(mapping,r.file_bytes)==0);
   }
   close(probe);
  }
 }
 struct stat after{};assert(stat(large_path,&after)==0);
 assert(after.st_ino==st.st_ino&&after.st_size==st.st_size&&after.st_mtim.tv_sec==st.st_mtim.tv_sec&&after.st_mtim.tv_nsec==st.st_mtim.tv_nsec);
 fd=open(large_path,O_RDWR|O_CLOEXEC);assert(fd>=0);const char corrupt='!';assert(pwrite(fd,&corrupt,1,8)==1);close(fd);
 bool authentication_rejected=false;try{ds41_official::OpenRange changed(r);}catch(const std::runtime_error&){authentication_rejected=true;}
 assert(authentication_rejected);unlink(large_path);
 if(argc>1)for(int mode=0;mode<2;++mode){std::vector<double> samples;std::string digest;for(int i=0;i<3;++i){auto begin=std::chrono::steady_clock::now();digest=mode?ds41::sha256(data.data(),data.size()):sha256(data.data(),data.size());samples.push_back(std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count());}std::sort(samples.begin(),samples.end());printf("%s bytes=%zu median_ms=%.6f digest=%s\n",mode?"openssl":"scalar",data.size(),samples[1],digest.c_str());}
 puts("PASS official source SHA vectors, padding boundaries, exact repeated reader, consumed-page cache hints and fail-closed authentication/callback");
}
