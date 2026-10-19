// Isolated read-only liburing screen. Errors terminate this dedicated probe,
// never return live IO buffers to a serving process. Not a production reader.
#include <liburing.h>
#include <openssl/sha.h>
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>
[[noreturn]] void fatal(const char* reason) {
  std::fprintf(stderr,"uring probe failed: %s\n",reason); std::fflush(stderr);
  std::_Exit(2); // kernel owns teardown; do not free buffers with uncertain IO.
}
std::uint64_t disk_reads() {
  std::ifstream io("/proc/self/io"); std::string key; std::uint64_t value;
  while(io>>key>>value) if(key=="read_bytes:")return value;
  fatal("process IO telemetry unavailable");
}
int main(int argc,char** argv) {
  if(argc!=6&&argc!=7)fatal("file base_offset row_bytes rows_file depth [batch|rolling] required");
  std::string strategy=argc==7?argv[6]:"batch";
  if(strategy!="batch"&&strategy!="rolling")fatal("unknown strategy");
  auto base=std::stoull(argv[2]), width=std::stoull(argv[3]);
  unsigned depth=unsigned(std::stoul(argv[5]));
  if(!width||width>4096||!depth||depth>512)fatal("bounded geometry required");
  std::ifstream source(argv[4],std::ios::binary|std::ios::ate);
  auto size=source.tellg();
  if(size<=0||size%8||size>65536*8)fatal("invalid row list");
  std::vector<std::uint64_t> rows(std::size_t(size)/8);
  source.seekg(0);source.read(reinterpret_cast<char*>(rows.data()),size);
  if(!source)fatal("row list read failed");
  int fd=::open(argv[1],O_RDONLY|O_CLOEXEC);
  struct stat before{},after{};
  if(fd<0||::fstat(fd,&before))fatal("checkpoint open/stat");
  if(before.st_size<0||std::uint64_t(before.st_size)<width||base>std::uint64_t(before.st_size)-width)fatal("source range outside file");
  for(auto row:rows)if(base>std::uint64_t(before.st_size)||row>(std::uint64_t(before.st_size)-base)/width||
                      base+row*width>std::uint64_t(before.st_size)-width)fatal("row outside file");
  std::vector<unsigned char> output(rows.size()*width);
  io_uring ring{};
  if(io_uring_queue_init(depth,&ring,0)<0)fatal("queue init");
  auto io_before=disk_reads();
  auto start=std::chrono::steady_clock::now();
  std::size_t batches=0;
  if(strategy=="rolling") {
    std::size_t next=0,completed=0;
    unsigned inflight=0;
    std::vector<unsigned char> seen(rows.size(),0);
    io_uring_cqe* completions[512];
    while(completed<rows.size()) {
      unsigned added=0;
      while(next<rows.size()&&inflight<depth) {
        auto* sqe=io_uring_get_sqe(&ring);
        if(!sqe)fatal("no rolling submission entry");
        io_uring_prep_read(sqe,fd,output.data()+next*width,unsigned(width),base+rows[next]*width);
        io_uring_sqe_set_data64(sqe,next);
        ++next;++inflight;++added;
      }
      if(added) {
        if(io_uring_submit(&ring)!=int(added))fatal("partial rolling submission");
        ++batches;
      }
      io_uring_cqe* first=nullptr;
      unsigned wait=std::min(inflight,std::max(1u,depth/4));
      if(!wait||io_uring_wait_cqe_nr(&ring,&first,wait)<0)fatal("rolling wait");
      unsigned count=io_uring_peek_batch_cqe(&ring,completions,depth);
      if(!count||count>inflight)fatal("invalid completion count");
      for(unsigned i=0;i<count;++i) {
        auto* cqe=completions[i];
        auto index=io_uring_cqe_get_data64(cqe);
        if(cqe->res!=int(width)||index>=rows.size()||seen[index])fatal("invalid rolling completion");
        seen[index]=1;
      }
      io_uring_cq_advance(&ring,count);
      completed+=count;inflight-=count;
    }
  } else for(std::size_t first=0;first<rows.size();first+=depth) {
    unsigned count=unsigned(std::min<std::size_t>(depth,rows.size()-first));
    for(unsigned i=0;i<count;++i) {
      auto* sqe=io_uring_get_sqe(&ring);
      if(!sqe)fatal("no submission entry");
      io_uring_prep_read(sqe,fd,output.data()+(first+i)*width,unsigned(width),base+rows[first+i]*width);
      io_uring_sqe_set_data64(sqe,first+i);
    }
    int submitted=io_uring_submit_and_wait(&ring,count);
    if(submitted!=int(count))fatal("partial/failed submission; prototype stops safely");
    for(unsigned i=0;i<count;++i) {
      io_uring_cqe* cqe=nullptr;
      if(io_uring_wait_cqe(&ring,&cqe)<0)fatal("completion wait");
      if(cqe->res!=int(width))fatal("short/failed read");
      io_uring_cqe_seen(&ring,cqe);
    }
    ++batches;
  }
  double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
  auto io_delta=disk_reads()-io_before;
  io_uring_queue_exit(&ring);
  if(::fstat(fd,&after)||before.st_size!=after.st_size||before.st_mtim.tv_sec!=after.st_mtim.tv_sec||
      before.st_mtim.tv_nsec!=after.st_mtim.tv_nsec||before.st_ino!=after.st_ino)fatal("source changed");
  ::close(fd);
  unsigned char digest[SHA256_DIGEST_LENGTH];
  auto hash_start=std::chrono::steady_clock::now();
  SHA256(output.data(),output.size(),digest);
  double hash_seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-hash_start).count();
  std::printf("{\"strategy\":\"%s\",\"rows\":%zu,\"row_bytes\":%llu,\"depth\":%u,\"batches\":%zu,\"read_seconds\":%.9f,\"hash_seconds\":%.9f,\"read_bytes\":%llu,\"sha256\":\"",
      strategy.c_str(),rows.size(),static_cast<unsigned long long>(width),depth,batches,seconds,hash_seconds,static_cast<unsigned long long>(io_delta));
  for(auto b:digest)std::printf("%02x",b);
  std::puts("\"}");
}
