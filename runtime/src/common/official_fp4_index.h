// Originally imported from ds41-adaptive-runtime commit5a2bd6c (native/ds41_official_fp4_index.h).
#pragma once
// Catalog/range contract follows this project's ExpertStore. SHA256 below
// adapted from Lucebox server/src/common/gguf_inspect.cpp, Apache-2.0.
// All file IO belongs on the background worker, never inference owner thread.
#include <nlohmann/json.hpp>
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cerrno>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace ds41_official {
namespace detail {
struct Sha256Ctx {
    uint32_t state[8];
    uint64_t bit_len;
    uint8_t  buf[64];
    size_t   buf_len;
};

inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32 - n));
}

inline void sha256_init(Sha256Ctx & c) {
    c.state[0] = 0x6a09e667u;
    c.state[1] = 0xbb67ae85u;
    c.state[2] = 0x3c6ef372u;
    c.state[3] = 0xa54ff53au;
    c.state[4] = 0x510e527fu;
    c.state[5] = 0x9b05688cu;
    c.state[6] = 0x1f83d9abu;
    c.state[7] = 0x5be0cd19u;
    c.bit_len = 0;
    c.buf_len = 0;
}

inline void sha256_compress(Sha256Ctx & c, const uint8_t * block) {
    static const uint32_t K[64] = {
        0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
        0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
        0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
        0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
        0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
        0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
        0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
        0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u
    };
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i*4+0]) << 24) | (uint32_t(block[i*4+1]) << 16) |
               (uint32_t(block[i*4+2]) << 8 ) |  uint32_t(block[i*4+3]);
    }
    for (int i = 16; i < 64; ++i) {
        uint32_t s0 = rotr32(w[i-15], 7) ^ rotr32(w[i-15], 18) ^ (w[i-15] >> 3);
        uint32_t s1 = rotr32(w[i-2], 17) ^ rotr32(w[i-2], 19) ^ (w[i-2] >> 10);
        w[i] = w[i-16] + s0 + w[i-7] + s1;
    }
    uint32_t a = c.state[0], b = c.state[1], cc = c.state[2], d = c.state[3];
    uint32_t e = c.state[4], f = c.state[5], g = c.state[6], h = c.state[7];
    for (int i = 0; i < 64; ++i) {
        uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        uint32_t ch = (e & f) ^ ((~e) & g);
        uint32_t t1 = h + S1 + ch + K[i] + w[i];
        uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        uint32_t mj = (a & b) ^ (a & cc) ^ (b & cc);
        uint32_t t2 = S0 + mj;
        h = g; g = f; f = e; e = d + t1;
        d = cc; cc = b; b = a; a = t1 + t2;
    }
    c.state[0] += a; c.state[1] += b; c.state[2] += cc; c.state[3] += d;
    c.state[4] += e; c.state[5] += f; c.state[6] += g;  c.state[7] += h;
}

inline void sha256_update(Sha256Ctx & c, const uint8_t * data, size_t len) {
    c.bit_len += uint64_t(len) * 8;
    if (c.buf_len) {
        size_t take = std::min(size_t(64) - c.buf_len, len);
        std::memcpy(c.buf + c.buf_len, data, take);
        c.buf_len += take;
        data += take;
        len  -= take;
        if (c.buf_len == 64) {
            sha256_compress(c, c.buf);
            c.buf_len = 0;
        }
    }
    while (len >= 64) {
        sha256_compress(c, data);
        data += 64;
        len  -= 64;
    }
    if (len) {
        std::memcpy(c.buf, data, len);
        c.buf_len = len;
    }
}

inline std::string sha256_final(Sha256Ctx & c) {
    uint64_t bits = c.bit_len;
    c.buf[c.buf_len++] = 0x80;
    if (c.buf_len > 56) {
        std::memset(c.buf + c.buf_len, 0, 64 - c.buf_len);
        sha256_compress(c, c.buf);
        c.buf_len = 0;
    }
    std::memset(c.buf + c.buf_len, 0, 56 - c.buf_len);
    for (int i = 7; i >= 0; --i) {
        c.buf[56 + i] = uint8_t(bits & 0xff);
        bits >>= 8;
    }
    sha256_compress(c, c.buf);

    static const char * hex = "0123456789abcdef";
    std::string out;
    out.resize(64);
    for (int i = 0; i < 8; ++i) {
        uint32_t v = c.state[i];
        for (int j = 0; j < 4; ++j) {
            uint8_t byte = uint8_t((v >> (24 - j * 8)) & 0xff);
            out[i*8 + j*2 + 0] = hex[byte >> 4];
            out[i*8 + j*2 + 1] = hex[byte & 0x0f];
        }
    }
    return out;
}


inline std::string sha256(const void *data,size_t size) {
 Sha256Ctx c;sha256_init(c);sha256_update(c,static_cast<const uint8_t*>(data),size);return sha256_final(c);
}
inline uint64_t number(const nlohmann::json&j,const char*name) {
 const auto&v=j.at(name);
 if(!v.is_number_integer()||(!v.is_number_unsigned()&&v.get<int64_t>()<0))throw std::runtime_error("negative/noninteger index field");
 return v.get<uint64_t>();
}
struct ConsumedPages { uint64_t offset=0,bytes=0; };
// Only complete pages strictly contained in the payload may be discarded.
// Authentication headers and adjacent expert boundary pages stay untouched.
inline ConsumedPages consumed_pages(uint64_t offset,uint64_t bytes,uint64_t page) {
 if(!page||bytes>UINT64_MAX-offset)return {};
 const auto padding=(page-offset%page)%page;
 if(padding>=bytes)return {};
 const auto begin=offset+padding,end=offset+bytes-(offset+bytes)%page;
 return end>begin?ConsumedPages{begin,end-begin}:ConsumedPages{};
}
inline void cache_advice(int fd,uint64_t offset,uint64_t bytes,int advice,const char *name) noexcept {
 if(offset>uint64_t(INT64_MAX)||bytes>uint64_t(INT64_MAX)-offset)return;
 const int error=::posix_fadvise(fd,off_t(offset),off_t(bytes),advice);
 if(error) {
  // Hints do not participate in source identity, allocation credit or safety.
  // Unsupported filesystems must not turn a usable source into a load failure.
  static std::atomic<unsigned> reported{0};
  auto count=reported.load(std::memory_order_relaxed);
  while(count<4&&!reported.compare_exchange_weak(count,count+1,std::memory_order_relaxed)){}
  if(count<4)std::fprintf(stderr,"[ds41-official-cache] advice=%s ignored error=%d\n",name,error);
 }
}
inline void pread_exact(int fd,void*dst,size_t size,uint64_t offset) {
 if(offset>uint64_t(INT64_MAX)||size>uint64_t(INT64_MAX)-offset)throw std::runtime_error("source offset overflow");
 auto*p=static_cast<uint8_t*>(dst);
 while(size) {ssize_t n=::pread(fd,p,std::min(size,size_t(1<<20)),off_t(offset));
 if(n<0&&errno==EINTR)continue;
 if(n<=0)throw std::runtime_error("bounded expert read failed/truncated");
 p+=n;size-=n;offset+=n;}
}
}
struct PinnedExpertRange {
 std::string path,tensor,dtype,header_sha256;
 uint64_t offset{},bytes{},file_bytes{},file_mtime_ns{},file_device{},file_inode{},data_start{};
 std::array<uint64_t,2>shape{};
};
struct ExpertRanges {int layer{},expert{};std::array<PinnedExpertRange,6>parts;};

class OpenRange {
 PinnedExpertRange r_;int fd_=-1;
public:
 explicit OpenRange(const PinnedExpertRange&r):r_(r) {
  if(!r.bytes||r.bytes>(32ull<<20)||r.data_start>r.offset||r.offset>r.file_bytes||r.bytes>r.file_bytes-r.offset)throw std::runtime_error("invalid expert range bounds");
  fd_=::open(r.path.c_str(),O_RDONLY|O_CLOEXEC|O_NOFOLLOW);
  if(fd_<0)throw std::runtime_error("open official expert shard failed");
  detail::cache_advice(fd_,0,0,POSIX_FADV_RANDOM,"random");
  detail::cache_advice(fd_,r.offset,r.bytes,POSIX_FADV_NOREUSE,"noreuse");
  try {
   check();uint64_t length=0;detail::pread_exact(fd_,&length,8,0);
   if(length<2||length>(64ull<<20)||length+8!=r.data_start)throw std::runtime_error("source header length changed");
   std::vector<uint8_t>header(length);detail::pread_exact(fd_,header.data(),header.size(),8);
   if(detail::sha256(header.data(),header.size())!=r.header_sha256)throw std::runtime_error("source header SHA256 mismatch");
   auto j=nlohmann::json::parse(header.begin(),header.end());const auto&t=j.at(r.tensor);
   if(t.at("dtype")!=r.dtype||t.at("shape")!=nlohmann::json::array({r.shape[0],r.shape[1]})||
      t.at("data_offsets")!=nlohmann::json::array({r.offset-r.data_start,r.offset-r.data_start+r.bytes}))throw std::runtime_error("source header/range mismatch");
   check();
  } catch(...) {::close(fd_);fd_=-1;throw;}
 }
 OpenRange(const OpenRange&)=delete;OpenRange&operator=(const OpenRange&)=delete;
 ~OpenRange(){if(fd_>=0)::close(fd_);}
 void check() const {
  struct stat st{};if(fd_<0||::fstat(fd_,&st)||!S_ISREG(st.st_mode)||st.st_size<0||uint64_t(st.st_size)!=r_.file_bytes||
   uint64_t(st.st_mtim.tv_sec)*1000000000ull+st.st_mtim.tv_nsec!=r_.file_mtime_ns||
   uint64_t(st.st_dev)!=r_.file_device||uint64_t(st.st_ino)!=r_.file_inode)throw std::runtime_error("official source descriptor changed");
 }
 // Destination is caller-admitted pinned storage; no hidden payload allocation.
 // Return hash identifies this loaded immutable component, not a preverified
 // official component hash (catalog contains header, not payload hashes).
 std::string read_into(void*destination,size_t capacity,
                       std::string (*hash)(const void*,size_t)=detail::sha256) {
  if(!hash)throw std::invalid_argument("official source hash function required");
  if(!destination||capacity!=r_.bytes)throw std::runtime_error("exact admitted destination size required");
  check();detail::pread_exact(fd_,destination,r_.bytes,r_.offset);check();
  auto digest=hash(destination,r_.bytes);check();
  const long page=::sysconf(_SC_PAGESIZE);
  if(page>0) {
   const auto consumed=detail::consumed_pages(r_.offset,r_.bytes,uint64_t(page));
   if(consumed.bytes)detail::cache_advice(fd_,consumed.offset,consumed.bytes,POSIX_FADV_DONTNEED,"dontneed");
  }
  return digest;
 }
};

class Index {
 std::map<std::pair<int,int>,ExpertRanges> experts_;
public:
 std::string source_identity,source_root;int dim{},inter{};
 Index(const std::string&path,const std::string&expected_identity,int expected_dim=5120,int expected_inter=2304) {
  auto size=std::filesystem::file_size(path);if(size==0||size>(128ull<<20))throw std::runtime_error("bounded index size required");
  std::ifstream input(path);if(!input)throw std::runtime_error("open official index failed");
  nlohmann::json j;input>>j;
  if(j.at("schema")!="ds41-official-fp4-ranges-v1"||j.at("format")!=4||j.at("payload_read")!=false)throw std::runtime_error("wrong official index schema");
  source_identity=j.at("source_identity").get<std::string>();source_root=j.at("source_root").get<std::string>();
  if(source_identity!=expected_identity||source_identity.size()!=64)throw std::runtime_error("official source identity mismatch");
  if(detail::number(j,"dim")!=uint64_t(expected_dim)||detail::number(j,"inter")!=uint64_t(expected_inter))throw std::runtime_error("official model geometry mismatch");
  dim=expected_dim;inter=expected_inter;
  if(dim<=0||inter<=0||dim%32||inter%32)throw std::runtime_error("official model geometry mismatch");
  const std::array<std::string,6> names={"w1.weight","w3.weight","w2.weight","w1.scale","w3.scale","w2.scale"};
  if(j.at("component_order")!=names||!j.at("experts").is_array()||j.at("experts").size()>15360)throw std::runtime_error("wrong component order/count");
  auto canonical_root=std::filesystem::canonical(source_root).string()+"/";
  for(const auto&e:j.at("experts")) {
   if(e.at("family")!="main"||e.at("format")!=4)throw std::runtime_error("main native FP4 index required");
   auto layer=detail::number(e,"layer"),expert=detail::number(e,"expert");
   if(layer>=40||expert>=384||e.at("parts").size()!=6)throw std::runtime_error("invalid expert IDs/components");
   ExpertRanges out;out.layer=int(layer);out.expert=int(expert);uint64_t total=0;
   for(size_t slot=0;slot<6;++slot) {
    const auto&p=e.at("parts").at(slot);auto&r=out.parts[slot];
    if(detail::number(p,"slot")!=slot)throw std::runtime_error("expert component slot mismatch");
    r.path=p.at("path").get<std::string>();r.tensor=p.at("tensor").get<std::string>();r.dtype=p.at("dtype").get<std::string>();r.header_sha256=p.at("header_sha256").get<std::string>();
    if(std::filesystem::canonical(r.path).string().rfind(canonical_root,0)!=0||r.header_sha256.size()!=64)throw std::runtime_error("expert source escapes root/invalid hash");
    r.offset=detail::number(p,"offset");r.bytes=detail::number(p,"bytes");r.file_bytes=detail::number(p,"file_bytes");r.file_mtime_ns=detail::number(p,"file_mtime_ns");r.file_device=detail::number(p,"file_device");r.file_inode=detail::number(p,"file_inode");r.data_start=detail::number(p,"data_start");
    uint64_t n=(slot%3==2)?dim:inter,k=(slot%3==2)?inter:dim;
    r.shape={n,k/(slot<3?2:32)};
    std::string tensor="layers."+std::to_string(layer)+".ffn.experts."+std::to_string(expert)+"."+names[slot];
    if(r.tensor!=tensor||r.dtype!=(slot<3?"I8":"F8_E8M0")||p.at("shape")!=r.shape||r.bytes!=r.shape[0]*r.shape[1]||r.data_start>r.offset||r.offset>r.file_bytes||r.bytes>r.file_bytes-r.offset)throw std::runtime_error("expert part geometry/bounds mismatch");
    total+=r.bytes;
   }
   if(detail::number(e,"total_bytes")!=total||!experts_.emplace(std::make_pair(out.layer,out.expert),out).second)throw std::runtime_error("duplicate expert/total mismatch");
  }
 }
 const ExpertRanges&lookup(int layer,int expert)const{return experts_.at({layer,expert});}
 size_t size()const{return experts_.size();}
};
}
