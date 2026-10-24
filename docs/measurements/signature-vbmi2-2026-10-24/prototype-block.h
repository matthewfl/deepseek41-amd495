#pragma once
#include <cstddef>
#include <cstdint>
#if defined(__SSE2__)
#include <immintrin.h>
#endif
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
__attribute__((target("avx512vbmi2,avx512bw,avx512vl")))
inline void ggml_eager_compress_bytes(const uint8_t *p,uint8_t *out,uint64_t mask) {
    _mm512_mask_compressstoreu_epi8(out,mask,_mm512_loadu_si512(p));
}
inline bool ggml_eager_compress_supported() {
    static const bool enabled=__builtin_cpu_supports("avx512vbmi2") &&
        __builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl");
    return enabled;
}
#else
inline bool ggml_eager_compress_supported(){return false;}
#endif
// Same reversible mode/bitmap/payload stream as the scalar block64 codec.
template<bool Compress=true,class Number,class Bytes>
bool ggml_eager_signature_block64(const void *data,Number number,Bytes bytes) {
 const auto *p=static_cast<const uint8_t*>(data);uint64_t mask=0;
#if defined(__SSE2__)
 const auto zero=_mm_setzero_si128();
 for(unsigned i=0;i<4;++i) {
  const auto v=_mm_loadu_si128(reinterpret_cast<const __m128i*>(p+i*16));
  mask|=uint64_t(unsigned(~_mm_movemask_epi8(_mm_cmpeq_epi8(v,zero)))&65535u)<<(i*16);
 }
#else
 for(unsigned i=0;i<64;++i)if(p[i])mask|=uint64_t(1)<<i;
#endif
 const size_t count=__builtin_popcountll(mask);
 const size_t prefix=mask?64-__builtin_clzll(mask):0;
 if((prefix==64?2:1)+prefix<=9+count)return number(prefix*2)&&bytes(p,prefix);
 if(!number(1)||!bytes(&mask,sizeof(mask)))return false;
 uint8_t packed[64];
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
 if constexpr(Compress)if(ggml_eager_compress_supported()) {
     ggml_eager_compress_bytes(p,packed,mask);
     return bytes(packed,count);
 }
#endif
 size_t n=0;
 while(mask){unsigned i=__builtin_ctzll(mask);mask&=mask-1;packed[n++]=p[i];}
 return bytes(packed,n);
}
