#pragma once
#include <cstddef>
#include <cstdint>
#if defined(__SSE2__)
#include <emmintrin.h>
#endif
// Same reversible mode/bitmap/payload stream as the scalar block64 codec.
template<class Number,class Bytes>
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
 uint8_t packed[64];size_t n=0;
 while(mask){unsigned i=__builtin_ctzll(mask);mask&=mask-1;packed[n++]=p[i];}
 return bytes(packed,n);
}
