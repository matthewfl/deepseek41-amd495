#include <cstdint>
#include <cstring>
#include <cstdio>
#include <cmath>
static uint32_t bits(float x){uint32_t u;std::memcpy(&u,&x,4);return u;}
static float f32(uint32_t u){float f;std::memcpy(&f,&u,4);return f;}
static uint16_t bf(float f){uint32_t u=bits(f);u+=0x7fff+((u>>16)&1);return u>>16;}
int main(){constexpr float lut[8]={0,.5f,1,1.5f,2,3,4,6};unsigned checked=0,nans=0,overflow=0,negative_zero=0;
for(unsigned code=0;code<16;code++)for(unsigned e=0;e<256;e++){
 unsigned m=code&7;uint32_t u=m>=2?((126+(m>>1))<<23)|((m&1)<<22):m?0x3f000000:0;
 float level=f32(u);if(bits(level)!=bits(lut[m]))return 1;
 float scale=f32(e==255?0x7fc00000:e?e<<23:0x00400000);
 volatile float original=scale*((code&8)?-lut[m]:lut[m]);volatile float candidate=scale*((code&8)?-level:level);
 if(bits(original)!=bits(candidate)||bf(original)!=bf(candidate)){printf("FAIL code%u scale%u %08x %08x\n",code,e,bits(original),bits(candidate));return 2;}
 nans+=std::isnan(original);overflow+=std::isinf(original);negative_zero+=bits(original)==0x80000000;checked++;
}printf("PASS cases%u NaNs%u overflow%u negative_zero%u F32_bits_and_BF16_bits_exact1\n",checked,nans,overflow,negative_zero);}
