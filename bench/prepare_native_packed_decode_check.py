#!/usr/bin/env python3
import pathlib,json,hashlib
p=pathlib.Path.home()/'.cache/ds41-runs/native-packed-bf16-compile-v1';out=p/'qualification'
def helper(path):
 s=path.read_text();a=s.index('__device__ __forceinline__ uint4 mmb_decode_native_fp4_packet');return s[a:s.index('\ntemplate <int BM>',a)]
s='''#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cassert>
static __device__ __forceinline__ uint16_t q4x_f2bf(float f){uint32_t u=__float_as_uint(f);u+=0x7fff+((u>>16)&1);return u>>16;}
'''
s+='namespace baseline {\n'+helper(p/'baseline.cu')+'}\nnamespace candidate {\n'+helper(p/'mmb-native-packed-bf16.cu')+'}\n'
s+='''__global__ void check(uint4 *a,uint4 *b){unsigned i=blockIdx.x*blockDim.x+threadIdx.x;if(i<65536){unsigned pair=i&255,e=i>>8;uint32_t packet=pair*0x01010101u;a[i]=baseline::mmb_decode_native_fp4_packet(packet,e);b[i]=candidate::mmb_decode_native_fp4_packet(packet,e);}}
#define CK(x) assert((x)==hipSuccess)
int main(){uint4 *a,*b;size_t n=65536*sizeof(uint4);CK(hipMalloc(&a,n));CK(hipMalloc(&b,n));check<<<256,256>>>(a,b);CK(hipGetLastError());uint4 *h=new uint4[65536],*g=new uint4[65536];CK(hipMemcpy(h,a,n,hipMemcpyDeviceToHost));CK(hipMemcpy(g,b,n,hipMemcpyDeviceToHost));assert(!memcmp(h,g,n));unsigned checked=0;
constexpr float levels[]={0,.5,1,1.5,2,3,4,6};for(unsigned e=0;e<256;e++)for(unsigned pair=0;pair<256;pair++){uint32_t sb=e==255?0x7fc00000:e?e<<23:0x00400000;float scale;memcpy(&scale,&sb,4);const uint16_t *v=reinterpret_cast<const uint16_t*>(&g[e*256+pair]);for(unsigned j=0;j<8;j++){unsigned c=(pair>>(4*(j&1)))&15;volatile float f=scale*((c&8)?-levels[c&7]:levels[c&7]);uint32_t u;float value=f;memcpy(&u,&value,4);u+=0x7fff+((u>>16)&1);if(e!=255)assert(v[j]==uint16_t(u>>16));checked++;}}
printf("PASS baseline_candidate_allbits=1 CPU_nonNaN_bits=1 words=%u NaN_baseline_identity=1\\n",checked);delete[]h;delete[]g;CK(hipFree(a));CK(hipFree(b));}
'''
f=out/'decode-check.cu';f.write_text(s);plan=json.loads((out/'plan.json').read_text());plan['decode_compile']=['/opt/rocm/bin/hipcc','-O3','--offload-arch=gfx1151',str(f),'-o',str(out/'decode-check')];plan['pins'][str(f)]=hashlib.sha256(f.read_bytes()).hexdigest();(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(f)
