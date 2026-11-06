#!/usr/bin/env python3
"""Source feasibility probe; ISA mix gate failed, do not treat as production roof."""
from pathlib import Path
import argparse
a=argparse.ArgumentParser();a.add_argument('--output',type=Path,required=True);args=a.parse_args()
p=Path(__file__).resolve().parents[1]
s=(p/'bench/raw_wmma_entropy.cpp').read_text()
s=s.replace('int lane_stride){\n const int t=', 'int lane_stride,int mixed,uint32_t*checks){\n const int t=',1)
s=s.replace(' #pragma unroll 1\n for(int k=0;', ' uint32_t check=0,grid0=uint32_t(input[threadIdx.x%2048]) | 0x192b0808u,grid1=grid0^0x33191122u,signs=uint32_t(input[(threadIdx.x+17)%2048]);\n float scale=0.001953125f;\n #pragma unroll 1\n for(int k=0;',1)
packet='''
 if(mixed){
 // Production-shaped eight-byte decode: byte conversion, sign select, F32 scale,
 // then separately rounded BF16. Runtime register barrier excludes LICM/CSE.
 asm volatile("" : "+v"(grid0),"+v"(grid1),"+v"(signs),"+v"(scale));
 uint32_t packed=0;
 #pragma unroll
 for(int j=0;j<8;j++){
   uint32_t word=j<4?grid0:grid1;
   float x=float((word>>(8*(j&3)))&255u)*scale;
   x*=((signs>>j)&1u)?-1.f:1.f;
   uint32_t bits=__float_as_uint(x);
   uint32_t rounded=(bits+0x7fffu+((bits>>16)&1u))>>16;
   packed^=rounded<<((j&1)*16);
 }
 check+=packed;
 }
'''
for n in (7,15):
 line=f' if constexpr(ACC>{n}) c{n}=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a[({n}+r)%4],b[({n}+r)%4],c{n});'
 assert line in s;s=s.replace(line,line+packet)
s=s.replace(' if(lds_bytes){__syncthreads();',' checks[t]=check;\n if(lds_bytes){__syncthreads();',1)
s=s.replace('static void run(float*out,short*in,bool entropy,double window){','static void run(float*out,short*in,bool arm,double window){\n const bool entropy=true; uint32_t*checks; CK(hipMalloc(&checks,80*256*4));')
s=s.replace('its/4,lds_bytes,lane_stride);','its/4,lds_bytes,lane_stride,int(arm),checks);')
s=s.replace('int(entropy)', 'int(arm)')
s=s.replace(' CK(hipFree(map_device));',' CK(hipFree(map_device));')
s=s.replace(' double ops=double(blocks)', ''' std::vector<uint32_t> observed(blocks*threads); CK(hipMemcpy(observed.data(),checks,observed.size()*4,hipMemcpyDeviceToHost));
 for(int t=0;t<blocks*threads;t++){
 uint32_t g0=uint32_t(h[(t%threads)%2048])|0x192b0808u,g1=g0^0x33191122u,sg=uint32_t(h[((t%threads)+17)%2048]),packed=0;
 for(int j=0;j<8;j++){uint32_t word=j<4?g0:g1;float x=float((word>>(8*(j&3)))&255u)*0.001953125f;x*=((sg>>j)&1u)?-1.f:1.f;uint32_t bits;memcpy(&bits,&x,4);packed^=((bits+0x7fffu+((bits>>16)&1u))>>16)<<((j&1)*16);}
 uint32_t want=arm?packed*uint32_t(its*2):0;if(observed[t]!=want){fprintf(stderr,"checksum mismatch t=%d got=%u want=%u\\n",t,observed[t],want);exit(5);}
 } CK(hipFree(checks)); printf("CHECKSUM arm=%d all_words_pass=1\\n",int(arm));
 double ops=double(blocks)''')
out=args.output;out.mkdir(parents=True,exist_ok=True)
(out/'probe.cpp').write_text(s)
