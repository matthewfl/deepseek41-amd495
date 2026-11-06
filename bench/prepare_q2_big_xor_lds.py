#!/usr/bin/env python3
"""One private compile-only fixed-Q2 XOR control. No GPU execution."""
from pathlib import Path
import json,hashlib,subprocess,fcntl,os,time
root=Path('/home/llm-server/ds41-iq2-selector-integration');cuda=root/'runtime/deps/llama.cpp/ggml/src/ggml-cuda';source=(cuda/'mmb.cu').read_text();out=Path.home()/'.cache/ds41-runs/q2-big-xor-lds-compile-v1';out.mkdir(exist_ok=False);sha=lambda b:hashlib.sha256(b).hexdigest()
a=source.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DH_F16');z=source.index('\ntemplate <int BM, int BN, int WTM, int WTN, int WTYPE>\n__global__',a);helper=source[a:z];orig=helper;helper=helper.replace('void mmb_tile_gemm(', 'void q2_xor_tile_gemm(').replace('MMB_LDS_STRIDE','64')
x=helper.index('#pragma unroll\n                    for (int j = 0; j < 4; ++j)',helper.index('auto store_lds'))
y=helper.index('\n                }\n            }\n        } else',x)
helper=helper[:x]+'''                    uint16_t values[2][4];
#pragma unroll
                    for (int j=0;j<4;++j) {
                        const uint8_t q=q2_q[i]>>(8*j);
#pragma unroll
                        for(int h=0;h<2;++h) {
                            const uint8_t scale=q2_scales[i]>>(8*h);
                            const int shift=4*(weight_ks&1)+2*h;
                            values[h][j]=q4x_f2bf(dall*(scale&0xF)*((q>>shift)&3)-dmin*(scale>>4));
                        }
                    }
                    const uint2 h0=make_uint2(uint32_t(values[0][0])|uint32_t(values[0][1])<<16,uint32_t(values[0][2])|uint32_t(values[0][3])<<16);
                    const uint2 h1=make_uint2(uint32_t(values[1][0])|uint32_t(values[1][1])<<16,uint32_t(values[1][2])|uint32_t(values[1][3])<<16);
                    const bool swap=row&1;
                    const uint2 low=swap?h1:h0, high=swap?h0:h1;
                    const int base=(q2_xor_offset(row,(tid&7)*4)&~32);
                    *reinterpret_cast<uint2*>(As+base)=low;
                    *reinterpret_cast<uint2*>(As+base+32)=high;'''+helper[y:]
old='*(uint4 *)(Bs + (c >> 3) * 64 + (c & 7) * 8) = bst[i]';new='*(uint4 *)(Bs + q2_xor_offset(c >> 3,(c & 7)*8)) = bst[i]';assert old in helper;helper=helper.replace(old,new)
for tile,expr,var in [('As','wm * WTM + i * 16 + r','a[i]'),('Bs','wn * WTN + j * 16 + r','b[j]')]:
 old=f'const uint16_t * p = {tile} + ({expr}) * 64 + kk;\n                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8); {var}'
 new=f'const int row = {expr}; const uint16_t * p = {tile} + q2_xor_offset(row,kk); const uint16_t * p1 = {tile} + q2_xor_offset(row,kk+8);\n                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)p1; {var}'
 assert old in helper,tile;helper=helper.replace(old,new)
# Compile-time fixed contract: unsupported helper paths never instantiate.
needle='constexpr int WAVES_M =';helper=helper.replace(needle,'static_assert(BM==128 && BN==128 && WTM==32 && WTN==64 && WTYPE==42 && !LOW_RESIDUAL);\n    '+needle,1)
wa=source.index('template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DH_F16');we=source.index('\ntemplate <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4',wa);wrapper=source[wa:we];wrapper=wrapper.replace('mmb_routed_kernel(', 'q2_xor_routed_kernel(').replace('mmb_tile_gemm<','q2_xor_tile_gemm<').replace('MMB_LDS_STRIDE','64')
prefix=source[:we];offset='\n__device__ __forceinline__ int q2_xor_offset(int row,int k) {const int mask=((row&1)<<2)|((row>>1)&3);return row*64+(k^(mask<<3));}\n'
launch='''
extern "C" __attribute__((visibility("default"))) void ds41_q2_xor_launch(int arm,const uint8_t*W,const void*const*ptr,size_t bytes,const uint16_t*X,float*D,uint16_t*Dh,bool f32,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,const uint8_t*formats,dim3 grid,hipStream_t stream) {
 if(arm==0)mmb_routed_kernel<128,128,32,64,42,false><<<grid,256,0,stream>>>(W,ptr,bytes,X,D,Dh,f32,src,dst,bounds,desc,M,K,formats);
 else q2_xor_routed_kernel<128,128,32,64,42,false><<<grid,256,0,stream>>>(W,ptr,bytes,X,D,Dh,f32,src,dst,bounds,desc,M,K,formats);
}
'''
s=prefix+offset+helper+'\n'+wrapper+'\n}\n'+launch+'\n#endif\n';(out/'q2-xor.cu').write_text(s);(out/'helper.cuh').write_text(helper);(out/'wrapper.cuh').write_text(wrapper)
commands=json.loads(Path('/home/llm-server/ds41-adaptive-runtime/build/server/compile_commands.json').read_text());entry=next(e for e in commands if e['file'].endswith('/mmb.cu'));import shlex
cmd=entry.get('arguments') or shlex.split(entry['command']);oi=cmd.index('-o');cmd[oi+1]=str(out/'q2-xor.o');cmd[cmd.index('-c')+1]=str(out/'q2-xor.cu');cmd+=['-I'+str(cuda),'-save-temps=obj'];link=[cmd[0],'--offload-arch=gfx1151','-shared',str(out/'q2-xor.o'),'-L/opt/rocm/lib','-lamdhip64','-o',str(out/'libq2-xor.so')]
plan={'compile':cmd,'compile_cwd':entry['directory'],'link':link,'source_sha256':sha(s.encode()),'production_source_sha256':sha(source.encode()),'qualified_baseline_helper_sha256':sha(orig.encode()),'helper_sha256':sha(helper.encode()),'wrapper_sha256':sha(wrapper.encode()),'GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out,flush=True)
# Source preparation only; separate explicit --compile executes the one authorized build.
if '--compile' in __import__('sys').argv:
 with(Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  with(out/'build.log').open('w') as log:
   results=[]
   for name,cwd,c in [('compile',entry['directory'],cmd),('link',str(out),link)]:
    t=time.monotonic();r=subprocess.run(c,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,timeout=300,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));results.append({'phase':name,'returncode':r.returncode,'elapsed_s':time.monotonic()-t});(out/'build-result.json').write_text(json.dumps(results,indent=2)+'\n');assert r.returncode==0
 print('terminal0 no GPU',flush=True)
