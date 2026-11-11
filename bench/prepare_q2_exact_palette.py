#!/usr/bin/env python3
"""Private compile-only exact Q2 palette representation with charged producer."""
import argparse,hashlib,json,pathlib,re,shlex,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=pathlib.Path);ap.add_argument('--compile',action='store_true');a=ap.parse_args();r=pathlib.Path(__file__).resolve().parents[1];p=a.output.resolve();p.mkdir(exist_ok=False)
original=r/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';s=original.read_text();start=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DH_F16');end=s.index('\ntemplate <',start+10);helper=s[start:end].replace('void mmb_tile_gemm(', 'void q2_exact_palette_tile_gemm(',1)
old='q2_packet q2_q{}, q2_dm{}, q2_scales{};';assert old in helper;helper=helper.replace(old,'q2_packet q2_q{}, q2_p0lo{}, q2_p0hi{}, q2_p1lo{}, q2_p1hi{};')
x=helper.index('                uint32_t next_q = 0, next_dm = 0, next_scales = 0;');y=helper.index('\n            }\n        }',x)
helper=helper[:x]+'''                uint32_t q=0,p0lo=0,p0hi=0,p1lo=0,p1hi=0;
                if(row<BM && row<a_rows) {
                    const auto*block=reinterpret_cast<const q2_exact_palette_block*>(Wbase+size_t(row)*wrow_bytes)+ks/4;
                    const int n=(ks&3)/2,l=(tid&7)*4,is=8*n+l/16+4*(ks&1);
                    q=*reinterpret_cast<const uint32_t*>(block->qs+32*n+l);
                    const uint2 a=*reinterpret_cast<const uint2*>(block->values+4*is);
                    const uint2 b=*reinterpret_cast<const uint2*>(block->values+4*(is+2));
                    p0lo=a.x;p0hi=a.y;p1lo=b.x;p1hi=b.y;
                }
                q2_q[i]=q;q2_p0lo[i]=p0lo;q2_p0hi[i]=p0hi;q2_p1lo[i]=p1lo;q2_p1hi[i]=p1hi;'''+helper[y:]
x=helper.index('                    // Materialize the vector component before bitcast:',helper.index('auto store_lds'));y=helper.index('\n                }\n            }\n        } else',x)
helper=helper[:x]+'''#pragma unroll
                    for(int h=0;h<2;++h) {
                        const uint32_t lo=h?q2_p1lo[i]:q2_p0lo[i],hi=h?q2_p1hi[i]:q2_p0hi[i];
                        const int shift=4*(weight_ks&1)+2*h;
                        const uint32_t codes=(q2_q[i]>>shift)&0x03030303u;
                        uint32_t words[2];
#pragma unroll
                        for(int j=0;j<2;++j) {
                            const unsigned c0=(codes>>(16*j))&3,c1=(codes>>(16*j+8))&3;
                            const uint32_t select=(2*c0)*0x101u|((2*c1)*0x101u<<16)|0x01000100u;
                            words[j]=__builtin_amdgcn_perm(hi,lo,select);
                        }
                        *reinterpret_cast<uint2*>(As+row*MMB_LDS_STRIDE+(tid&7)*4+32*h)=make_uint2(words[0],words[1]);
                    }'''+helper[y:]
helper=helper.replace('constexpr int WAVES_M =','static_assert(BM==128 && BN==128 && WTM==32 && WTN==64 && WTYPE==42 && !LOW_RESIDUAL);\n    constexpr int WAVES_M =',1)
ws=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DH_F16');we=s.index('\ntemplate <',ws+10);wrapper=s[ws:we].replace('mmb_routed_kernel(', 'q2_exact_palette_routed_kernel(',1).replace('mmb_tile_gemm<','q2_exact_palette_tile_gemm<').replace('mmb_row_bytes<WTYPE>(K)','size_t(K/256)*sizeof(q2_exact_palette_block)')
extra='''
struct __align__(16) q2_exact_palette_block {uint8_t qs[64];uint16_t values[64];};
static_assert(sizeof(q2_exact_palette_block)==192);
extern "C" __global__ void q2_exact_palette_produce(const block_q2_K*src,q2_exact_palette_block*dst,size_t blocks) {
 const size_t t=size_t(blockIdx.x)*blockDim.x+threadIdx.x,block=t/64;
 if(block>=blocks)return;
 const unsigned entry=t&63,group=entry/4,code=entry&3;
 const auto&b=src[block];const unsigned scale=b.scales[group];
 // Runtime code index preserves the source FMA association even for code0.
 dst[block].values[entry]=q4x_f2bf(float(__low2half(b.dm))*(scale&15)*code-float(__high2half(b.dm))*(scale>>4));
 if(entry<16)reinterpret_cast<uint32_t*>(dst[block].qs)[entry]=reinterpret_cast<const uint32_t*>(b.qs)[entry];
}
'''
# Only the source prefix and the two Q2 instantiations are needed. Avoid the
# production TU's hundreds of unrelated instantiations in this compile gate.
text=s[:we]+extra+helper+'\n'+wrapper+'''\n}
extern "C" void q2_exact_palette_instantiate(int arm,const uint8_t*W,const void*const*ptr,size_t bytes,const uint16_t*X,float*D,uint16_t*Dh,bool f32,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,const uint8_t*formats,dim3 grid,hipStream_t stream) {
 if(arm==0)mmb_routed_kernel<128,128,32,64,42,false><<<grid,256,0,stream>>>(W,ptr,bytes,X,D,Dh,f32,src,dst,bounds,desc,M,K,formats);
 else q2_exact_palette_routed_kernel<128,128,32,64,42,false><<<grid,256,0,stream>>>(W,ptr,bytes,X,D,Dh,f32,src,dst,bounds,desc,M,K,formats);
}
#endif
'''
(p/'candidate.cu').write_text(text);(p/'helper.cuh').write_text(helper)
for ks in range(36):
 for lane in range(8):
  for h in range(2):
   group=8*((ks&3)//2)+lane//4+4*(ks&1)+2*h
   for j in range(4):
    k=(ks*64+lane*4+j+32*h)%256
    assert group==k//16 and 32*((ks&3)//2)+lane*4+j==32*(k//128)+k%32
    assert 4*(ks&1)+2*h==2*((k%128)//32)
e=next(x for x in json.loads((r/'build/server/compile_commands.json').read_text())if x['file'].endswith('/mmb.cu'));cmd=shlex.split(e['command']);cmd[cmd.index('-o')+1]=str(p/'candidate.o');cmd[cmd.index(e['file'])]=str(p/'candidate.cu');cmd+=['-I'+str(original.parent),'--save-temps=obj']
sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();plan={'compile':cmd,'cwd':str(p),'GPU_execution':False,'pins':{str(f):sha(f)for f in [original,p/'candidate.cu',p/'helper.cuh']},'canonical_block_bytes':84,'palette_block_bytes':192,'8expert_input_bytes':8*5120*9*84,'8expert_additional_palette_bytes':8*5120*9*192,'proof':'all36 K64 positions,8 lanes,2 distinctscalegroups,4 output positions match canonical group/code addressing','gates':['No private/spills; shared36864, encodedVGPR<=current224; no shuffle in repeated decoder; no BF16 rounds/FMA in repeated decoder.','Baseline emitted function equals current c382 after only local-label normalization.','Before timing, all palette-derived decoded BF16 weight words, exact full current F32 output, independent full CPU/FP64, guards and immutable checks at q128/q341.','Timing charges raw84->192 conversion, metadata/pointer preparation, and complete consumer each call; no free warm palette or duplicate baseline down.','At least1.25x complete charged operator at both sizes, positive both ABBA rounds; otherwise close fixed representation.','A positive small result is not admission proof; no wholemodel cache or changed expert policy.']}
(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(p,flush=True)
if a.compile:
 t=time.monotonic()
 with(p/'compile.log').open('w')as log:res=subprocess.run(cmd,cwd=p,stdout=log,stderr=subprocess.STDOUT,timeout=120)
 (p/'compile-result.json').write_text(json.dumps({'exit':res.returncode,'seconds':time.monotonic()-t,'GPU_execution':False},indent=2)+'\n');raise SystemExit(res.returncode)
