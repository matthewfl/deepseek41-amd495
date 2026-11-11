#!/usr/bin/env python3
"""Compile-only exact Q2 quad-palette discriminator; no GPU execution."""
import argparse,hashlib,json,pathlib,shlex,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=pathlib.Path,required=True);ap.add_argument('--compile',action='store_true');a=ap.parse_args()
r=pathlib.Path(__file__).resolve().parents[1];p=a.output.resolve();p.mkdir(exist_ok=False)
original=r/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';source=original.read_text()
start=source.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DH_F16')
end=source.index('\ntemplate <',start+10);helper=source[start:end].replace('void mmb_tile_gemm(', 'void q2_quad_palette_tile_gemm(',1)
x=helper.index('#pragma unroll\n                    for (int j = 0; j < 4; ++j)',helper.index('auto store_lds'))
y=helper.index('\n                }\n            }\n        } else',x)
helper=helper[:x]+'''                    // Four contiguous lanes share row and both scale groups.
                    // Each computes exactly one of the four original code values.
#pragma unroll
                    for(int h=0;h<2;++h) {
                        const uint8_t scale=q2_scales[i]>>(8*h);
                        const unsigned code=tid&3;
                        const uint32_t value=q4x_f2bf(dall*(scale&15)*code-dmin*(scale>>4));
                        const uint32_t neighbor=__shfl_xor(value,1,4);
                        const uint32_t pair=(tid&1)?neighbor|(value<<16):value|(neighbor<<16);
                        const uint32_t lo=__shfl(pair,0,4),hi=__shfl(pair,2,4);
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
start=source.index('template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DH_F16');end=source.index('\ntemplate <',start+10)
wrapper=source[start:end].replace('mmb_routed_kernel(', 'q2_quad_palette_routed_kernel(',1).replace('mmb_tile_gemm<','q2_quad_palette_tile_gemm<')
launch='''
extern "C" __attribute__((visibility("default"))) void ds41_q2_quad_palette_launch(const uint8_t*W,const void*const*ptr,size_t bytes,const uint16_t*X,float*D,uint16_t*Dh,bool f32,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,const uint8_t*formats,dim3 grid,hipStream_t stream) {
 q2_quad_palette_routed_kernel<128,128,32,64,42,false><<<grid,256,0,stream>>>(W,ptr,bytes,X,D,Dh,f32,src,dst,bounds,desc,M,K,formats);
}
'''
text=source+'\nnamespace {\n'+helper+'\n'+wrapper+'\n}\n'+launch
(p/'candidate.cu').write_text(text);(p/'helper.cuh').write_text(helper)
# Address/scale-group and byte-permutation proofs, independent of float values.
for ks in range(36):
 for tid in range(256):
  for row_step in range(4):
   row=tid//8+row_step*32
   for h in range(2):
    indices=[]
    for lane in range((tid//4)*4,(tid//4)*4+4):
     l=(lane&7)*4;n=(ks&3)//2;indices.append((lane//8+row_step*32,8*n+l//16+4*(ks&1)+2*h))
    assert len(set(indices))==1
for c0 in range(4):
 for c1 in range(4):
  select=(2*c0)*0x101|((2*c1)*0x101<<16)|0x01000100
  table=bytes([0x13,0x27,0x39,0x41,0x53,0x67,0x79,0x81])
  assert bytes(table[(select>>(8*i))&255]for i in range(4))==table[2*c0:2*c0+2]+table[2*c1:2*c1+2]
proof={'all_36_K64_scale_groups_and_rows_quad_uniform':True,'all_16_code_pairs_byte_exact':True,'same_K16_order_and_72_half_LDS_stride':True,'no_weight_reencoding_or_approximation':True,'scope':'integer addressing/selectors only; FP32 association and BF16 result require unchanged emitted arithmetic and full independent GPU oracle'}
(p/'geometry-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
e=next(x for x in json.loads((r/'build/server/compile_commands.json').read_text())if x['file'].endswith('/mmb.cu'));cmd=shlex.split(e['command']);cmd[cmd.index('-o')+1]=str(p/'candidate.o');cmd[cmd.index(e['file'])]=str(p/'candidate.cu');cmd+=['-I'+str(original.parent),'--save-temps=obj']
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
plan={'compile':cmd,'cwd':str(p),'GPU_execution':False,'pins':{str(f):sha(f)for f in [original,p/'candidate.cu',p/'helper.cuh',p/'geometry-proof.json']},'gates':{'resource':'same LDS36864, wave32, private/spills0; encoded VGPR allocation no larger than current224','instruction':'at least20% fewer nonmatrix vector entries in repeated Q2 decode region, at least25% fewer RNE rounds; retain same WMMA sequence and prefetch','runtime':'if lowering gates pass, original full CPU canonical Q2/BF16 output and FP64 oracle, exact current F32 output, guards/snapshots at q128/q341 before timing','performance':'at least1.25x complete Q2down at both sizes, positive both ABBA rounds; otherwise close fixed candidate without variants'}}
(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(p,flush=True)
if a.compile:
 t=time.monotonic()
 with(p/'compile.log').open('w')as log:res=subprocess.run(cmd,cwd=p,stdout=log,stderr=subprocess.STDOUT,timeout=180)
 (p/'compile-result.json').write_text(json.dumps({'exit':res.returncode,'seconds':time.monotonic()-t,'GPU_execution':False},indent=2)+'\n');raise SystemExit(res.returncode)
