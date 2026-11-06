#!/usr/bin/env python3
"""Private same-kernel weight-only attribution. Never runs a GPU program."""
import argparse, fcntl, hashlib, json, os, shlex, shutil, subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--compile',action='store_true');a=p.parse_args()
root=Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);build=a.build.resolve()
entry=next(x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'))
original=root/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';text=original.read_text()
start=text.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,');end=text.index('\ntemplate <',start+10)
helper=text[start:end].replace('void mmb_tile_gemm_glu(', 'void weight_reuse_tile_gemm_glu(',1)
helper=helper.replace('const float *native_routing = nullptr) {','const float *native_routing = nullptr, const bool reuse_weights = false) {',1)
# Weight load/decode/publication only is conditional; both B loops are verbatim.
bmarker='#pragma unroll\n        for (int i = 0; i < B_ITEMS; ++i)'
load_start=helper.index('        if constexpr(WTYPE==-4 && BM==64 && BN==128)')
load_end=helper.index(bmarker,load_start)
helper=helper[:load_start]+'        if (!reuse_weights || ks == 0) {\n'+helper[load_start:load_end]+'        }\n'+helper[load_end:]
store_start=helper.index('#if defined(DS41_MMB_IQ2_PREFETCH)',helper.index('    auto store_lds ='))
store_end=helper.index(bmarker,store_start)
helper=helper[:store_start]+'        if (!reuse_weights || weight_ks == 0) {\n'+helper[store_start:store_end]+'        }\n'+helper[store_end:]
assert helper.count(bmarker)==2
assert helper.count('if (ks + 1 < nks) load_regs(ks + 1);')==1
assert helper.count('if (ks + 1 < nks) store_lds();')==1
# Independent expanded-BF16 operand loader; existing identical WMMA/DS4 epilogue.
old='        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'
new='''        } else if constexpr(WTYPE==2){
            for(int i=threadIdx.x;i<BM*8;i+=blockDim.x){
                const int row=i/8,col=(i%8)*8;const size_t off=size_t(row)*K+size_t(weight_ks)*64+col;
                *(uint4*)(Ag+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wg+off*2):make_uint4(0,0,0,0);
                *(uint4*)(Au+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wu+off*2):make_uint4(0,0,0,0);
            }
        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'''
assert text.count(old)==1;text=text.replace(old,new)
# Preserve exact dependency/helper prefix, avoiding unrelated dispatch instantiations.
text=text[:text.index('// F32 x F32 -> F32 GEMM on WMMA:')]+ '\n} // namespace\n#endif\n'
h=(root/'bench/iq2_gu_ablation.inc').read_text()
h=h.replace('__launch_bounds__(MMB_NT,2)', '__launch_bounds__(MMB_NT,1)')
h=h.replace('template<int MODE>\n','').replace('const int*src,const int*dst,const int*bounds,const uint32_t*desc,int M,int K){','const int*src,const int*dst,const int*bounds,const uint32_t*desc,int M,int K,bool reuse_weights){',1)
h=h.replace('diagnostic_tile_gemm_glu<MODE,128,128,32,64,WT,true,true>', 'weight_reuse_tile_gemm_glu<128,128,32,64,WT,true,true>')
h=h.replace('m0,cnt,ag,au,bs,10.f);','m0,cnt,ag,au,bs,10.f,nullptr,nullptr,nullptr,reuse_weights);',1)
# Unused legacy delivery checksum kernel is intentionally absent.
b=h.index('__global__ void delivery_reference');e=h.index('\nint main()',b);h=h[:b]+h[e:]
# Every row repeats its first valid 64-weight slice; independently varying X untouched.
anchor=' Allocation g(qb*E)'
i=h.index(anchor)
repeat='''
 auto repeat_weights=[&](std::vector<uint8_t>&q){for(int row=0;row<E*M;++row){const size_t base=size_t(row)*(qb/M);uint8_t first[sizeof(block_iq2_xxs)];memcpy(first,q.data()+base,sizeof(first));for(int block=0;block<K/256;++block){auto*to=q.data()+base+block*sizeof(block_iq2_xxs);memcpy(to,first,2);for(int j=0;j<4;++j)memcpy(to+2+j*16,first+2,16);}}};
 repeat_weights(qg);repeat_weights(qu);
'''
h=h[:i]+repeat+h[i:]
# Assert independent BF16 rows really repeat across K64; all words already CPU checked.
anchor='checked++;'
h=h.replace(anchor,'if(k>=64 && words[size_t(r)*K+k]!=words[size_t(r)*K+k%64])throw std::runtime_error("weight K64 repetition failed");checked++;')
h=h.replace('resources((const void*)diagnostic_gu<0>,0);resources((const void*)diagnostic_gu<1>,1);resources((const void*)diagnostic_gu<2>,2);','resources((const void*)diagnostic_gu,0); // both runtime arms share this exact entrypoint')
h=h.replace('const size_t output_bytes=src.size()*M*4,checksum_words=size_t(grid.x)*grid.y*(K/64)*MMB_NT;','const size_t output_bytes=src.size()*M*4;')
h=h.replace('Allocation out(output_bytes),ref(output_bytes),preload(output_bytes),checks(checksum_words*8),checkref(checksum_words*8);','Allocation out(output_bytes),ref(output_bytes),preload(output_bytes);')
b=h.index(' auto launch=[&](int mode)');e=h.index('\n std::vector<float>a',b)
h=h[:b]+''' auto launch=[&](int mode){diagnostic_gu<<<grid,MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,qb,(uint16_t*)x.p,(float*)(mode?preload.p:out.p),(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,mode!=0);CK(hipGetLastError());};'''+h[e:]
b=h.index(' // Full ordinary GU on repeated');e=h.index('\n return 0;',b)
h=h[:b]+'''
 launch(1);CK(hipDeviceSynchronize());equal_output(preload.p,out.p,"weight_reuse_vs_full_same_kernel");
 equal_output(preload.p,ref.p,"weight_reuse_vs_independent_BF16");
 size_t varying=0;for(int r=0;r<N;++r)for(int k=64;k<K;++k)if(memcmp(&hx[size_t(r)*K+k],&hx[size_t(r)*K+k%64],2))++varying;
 if(varying<size_t(N)*(K-64)/2)throw std::runtime_error("activation variation insufficient");
 printf("CHECK repeated_weight_BF16_words%zu varying_activation_words%zu same_kernel_runtime_arm1 no_GPU_result_before_run1\\n",checked,varying);
 // Rotating ABBA windows; complete operation only, no subtraction into cycle fractions.
 for(int window=0;window<4;++window){const int order[4]={window&1,1-(window&1),1-(window&1),window&1};for(int j=0;j<4;++j){int mode=order[j];double ms=event_ms([&]{launch(mode);},5);printf("WEIGHT_REUSE window%d arm%d median_ms%.9g no_TPS_claim1\\n",window,mode,ms);}}
'''+h[e:]
h=h.replace('for(float v:a)if(!std::isfinite(v))throw std::runtime_error("nonfinite");', 'size_t nonzero=0;double sumsq=0;for(float v:a){if(!std::isfinite(v))throw std::runtime_error("nonfinite");nonzero+=v!=0.f;sumsq+=double(v)*v;}if(nonzero<a.size()/2 || !(sumsq>1e-12))throw std::runtime_error("insufficient output signal");printf("SIGNAL nonzero%zu sumsq%.17g\\n",nonzero,sumsq);')
# Compare every immutable input byte after all diagnostic/reference/timing calls.
h=h.replace('\n return 0;', r'''
 auto immutable=[&](const void*device,const void*host,size_t bytes,const char*label){std::vector<uint8_t>copy(bytes);CK(hipMemcpy(copy.data(),device,bytes,hipMemcpyDeviceToHost));if(memcmp(copy.data(),host,bytes))throw std::runtime_error("immutable input changed");uint64_t hash=14695981039346656037ULL;for(uint8_t v:copy){hash^=v;hash*=1099511628211ULL;}printf("IMMUTABLE %s bytes%zu fnv1a64%016llx exact1\n",label,bytes,(unsigned long long)hash);};
 immutable(g.p,qg.data(),qg.size(),"gate");immutable(u.p,qu.data(),qu.size(),"up");immutable(x.p,hx.data(),hx.size()*2,"activation");immutable(ds.p,src.data(),src.size()*4,"src");immutable(dd.p,dst.data(),dst.size()*4,"dst");immutable(db.p,bounds.data(),bounds.size()*4,"bounds");immutable(de.p,desc.data(),desc.size()*4,"desc");
 return 0;''')
(out/'fixture.inc').write_text(h)
source=out/'weight-reuse.cu';source.write_text(text+'\n'+helper+'\n#include "'+str(out/'fixture.inc')+'"\n')
cmd=shlex.split(entry['command']);actual=entry['file'];cmd[cmd.index('-o')+1]=str(out/'weight-reuse.o');cmd[cmd.index(actual)]=str(source);cmd+=['-I'+str(original.parent),'-save-temps=obj']
assert '-DDS41_MMB_IQ2_PREFETCH' in cmd
link=[cmd[0],'--offload-arch=gfx1151',str(out/'weight-reuse.o'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'weight-reuse')]
plan={'compile':cmd,'link':link,'original_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'helper_sha256':hashlib.sha256(helper.encode()).hexdigest(),'scope':'same runtime kernel, repeated weights only; varying activation staging unchanged; no physical roof or serving claim','GPU_executed':False}
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
if not a.compile:print('SOURCE ONLY',source);raise SystemExit(0)
with (Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lib=build/'runtime/deps/llama.cpp/ggml/src'
 for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:shutil.copyfile(src.resolve(),out/src.name)
 with (out/'build.log').open('w') as f:
  subprocess.run(cmd,cwd=out,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=300,env=dict(os.environ,CMAKE_BUILD_PARALLEL_LEVEL='32',MAX_JOBS='32'))
  subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=60)
print('COMPILE ONLY terminal; inspect ISA/resource gate; no GPU execution')
