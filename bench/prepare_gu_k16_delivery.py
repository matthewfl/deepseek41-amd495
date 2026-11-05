#!/usr/bin/env python3
import argparse,pathlib,subprocess,json,shlex,fcntl,shutil,hashlib
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--compile',action='store_true');p.add_argument('--sustained',action='store_true');a=p.parse_args();root=pathlib.Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
subprocess.run(['python',str(root/'bench/prepare_iq2_gu_ablation.py'),'--build',str(a.build),'--output',str(out)],check=True)
s=(out/'gu-ablation.cu').read_text();start=s.index('    for (int ks = 0; ks < nks; ++ks) {',s.index('void diagnostic_tile_gemm_glu'));b=s.index('{',start);i=b+1;d=1
while d:d+=(s[i]=='{')-(s[i]=='}');i+=1
loads=[]
for kind,base,num,step in [('ag','Ag',2,'wm*WTM'),('au','Au',2,'wm*WTM'),('bv','Bs',4,'wn*WTN')]:
 for j in range(num):loads.append(f'const uint16_t *p_{kind}{j}={base}+({step}+{j*16}+(lane&15))*MMB_LDS_STRIDE; v16s {kind}{j}={{}};')
loadreg=[];loadlds=[]
for kind,num in [('ag',2),('au',2),('bv',4)]:
 for j in range(num):
  v=f'{kind}{j}';ptr='p_'+v
  loadreg.append(f'{v}=__builtin_bit_cast(v16s,(raw4[2]){{*(const raw4*){ptr},*(const raw4*)({ptr}+8)}});')
  loadlds.append(f'{v}=__builtin_bit_cast(v16s,(raw4[2]){{*(const volatile raw4 __attribute__((address_space(3)))*){ptr},*(const volatile raw4 __attribute__((address_space(3)))* )({ptr}+8)}});')
mm=[]
for i0 in range(2):
 for j in range(4):
  for mat,v in [('g','ag'),('u','au')]:mm.append(f'if(jact[{j}])acc{mat}[{i0}][{j}]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(bv{j},{v}{i0},acc{mat}[{i0}][{j}]);')
new='''    if constexpr(MODE==3||MODE==4){
 typedef uint32_t raw4 __attribute__((ext_vector_type(4)));
'''+ '\n'.join(loads)+'\nif constexpr(MODE==4){'+'\n'.join(loadreg)+'''}
 for(int stage=0;stage<nks;stage++){
#pragma unroll 1
 for(int sub=0;sub<4;sub++){
 if constexpr(MODE==3){'''+ '\n'.join(loadlds)+'}\n'+'\n'.join(mm)+'''
 }
 __syncthreads();__syncthreads();
 }
 }else '''+s[start:i]
s=s[:start]+new+s[i:]
h=(root/'bench/iq2_gu_ablation.inc').read_text();hs=h.index(' resources((const void*)diagnostic_gu<0>');he=h.index(' const dim3 grid',hs);h=h[:hs]+' resources((const void*)diagnostic_gu<3>,3);resources((const void*)diagnostic_gu<4>,4);\n'+h[he:]
h=h.replace('if(mode==0)diagnostic_gu<0>','if(mode==3)diagnostic_gu<3>').replace('if(mode==1)diagnostic_gu<1>','if(mode==4)diagnostic_gu<4>')
lo=h.index(' original(false,g.p');h=h[:lo]+'''
 // Independent CPU-decoded BF16 weights, period16 over allK5120.
 for(int mat=0;mat<2;mat++){const auto &quant=mat?qu:qg;for(int rr=0;rr<E*M;rr++){dequantize_row_iq2_xxs(reinterpret_cast<const block_iq2_xxs*>(quant.data()+size_t(rr)*qb/M),row.data(),K);for(int k=0;k<K;k++)words[size_t(rr)*K+k]=ggml_fp32_to_bf16(row[k%16]).bits;}CK(hipMemcpy(mat?bu.p:bg.p,words.data(),elements*2,hipMemcpyHostToDevice));}
 auto periodic=hx;for(int rr=0;rr<N;rr++)for(int k=0;k<K;k++)periodic[size_t(rr)*K+k]=hx[size_t(rr)*K+k%16];Allocation px(periodic.size()*2);CK(hipMemcpy(px.p,periodic.data(),periodic.size()*2,hipMemcpyHostToDevice));
 original(true,bg.p,bu.p,px.p,ref.p);launch(3);launch(4);CK(hipDeviceSynchronize());equal_output(out.p,ref.p,"LDS_vs_periodic16_BF16");equal_output(preload.p,ref.p,"REG_vs_periodic16_BF16");
 for(int mode:{3,4})printf("K16_DELIVERY mode%d median_ms%.9g\\n",mode,event_ms([&]{launch(mode);}));return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\\n",e.what());return 1;}
'''
if a.sustained:
 old='for(int mode:{3,4})printf("K16_DELIVERY mode%d median_ms%.9g\\n",mode,event_ms([&]{launch(mode);}));'
 new=r'''double total_ms[2]={};size_t total_launch[2]={};
 for(int round=0;round<4;round++)for(int order=0;order<2;order++){
 int mode=(order^(round&1))+3;double calibration=event_ms([&]{launch(mode);},3);int repeat=int(std::ceil(175.0/calibration));float elapsed=0;
 do{hipEvent_t begin,end;CK(hipEventCreate(&begin));CK(hipEventCreate(&end));CK(hipEventRecord(begin));for(int n=0;n<repeat;n++)launch(mode);CK(hipEventRecord(end));CK(hipEventSynchronize(end));CK(hipEventElapsedTime(&elapsed,begin,end));CK(hipEventDestroy(begin));CK(hipEventDestroy(end));if(elapsed<150)repeat=int(std::ceil(repeat*160.0/elapsed));}while(elapsed<150);
 printf("WINDOW round%d mode%d launches%d elapsed_ms%.6f mean_ms%.9g\n",round,mode,repeat,elapsed,elapsed/repeat);total_ms[mode-3]+=elapsed;total_launch[mode-3]+=repeat;
 }
 for(int mode:{3,4})printf("SUSTAINED mode%d total_ms%.6f launches%zu mean_ms%.9g\n",mode,total_ms[mode-3],total_launch[mode-3],total_ms[mode-3]/total_launch[mode-3]);'''
 assert old in h
 h=h.replace(old,new)
inc=out/'k16.inc';inc.write_text(h);s=s[:s.rindex('#include "')]+f'#include "{inc}"\n';(out/'gu-ablation.cu').write_text(s)
plan=json.loads((out/'plan.json').read_text());plan['source_sha256']=hashlib.sha256(s.encode()).hexdigest();plan['scope']='paired repeatedK16 LDSreload versus registerheld; canonical independentBF16 reference';(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
if not a.compile:print('SOURCE READY');raise SystemExit
plan=json.loads((out/'plan.json').read_text());cmd=plan['compile'];cmd.append('-UNDEBUG')
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lib=a.build/'runtime/deps/llama.cpp/ggml/src'
 for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:shutil.copyfile(src.resolve(),out/src.name)
 with (out/'build.log').open('w') as f:
  subprocess.run(cmd,cwd=a.build,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180);subprocess.run(plan['link'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
print('COMPILE ONLY terminal; GPU not executed')
