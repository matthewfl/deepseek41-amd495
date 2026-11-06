#!/usr/bin/env python3
"""Prepare/build ONE fixed Q_B plus four selector-GU coexecution control; never run GPU."""
import argparse,fcntl,hashlib,json,os,subprocess,shutil
from pathlib import Path
ap=argparse.ArgumentParser();ap.add_argument('--compile',action='store_true');args=ap.parse_args()
repo=Path(__file__).resolve().parents[1];old=Path.home()/'.cache/ds41-runs/iq2-selector-codebook-gu-v2';out=Path.home()/'.cache/ds41-runs/qb-selector-gu-coexec-v2';out.mkdir(exist_ok=True);p=json.loads((old/'plan.json').read_text());sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest()
assert sha(old/'selector-gu.cu')==p['source_sha256'];assert sha(old/'fixture.inc')==p['fixture_sha256'];assert all(sha(f)==h for f,h in p['DSO_hashes'].items())
h=(old/'fixture.inc').read_text();h=h.replace('#include <hip/hip_bfloat16.h>','#include <hip/hip_bfloat16.h>\n#include <hipblas/hipblas.h>')
h=h.replace('const int queries=argc>1?std::atoi(argv[1]):128;if(queries!=128&&queries!=341)throw std::runtime_error("q128 or q341 only");','const int queries=128;(void)argc;(void)argv;')
h=h.replace('x(size_t(N)*K*2)', 'x(size_t(4)*N*K*2)').replace('hx(size_t(N)*K)', 'hx(size_t(4)*N*K)')
h=h.replace('const size_t count=src.size()*M;', 'const size_t panel_count=src.size()*M,count=4*panel_count;')
b=h.index(' auto launch=[&]');e=h.index(' for(int arm=0;arm<2;arm++)',b)
h=h[:b]+''' hipStream_t gu_stream=nullptr;
 auto launch=[&](int arm,bool bf=false){for(int panel=0;panel<4;panel++){
  auto *xp=(uint16_t*)x.p+size_t(panel)*N*K;auto *op=(float*)(bf?reference.p:arm?cand.p:base.p)+panel*panel_count;auto *hp=(uint16_t*)(bf?referenceh.p:arm?ch.p:bh.p)+panel*panel_count;
  if(arm==0){if(bf)mmb_routed_glu_kernel<128,128,32,64,2,true><<<grid,256,0,gu_stream>>>((uint8_t*)bg.p,(uint8_t*)bu.p,nullptr,nullptr,size_t(M)*K*2,xp,op,hp,!hidden_only,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,10.f);
   else mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<grid,256,0,gu_stream>>>((uint8_t*)g.p,(uint8_t*)u.p,nullptr,nullptr,qb,xp,op,hp,!hidden_only,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,10.f);CK(hipGetLastError());}
  else {auto*gp=(uint8_t*)g.p;auto*up=(uint8_t*)u.p;size_t eb=qb;bool sf=!hidden_only;auto*sp=(int*)ds.p;auto*dp=(int*)dd.p;auto*bp=(int*)db.p;auto*ep=(uint32_t*)de.p;int pm=M,pk=K;float limit=10.f;void*argv[]={&gp,&up,&eb,&xp,&op,&hp,&sf,&sp,&dp,&bp,&ep,&pm,&pk,&limit};CK(hipLaunchKernel(ds41_selector_codebook_function(),grid,dim3(256),argv,0,gu_stream));}
 }};
''' + h[e:]
h=h.replace('for(int spot=0;spot<32;spot++){', 'for(int panel=0;panel<4;panel++)for(int spot=0;spot<32;spot++){').replace('hx[size_t(token)*K+k]', 'hx[(size_t(panel)*N+token)*K+k]').replace('actual[(size_t(e)*queries+qr)*M+m]', 'actual[panel*panel_count+(size_t(e)*queries+qr)*M+m]')
b=h.index(' hidden_only=true;\n auto sustained=');e=h.index(' hidden_check("after_timing");',b)+len(' hidden_check("after_timing");')
h=h[:b]+(repo/'bench/qb_gu_coexec_protocol.inc').read_text()+h[e:]
h=h.replace('PASS canonical IQ2 GU same BM128 BN128 WTM32 WTN64 q%d hiddenBF16 nonzero immutable1', 'PASS QB_selector_GU_coexec pureBF16_GEMM fourdistinctGU q%d hiddenBF16 nonzero immutable1')
(out/'fixture.inc').write_text(h);shutil.copyfile(old/'selector-codebooks.inc',out/'selector-codebooks.inc');source=(old/'selector-gu.cu').read_text().replace(str(old/'fixture.inc'),str(out/'fixture.inc')).replace(str(old/'selector-codebooks.inc'),str(out/'selector-codebooks.inc'));(out/'selector-gu.cu').write_text(source)
cmd=[v.replace(str(old),str(out)) for v in p['compile']];link=[v.replace(str(old),str(out)) for v in p['link']];link+=['-lhipblas'];
for name in ['libggml-base.so.0','libggml-hip.so.0']:shutil.copyfile(old/name,out/name)
plan={'scope':'ONE pure QB BF16 GEMM (no conversion/restore) +four distinct-input/output selectorGUq128; serial vsconcurrent, no production change','compile':cmd,'link':link,'source_sha256':sha(out/'selector-gu.cu'),'host_sha256':sha(out/'fixture.inc'),'protocol_sha256':sha(repo/'bench/qb_gu_coexec_protocol.inc'),'qualified_device':str(old/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out'),'qualified_device_sha256':sha(old/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out'),'qualified_codebooks_sha256':sha(old/'selector-codebooks.inc'),'DSO_hashes':{str(out/n):sha(out/n)for n in ['libggml-base.so.0','libggml-hip.so.0']},'QB_reference_source_sha256':sha(repo/'bench/attention_dense_overlap.cpp'),'GPU_executed':False,'warmup_ms_per_arm':3000,'timing':'ABBA twice>=2sGPUANDwall eachwindow; same 1QB+4GU packet start/join; all owners retained'};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('SOURCE READY',out,flush=True)
if not args.compile:raise SystemExit(0)
with(Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with(out/'build.log').open('w')as log:
  for command,limit in [(cmd,300),(link,60)]:subprocess.run(command,cwd=out,stdout=log,stderr=subprocess.STDOUT,timeout=limit,check=True,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'))
print('COMPILE ONLY DONE; no GPU',flush=True)
