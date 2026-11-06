#!/usr/bin/env python3
"""One mechanical exact-production-wrapper global-raw-address-space compile. Never executes GPU."""
from pathlib import Path
import json,hashlib,subprocess,shlex,fcntl,os,time
repo=Path(__file__).resolve().parents[1];root=Path('/home/llm-server/ds41-adaptive-runtime');build=root/'build/server';cuda=repo/'runtime/deps/llama.cpp/ggml/src/ggml-cuda';out=Path.home()/'.cache/ds41-runs/iq2-routed-global-raw-compile-v1';out.mkdir(exist_ok=False);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();s=(cuda/'mmb.cu').read_text();a=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4, bool IQ2_SELECTOR');b=s.index('\ntemplate <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DS4',a);helper=s[a:b];original=helper;helper=helper.replace('void mmb_tile_gemm_glu(', 'void mmb_global_raw_tile_gemm_glu(')
oldg='(const block_iq2_xxs *)(Wg+(size_t)row*wrow_bytes)+ks/4';oldu='(const block_iq2_xxs *)(Wu+(size_t)row*wrow_bytes)+ks/4';newg='(const block_iq2_xxs __attribute__((address_space(1))) *)(Wg+(size_t)row*wrow_bytes)+ks/4';newu='(const block_iq2_xxs __attribute__((address_space(1))) *)(Wu+(size_t)row*wrow_bytes)+ks/4';oldq='const uint16_t *qg=g->qs+4*ib,*qu=u->qs+4*ib;';newq='const auto *qg=g->qs+4*ib,*qu=u->qs+4*ib;';assert helper.count(oldg)==helper.count(oldu)==helper.count(oldq)==1;helper=helper.replace(oldg,newg).replace(oldu,newu).replace(oldq,newq);assert helper.replace('void mmb_global_raw_tile_gemm_glu(','void mmb_tile_gemm_glu(').replace(newg,oldg).replace(newu,oldu).replace(newq,oldq)==original

w=s.index('mmb_iq2_selector_routed_glu_kernel(');w=s.rfind('template <',0,w);z=s.index('// F32 x F32',w);wrapper=s[w:z];wrapper=wrapper.replace('mmb_iq2_selector_routed_glu_kernel(', 'mmb_global_raw_routed_glu_kernel(').replace('mmb_tile_gemm_glu<','mmb_global_raw_tile_gemm_glu<')
launch='''
extern "C" __attribute__((visibility("default"))) void ds41_global_raw_routed_launch(const uint8_t*g,const uint8_t*u,const void*const*gp,const void*const*up,size_t eb,const uint16_t*x,float*d,uint16_t*dh,bool sf,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,float limit,const uint8_t*formats,dim3 grid,hipStream_t stream) {
 mmb_global_raw_routed_glu_kernel<128,128,32,64,48,true><<<grid,256,0,stream>>>(g,u,gp,up,eb,x,d,dh,sf,src,dst,bounds,desc,M,K,limit,formats);
}
'''
s=s[:z]+helper+'\n'+wrapper+'\n'+launch+s[z:];(out/'mmb.cu').write_text(s);(out/'helper.cuh').write_text(helper);(out/'wrapper.cuh').write_text(wrapper)
entry=next(x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'));cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(out/'mmb.o');cmd[cmd.index('-c')+1]=str(out/'mmb.cu');cmd+=['-I'+str(cuda),'-save-temps=obj'];assert '-DDS41_MMB_IQ2_PREFETCH' in cmd
lines=subprocess.check_output(['ninja','-C',str(build),'-t','commands','runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0'],text=True).splitlines();link=shlex.split(next(x for x in lines if ' -shared ' in x and 'libggml-hip.so' in x))[2:-2];link[link.index('-o')+1]=str(out/'libggml-hip.so.0');oldobj=next(x for x in link if x.endswith('/ggml-cuda/mmb.cu.o'));link[link.index(oldobj)]=str(out/'mmb.o')
objects={str(build/x):sha(build/x) for x in link if x.endswith('.o') and x!=str(out/'mmb.o')};sources={str(cuda/f):sha(cuda/f) for f in ['mmb.cu','mmb-ds41-bulk.cuh','mmb-iq2-selector-tables.cuh']};plan={'compile':cmd,'link':link,'sources':sources,'link_object_pins':objects,'helper_reverse_projection_exact':True,'wrapper_only_names_changed':True,'changed_barrier_callsites':0,'only_GU_IQ2_record_casts_and_q_pointer_AS_propagation':True,'epilogue_unchanged':True,'GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out,flush=True)
with(Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with(out/'build.log').open('w') as log:
  results=[]
  for phase,c in [('compile',cmd),('link',link)]:
   t=time.monotonic();r=subprocess.run(c,cwd=build,stdout=log,stderr=subprocess.STDOUT,timeout=300,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));results.append({'phase':phase,'returncode':r.returncode,'elapsed_s':time.monotonic()-t});(out/'build-result.json').write_text(json.dumps(results,indent=2)+'\n');assert r.returncode==0
 for f,h in {**sources,**objects}.items():assert sha(f)==h
print('terminal0 NO GPU',flush=True)
