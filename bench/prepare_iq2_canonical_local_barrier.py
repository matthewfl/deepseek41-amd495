#!/usr/bin/env python3
"""One compile-only local-address-space fence discriminator; never runs GPU."""
from pathlib import Path
import json,hashlib,subprocess,shutil,os,fcntl,time
old=Path.home()/'.cache/ds41-runs/iq2-selector-scale-reuse-varying-v2';out=Path.home()/'.cache/ds41-runs/iq2-canonical-local-barrier-compile-v1';out.mkdir(exist_ok=False);p=json.loads((old/'plan.json').read_text());sha=lambda b:hashlib.sha256(b).hexdigest();s=(old/'selector-gu.cu').read_text();assert sha(s.encode())==p['source_sha256']
a=s.index('void selector_scale_reuse_tile_gemm_glu(');a=s.rfind('template <',0,a);b=s.index('\n__global__ void __launch_bounds__(256,1) selector_scale_reuse_gu(',a);original=s[a:b];helper=original.replace('selector_scale_reuse_tile_gemm_glu','selector_local_barrier_tile_gemm_glu')
start=helper.index('    load_regs(0); store_lds(); __syncthreads();');end=helper.index('    float * stg =',start);region=helper[start:end];assert region.count('__syncthreads();')==3;region=region.replace('__syncthreads();','__work_group_barrier(__CLK_LOCAL_MEM_FENCE);');helper=helper[:start]+region+helper[end:];assert helper.replace('selector_local_barrier_tile_gemm_glu','selector_scale_reuse_tile_gemm_glu').replace('__work_group_barrier(__CLK_LOCAL_MEM_FENCE);','__syncthreads();')==original
end=s.index('\n#include "',b);wrapper=s[b:end].replace('selector_scale_reuse','selector_local_barrier');prefix=s[:end];cu=prefix+'\n'+helper+'\n'+wrapper+'\n';(out/'selector-gu.cu').write_text(cu);(out/'helper.cuh').write_text(helper);(out/'wrapper.cuh').write_text(wrapper);shutil.copy2(old/'selector-codebooks.inc',out/'selector-codebooks.inc')
# Only codebook include path changes; all existing functions remain exact source.
cu=cu.replace(str(old/'selector-codebooks.inc'),str(out/'selector-codebooks.inc'));(out/'selector-gu.cu').write_text(cu)
cmd=[x.replace(str(old),str(out)) for x in p['compile']];link=[cmd[0],'--offload-arch=gfx1151','-shared',str(out/'selector-gu.o'),'-L/opt/rocm/lib','-lamdhip64','-o',str(out/'liblocal-barrier.so')]
plan={'source_sha256':sha(cu.encode()),'baseline_source_sha256':p['source_sha256'],'helper_sha256':sha(helper.encode()),'exact_helper_reverse_projection':True,'changed_call_sites':3,'dynamic_K5120_barriers':161,'epilogue_unchanged':True,'installed_HIP_header_sha256':sha(Path('/opt/rocm/include/hip/amd_detail/amd_device_functions.h').read_bytes()),'compile':cmd,'link':link,'GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out,flush=True)
with(Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with(out/'build.log').open('w') as log:
  results=[]
  for label,c in [('compile',cmd),('link',link)]:
   t=time.monotonic();r=subprocess.run(c,cwd=out,stdout=log,stderr=subprocess.STDOUT,timeout=300,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));results.append({'phase':label,'returncode':r.returncode,'elapsed_s':time.monotonic()-t});(out/'build-result.json').write_text(json.dumps(results,indent=2)+'\n');assert r.returncode==0
print('terminal0; NO GPU',flush=True)
