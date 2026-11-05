#!/usr/bin/env python3
"""Prepare commands by default; --run locks a count-only exact-shape query."""
import argparse,fcntl,os,subprocess,json,hashlib
from pathlib import Path
p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True);p.add_argument('--run',action='store_true');a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);src=Path(__file__).resolve().with_name('rocblas_all_bf16.cpp');binary=out/'rocblas-all-bf16'
cmd=['/opt/rocm/bin/hipcc','-O2','--offload-arch=gfx1151',str(src),'-lrocblas','-o',str(binary)]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'query_shapes':[['out_b',1024],['out_b',2048],['shared_gu',4096],['shared_gu',8192]],'workspace_cap':256<<20,'query_only':True},indent=2)+'\n')
if not a.run:print(out/'plan.json');raise SystemExit(0)
with (Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with (out/'build.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=90)
 env=dict(os.environ,DS41_ROC_QUERY_ONLY='1')
 for role,n in [('out_b',1024),('out_b',2048),('shared_gu',4096),('shared_gu',8192)]:
  with (out/f'query-{role}-{n}.log').open('w') as f:subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(binary),role,str(n)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
