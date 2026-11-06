#!/usr/bin/env python3
"""One isolated Q_B compiler invocation under shared flock; never GPU execution."""
import pathlib,subprocess,json,hashlib,sys,time,os
sys.path.insert(0,'/home/llm-server/ds41-adaptive-runtime/tools')
from gpu_lock import exclusive_gpu
p=pathlib.Path.home()/'.cache/ds41-runs/iree-qb-compile-v2';env=pathlib.Path.home()/'.cache/ds41-envs/iree';sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
assert not(p/'compile-result.json').exists(),'one-shot already terminal'
cmd=[str(env/'bin/iree-compile'),str(p/'qb.mlir'),'--iree-hal-target-device=hip','--iree-rocm-target=gfx1151','--iree-opt-level=O2','--mlir-disable-threading','--iree-hal-dump-executable-files-to='+str(p/'dump'),'-o',str(p/'qb.vmfb')]
(p/'compile-command.json').write_text(json.dumps(cmd,indent=2)+'\n');pins={str(f):sha(f)for f in [p/'qb.mlir',p/'source-plan.json',pathlib.Path(__file__),env/'bin/iree-compile']};(p/'compile-input-pins.json').write_text(json.dumps(pins,indent=2)+'\n')
runenv=dict(os.environ,OMP_NUM_THREADS='32',OPENBLAS_NUM_THREADS='32',MKL_NUM_THREADS='32');runenv.pop('LD_PRELOAD',None);runenv.pop('LD_AUDIT',None)
print('WAIT shared GPU flock; compile only',flush=True)
with exclusive_gpu(inherit=True):
 assert all(sha(f)==h for f,h in pins.items());start=time.monotonic();print('COMPILE_START',cmd,flush=True)
 with(p/'compile.log').open('w')as log:r=subprocess.run(cmd,env=runenv,stdout=log,stderr=subprocess.STDOUT,timeout=180)
 assert all(sha(f)==h for f,h in pins.items());result={'command':cmd,'exit':r.returncode,'wall_s':time.monotonic()-start,'pins_before_after_equal':True,'GPU_execution':False};(p/'compile-result.json').write_text(json.dumps(result,indent=2)+'\n');print('COMPILE_TERMINAL',result,flush=True)
 assert r.returncode==0
