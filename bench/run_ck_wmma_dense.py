#!/usr/bin/env python3
"""One official installed CK WMMA instance; bounded, no installation/runtime edits."""
import argparse,json,pathlib,subprocess,sys
root=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'))
from gpu_lock import exclusive_gpu
p=argparse.ArgumentParser();p.add_argument('--pipeline',choices=['v1','v3'],default='v1');p.add_argument('--run',action='store_true');p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
if not a.run:p.error('explicit --run required')
a.output.mkdir(parents=True,exist_ok=True);binary=a.output/'check-ck-wmma-dense'
cmd=['/opt/rocm/bin/hipcc','-O3',f'-DDS41_CK_PIPELINE_V3={int(a.pipeline=="v3")}', '-UNDEBUG','-std=c++20','--offload-arch=gfx1151','-I/opt/rocm/include',str(root/'bench/check_ck_wmma_dense.cpp'),'-L/opt/rocm/lib','-Wl,-rpath,/opt/rocm/lib','-lhipblas','-o',str(binary)]
with exclusive_gpu(inherit=True):
 (a.output/'compile-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
 with (a.output/'compile.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=100)
 run=['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(binary),'--run']
 with (a.output/'run.log').open('w') as f:subprocess.run(run,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=90)
print('PASS bounded CK control; inspect actual throughput/quality before any recommendation')
