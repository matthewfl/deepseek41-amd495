#!/usr/bin/env python3
"""CPU compile/link only. Never starts a GPU process or changes installed libs."""
import argparse
import subprocess
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
r=Path(__file__).resolve().parents[2];g=r/'runtime/deps/llama.cpp/ggml';b=a.build.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
common=['/opt/rocm/bin/hipcc','-O3','-UNDEBUG','-DGGML_USE_HIP','--offload-arch=gfx1151','-std=c++20']+['-I'+str(v)for v in [g/'include',g/'src',g/'src/ggml-cuda']]
with (out/'compile.log').open('w')as log:subprocess.run(common+['-c',str(r/'tests/runtime/screen_prefill_expert_mmq128.cu'),'-o',str(out/'fixture.o')],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
libs=[b/'runtime/deps/llama.cpp/ggml/src/ggml-hip',b/'runtime/deps/llama.cpp/ggml/src']
cmd=['/opt/rocm/bin/hipcc','--offload-arch=gfx1151',str(out/'fixture.o')]+['-L'+str(v)for v in libs]+['-Wl,-rpath,'+str(v)for v in libs]+['-lggml-hip','-lggml-base','-lhipblas','-lhipblaslt','-lrocblas','-o',str(out/'prefill-expert-mmq128')]
with (out/'link.log').open('w')as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
print(out/'prefill-expert-mmq128')
