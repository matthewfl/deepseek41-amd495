"""Build/run the isolated bound/refine screen; caller holds ds41-gpu.lock."""
import argparse
from pathlib import Path
import shlex
import subprocess

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--backend-build',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--queries',type=int,default=64,choices=range(1,65))
a=p.parse_args()
work=Path(__file__).resolve().parents[1]
build=a.backend_build.resolve()
out=a.output.resolve()
out.mkdir(parents=True,exist_ok=True)
if (out/'probe').exists():p.error('refusing existing executable/output')
command=['/opt/rocm/bin/hipcc','-x','hip','-std=c++17','-O3','-UNDEBUG','--offload-arch=gfx1151','-D__HIP_PLATFORM_AMD__=1','-DGGML_USE_HIP','-DGGML_USE_CUDA']
for path in ['runtime/src','runtime/deps/llama.cpp/ggml/include','runtime/deps/llama.cpp/ggml/src','runtime/include','third_party/nlohmann/include']:
    command+=['-I'+str(work/path)]
command+=['-c',str(work/'bench/fp8_vocab_exact.cpp'),'-o',str(out/'probe.o')]
subprocess.run(command,check=True)
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','ds41-bench-mxfp8-partition'],text=True).strip().splitlines()[-1]
link=shlex.split(line)[2:-2]
for i,arg in enumerate(link):
    if arg.endswith('mxfp8_partition.cpp.o'):link[i]=str(out/'probe.o')
    elif arg=='ds41-bench-mxfp8-partition':link[i]=str(out/'probe')
    elif not arg.startswith('-') and (arg.startswith('runtime/') or arg.startswith('libds41_')):link[i]=str(build/arg)
subprocess.run(link,check=True,cwd=out)
for q in (1,3):
    subprocess.run([str(out/'probe'),str(a.queries),str(q)],check=True,cwd=out)
