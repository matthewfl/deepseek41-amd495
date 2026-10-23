#!/usr/bin/env python3
"""Compile actual changed backend TU; reference libraries are read-only. Hold GPU flock."""
import argparse,json,pathlib,shlex,subprocess
p=argparse.ArgumentParser();p.add_argument('--reference-build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--source',type=pathlib.Path);a=p.parse_args()
r=pathlib.Path(__file__).resolve().parents[1];b=a.reference_build.resolve();o=a.output.resolve();o.parent.mkdir(parents=True,exist_ok=True)
x=next(x for x in json.loads((b/'compile_commands.json').read_text()) if x['file'].endswith('ggml-cuda.cu'))
c=shlex.split(x['command']);c=c[:c.index('-o')]
c=[('-I'+str(r/'runtime/deps/llama.cpp/ggml'/v.split('/runtime/deps/llama.cpp/ggml/',1)[1])) if v.startswith('-I') and '/runtime/deps/llama.cpp/ggml/' in v else v for v in c]
c+=['-UNDEBUG','-I'+str(r/'runtime/src'),'-I'+str(r/'runtime/deps/llama.cpp/ggml/src/ggml-cuda'),'-x','hip',str(a.source.resolve() if a.source else r/'tests/runtime/check_two_region_pool_gpu.cu'),'-o',str(o)]
link=subprocess.check_output(['ninja','-C',str(b),'-t','commands','ds41-gpu-eager_pool_budget'],text=True).splitlines()[-1]
v=shlex.split(link);start=next(i for i,s in enumerate(v) if s.startswith('-Wl,-rpath'))
libs=v[start:v.index('&&',start)]
c+=['-x','none','-L/opt/rocm/lib','-lhipblas','-lhipblaslt']+[str(b/s) if not s.startswith('-') and not s.startswith('/') else s for s in libs]
print(shlex.join(c),flush=True);subprocess.run(c,check=True);subprocess.run([str(o)],check=True)
