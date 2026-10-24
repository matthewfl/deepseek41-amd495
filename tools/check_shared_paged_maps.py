#!/usr/bin/env python3
"""Build/run bounded map CPU and actual upload screens against an existing native build."""
import argparse, fcntl, pathlib, subprocess
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
r=pathlib.Path(__file__).resolve().parents[1]; b=a.build.resolve();o=a.output.resolve();o.mkdir(parents=True,exist_ok=True)
base=['g++','-std=c++17','-O3','-DLUCE_DS4_PLAN_ONLY','-I'+str(r/'runtime/src')]
cache=str(r/'runtime/src/deepseek4/deepseek4_paged_cache.cpp')
with open('/home/llm-server/.cache/ds41-gpu.lock','w') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 subprocess.run(base+[str(r/'tests/runtime/check_shared_map_ranges.cpp'),cache,'-o',str(o/'ranges')],check=True)
 subprocess.run([str(o/'ranges')],check=True)
 libs=b/'runtime/deps/llama.cpp/ggml/src'
 cmd=base+['-D__HIP_PLATFORM_AMD__','-I/opt/rocm/include','-I'+str(r/'runtime/deps/llama.cpp/ggml/include'),'-I'+str(r/'runtime/deps/llama.cpp/ggml/src/ggml-cuda'),str(r/'tests/runtime/screen_paged_map_upload.cpp'),cache]
 for d in (libs/'ggml-hip',libs):cmd+=['-L'+str(d),'-Wl,-rpath,'+str(d)]
 cmd+=['-lggml-hip','-lggml','-lggml-base','-L/opt/rocm/lib','-lamdhip64','-pthread','-o',str(o/'upload')]
 subprocess.run(cmd,check=True)
 with open(o/'upload.csv','w') as log:subprocess.run([str(o/'upload')],stdout=log,check=True)
