#!/usr/bin/env python3
"""Compile the one-TU router screen against an existing native build; no model load."""
import argparse,pathlib,subprocess
p=argparse.ArgumentParser();p.add_argument('--library-root',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[1];a.output.mkdir(parents=True,exist_ok=True)
lib=a.library_root.resolve();hip=lib/'ggml-hip';binary=a.output.resolve()/'check_router_fusion'
compile=['g++','-std=c++17','-O2',str(root/'tests/runtime/check_router_fusion.cpp'),'-I'+str(root/'runtime/deps/llama.cpp/ggml/include'),'-L'+str(lib),'-L'+str(hip),'-Wl,-rpath,'+str(lib),'-Wl,-rpath,'+str(hip),'-lggml-hip','-lggml-base','-lggml','-o',str(binary)]
# Hold the shared lock across both build and run without a shell command string.
with open('/home/llm-server/.cache/ds41-gpu.lock','w') as lock:
 import fcntl
 fcntl.flock(lock,fcntl.LOCK_EX)
 subprocess.run(compile,check=True)
 with open(a.output/'results.csv','w') as out,open(a.output/'stderr.log','w') as err:subprocess.run([str(binary)],stdout=out,stderr=err,check=True)
print(a.output/'results.csv')
