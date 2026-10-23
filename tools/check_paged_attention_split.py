#!/usr/bin/env python3
"""Build/run model-free split-KV HIP fixture using an existing native build's flags/libs.
Caller must hold the DS41 GPU flock. Does not modify the reference build.
"""
import argparse,json,pathlib,shlex,subprocess
p=argparse.ArgumentParser();p.add_argument('--reference-build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--print-command',action='store_true');a=p.parse_args()
repo=pathlib.Path(__file__).resolve().parents[1]; build=a.reference_build.resolve();out=a.output.resolve();out.parent.mkdir(parents=True,exist_ok=True)
x=next(x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('fattn.cu'))
cmd=shlex.split(x['command']);cmd=cmd[:cmd.index('-o')]
# Replace only ggml includes, retaining external ROCm/rocWMMA configuration.
cmd=[('-I'+str(repo/'runtime/deps/llama.cpp/ggml'/v.split('/runtime/deps/llama.cpp/ggml/',1)[1])) if v.startswith('-I') and '/runtime/deps/llama.cpp/ggml/' in v else v for v in cmd]
libs=build/'runtime/deps/llama.cpp/ggml/src'
cmd+=['-UNDEBUG','-x','hip',str(repo/'tests/runtime/check_paged_attention_split.hip.cpp'),'-o',str(out),'-L'+str(libs/'ggml-hip'),'-L'+str(libs),'-lggml-hip','-lggml-base','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(libs/'ggml-hip')+':'+str(libs)]
if a.print_command: print(shlex.join(cmd))
else:
    subprocess.run(cmd,check=True);subprocess.run([str(out)],check=True)
