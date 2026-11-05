#!/usr/bin/env python3
import pathlib,json,subprocess,shlex,sys,os
root=pathlib.Path(__file__).resolve().parents[1];main=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');out=pathlib.Path.home()/'.cache/ds41-runs/qk-raw-prefetch';out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(main/'tools'));from gpu_lock import exclusive_gpu
subprocess.run([sys.executable,str(root/'bench/prepare_qk_raw_prefetch.py'),'--output',str(out/'fattn-ds41-two-pass.cuh')],check=True)
s=(main/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn.cu').read_text();marker='__device__ static __forceinline__ void ds4_apply_inverse_rope_pair(';start=s.index(marker);b=s.index('{',start);i=b+1;d=1
while d:d+=(s[i]=='{')-(s[i]=='}');i+=1
baseline=(main/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn-ds41-two-pass.cuh').read_text().replace('namespace ds4_prefill_two_pass {','namespace baseline_two_pass {')
src=out/'control.cu';src.write_text('#include "ggml-cuda/common.cuh"\n#include "ggml-cuda/mma.cuh"\n#include <hip/hip_bfloat16.h>\n'+s[start:i]+'\n'+baseline+'\n#include "'+str(out/'fattn-ds41-two-pass.cuh')+'"\n'+(root/'bench/qk_raw_prefetch_control.inc').read_text())
build=main/'build/server';entry=next(x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/fattn.cu'));cmd=shlex.split(entry['command']);cmd.append('-UNDEBUG');cmd[cmd.index('-o')+1]=str(out/'control.o');cmd[cmd.index(entry['file'])]=str(src)
with exclusive_gpu(inherit=True):
 with (out/'compile.log').open('w') as f:subprocess.run(cmd,cwd=entry['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180)
 subprocess.run([cmd[0],'--offload-arch=gfx1151',str(out/'control.o'),'-L/opt/rocm/lib','-lhipblas','-lamdhip64','-Wl,-rpath,/opt/rocm/lib','-o',str(out/'control')],check=True,timeout=45)
 if os.getenv('DS41_COMPILE_ONLY'):sys.exit(0)
 with (out/'run.log').open('w') as f:subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','--args',str(out/'control')],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
print(out)
