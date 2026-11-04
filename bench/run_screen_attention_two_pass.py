#!/usr/bin/env python3
"""Generate a bench-only three-pass candidate and the maintained padded kernel, no model."""
import argparse,json,pathlib,shlex,subprocess
p=argparse.ArgumentParser();p.add_argument('--build',required=True);p.add_argument('--output',required=True);p.add_argument('--run',action='store_true');a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[1];build=pathlib.Path(a.build).resolve();out=pathlib.Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
source=root/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn.cu';s=source.read_text()
def declaration(marker):
 start=s.index(marker);brace=s.index('{',start);depth=1;i=brace+1
 while depth:
  depth+=(s[i]=='{')-(s[i]=='}');i+=1
 return s[start:i]
struct=declaration('struct ds4_inverse_rope_params')+';'
rope=declaration('__device__ static __forceinline__ void ds4_apply_inverse_rope_pair(')
kernel=declaration('template <int HEAD_GROUPS = 1, bool MASKLESS_CAUSAL = false,')
# The production source supplies both explicit padding specializations.
assert 'int LDS_PAD = 0>' in kernel
assert 'staged_rows_major[KEYS * LDS_D]' in kernel
assert 'LDS_D / 2' in kernel
generated=out/'screen.hip.cpp';generated.write_text('#include "ggml-cuda/common.cuh"\n#include "ggml-cuda/mma.cuh"\nusing namespace ggml_cuda_mma;\n'+struct+'\n'+rope+'\n'+kernel+'\n'+(root/'bench/screen_attention_two_pass_kernels.cpp').read_text()+'\n'+(root/'bench/screen_attention_two_pass.cpp').read_text())
commands=json.loads((build/'compile_commands.json').read_text());c=next(x for x in commands if x['file'].endswith('/fattn.cu'));cmd=shlex.split(c['command']);cmd[cmd.index('-o')+1]=str(out/'screen.o');cmd[-1]=str(generated)
subprocess.run(cmd,cwd=build,check=True)
link=[cmd[0],'--offload-arch=gfx1151',str(out/'screen.o'),'-o',str(out/'screen'),'-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,/opt/rocm/lib'];subprocess.run(link,check=True)
if a.run:subprocess.run([str(out/'screen')],check=True)
