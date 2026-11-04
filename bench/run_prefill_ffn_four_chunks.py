#!/usr/bin/env python3
"""Private current-operator prefill comparison; GPU execution requires --run."""
import argparse
from pathlib import Path
import subprocess
import os
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--lib-dir',type=Path,required=True)
p.add_argument('--output-dir',type=Path,required=True)
p.add_argument('--run',action='store_true')
p.add_argument('--sdk',type=Path,help='Optional selected-region SDK profile; timings are diagnostic')
a=p.parse_args();root=Path(__file__).resolve().parents[1];out=a.output_dir.resolve();out.mkdir(parents=True,exist_ok=True)
lib=a.lib_dir.resolve();hip=lib/'ggml-hip';binary=out/'prefill-ffn-four-chunks'
subprocess.run(['hipcc','-O3','-UNDEBUG','-DGGML_USE_HIP','--offload-arch=gfx1151','-std=c++20','-Iruntime/deps/llama.cpp/ggml/src','-Iruntime/deps/llama.cpp/ggml/include','bench/prefill_ffn_four_chunks.cpp','-L'+str(lib),'-L'+str(hip),'-Wl,-rpath,'+str(lib),'-Wl,-rpath,'+str(hip),'-lggml','-lggml-base','-lggml-hip','-o',str(binary)],cwd=root,check=True)
if a.run:
 env=os.environ.copy();env['LD_LIBRARY_PATH']=str(lib)+':'+str(hip)+':'+env.get('LD_LIBRARY_PATH','')
 command=[str(binary),'--run']
 if a.sdk:
  sdk=a.sdk.resolve();command=['/usr/bin/python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--kernel-trace','--marker-trace','true','--selected-regions','true','--selected-regions-ref-count','true','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out/'profile'),'--output-file','prefill-ffn','--',*command,'--profile']
  env.pop('LUCE_DS4_ROCTX',None);env.pop('LUCE_DS41_PROFILE_DECODE_ONLY',None)
 with (out/'results.log').open('w') as f:subprocess.run(['flock','-w120',str(Path.home()/'.cache/ds41-gpu.lock'),'timeout','180s',*command],cwd=root,stdout=f,stderr=subprocess.STDOUT,check=True,env=env)
 print((out/'results.log').read_text())
else:print('Compiled only:',binary)
