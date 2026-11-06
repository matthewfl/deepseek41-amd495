#!/usr/bin/env python3
"""Explicit, model-free GGML top-k ownership/capture comparison."""
import argparse, hashlib, json, pathlib, subprocess, sys
ROOT=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from gpu_lock import exclusive_gpu
p=argparse.ArgumentParser();p.add_argument('--run',action='store_true');p.add_argument('--runtime',required=True,type=pathlib.Path);p.add_argument('--output',required=True,type=pathlib.Path);a=p.parse_args()
if not a.run:p.error('explicit --run required: compiles and uses GPU')
a.output.mkdir(parents=True,exist_ok=True);a.runtime=a.runtime.resolve();binary=a.output.resolve()/'check-indexer-direct-topk'
compile=['/opt/rocm/bin/hipcc','-O2','-std=c++17','-UNDEBUG',str(ROOT/'bench/check_indexer_direct_topk.cpp'),'-I'+str(ROOT/'runtime/deps/llama.cpp/ggml/include'),'-I'+str(ROOT/'runtime/deps/llama.cpp/ggml/src'),'-L'+str(a.runtime),'-Wl,-rpath,'+str(a.runtime),'-Wl,-l:libggml.so.0','-Wl,-l:libggml-base.so.0','-Wl,-l:libggml-hip.so.0','-o',str(binary)]
run=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 6','--args',str(binary),'--run']
(a.output/'commands.json').write_text(json.dumps({'compile':compile,'run':run,'runtime_sha256':{f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in a.runtime.glob('*.so*')},'fixture_sha256':hashlib.sha256((ROOT/'bench/check_indexer_direct_topk.cpp').read_bytes()).hexdigest()},indent=2)+'\n')
with exclusive_gpu(inherit=True):
 with (a.output/'compile.log').open('w') as log:subprocess.run(compile,stdout=log,stderr=subprocess.STDOUT,timeout=120,check=True)
 with (a.output/'ldd.txt').open('w') as log:subprocess.run(['ldd',str(binary)],stdout=log,check=True)
 with (a.output/'gdb.log').open('w') as log:subprocess.run(run,stdout=log,stderr=subprocess.STDOUT,timeout=180,check=True)
