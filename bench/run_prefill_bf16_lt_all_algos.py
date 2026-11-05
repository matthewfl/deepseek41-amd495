#!/usr/bin/env python3
"""Prepare by default; --run locks compilation and one bounded shape experiment."""
import argparse,fcntl,hashlib,json,os,shlex,shutil,subprocess
from pathlib import Path
root=Path(__file__).resolve().parents[1]
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
p.add_argument('--role',choices=['q_a','q_b','out_b','out_a','shared_gu','shared_down','square'],required=True)
p.add_argument('--rows',type=int,choices=[1024,2048,4096,8192],required=True)
p.add_argument('--query-only',action='store_true');p.add_argument('--screen-seconds',type=float,default=30);p.add_argument('--run',action='store_true');a=p.parse_args()
assert 0<a.screen_seconds<=120
build=a.build.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
e=next(e for e in json.loads((build/'compile_commands.json').read_text()) if e['file'].endswith('/check_admitted_arena.cu'))
command=shlex.split(e['command']);command=['-O1' if x=='-O3' else x for x in command];command[command.index('-o')+1]=str(out/'bench.o');command[-1]=str(root/'bench/prefill_bf16_lt_all_algos.cu')
link=[command[0],'--offload-arch=gfx1151',str(out/'bench.o'),'-o',str(out/'lt-all-bf16'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lhipblas','-lhipblaslt','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib']
plan={'status':'source/preparation only','role':a.role,'N':a.rows,'screen_wall_seconds':a.screen_seconds,'query_only':a.query_only,'workspace_cap':256<<20,'build':command,'link':link,'source_sha256':hashlib.sha256((root/'bench/prefill_bf16_lt_all_algos.cu').read_bytes()).hexdigest(),'all_algorithms_before_filter':True,'precision':'BF16input/BF16output/F32compute','power_changes':False}
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
if not a.run:print('Prepared only:',out/'plan.json');raise SystemExit(0)
with (Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lib=build/'runtime/deps/llama.cpp/ggml/src'
 hashes={}
 for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:
  dst=out/src.name;shutil.copyfile(src.resolve(),dst);hashes[dst.name]=hashlib.sha256(dst.read_bytes()).hexdigest()
 with (out/'build.log').open('w') as f:
  subprocess.run(command,cwd=e['directory'],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
  subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
 env=dict(os.environ,LD_LIBRARY_PATH=str(out)+':/opt/rocm/lib',DS41_LT_SCREEN_SECONDS=str(a.screen_seconds))
 if a.query_only:env['DS41_LT_QUERY_ONLY']='1'
 with (out/'gdb.log').open('w') as f:subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'lt-all-bf16'),a.role,str(a.rows)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=240)
 plan.update(status='terminal0',libraries=hashes);(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
