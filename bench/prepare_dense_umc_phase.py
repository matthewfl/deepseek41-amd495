#!/usr/bin/env python3
"""Prepare/build two dense phase children; never initialize a GPU or run children."""
import argparse,fcntl,hashlib,json,os,shlex,subprocess
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];MAIN=Path('/home/llm-server/ds41-adaptive-runtime')
p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--build',action='store_true');a=p.parse_args();out=a.output.resolve();out.mkdir(exist_ok=False)
libs=Path('/home/llm-server/.cache/ds41-runs/profile-128k-sizing-v1/lib')
def sha(p):return hashlib.file_digest(p.open('rb'),'sha256').hexdigest()
expected='02bcab3fbd4aaf120c1c37671a86a0238f11869e8fd08514f091f8cc09ed438c'
assert sha(libs/'libggml-hip.so.0')==expected
headers=['runtime/deps/llama.cpp/ggml/src/ggml-cuda/common.cuh','runtime/src/common/mandatory_workspace_bank.h']
for h in headers:assert sha(ROOT/h)==sha(MAIN/h)
e=next(x for x in json.loads((MAIN/'build/server/compile_commands.json').read_text())if x['file'].endswith('/mmb.cu'))
defs=[x for x in shlex.split(e['command'])if x.startswith('-D')and x!='-DNDEBUG']
ggml=ROOT/'runtime/deps/llama.cpp/ggml'
common=['/opt/rocm/bin/hipcc','--offload-arch=gfx1151',*defs,'-UNDEBUG','-O2','-std=c++17',str(ROOT/'bench/dense_umc_phase.cpp'),'-I'+str(ROOT/'bench'),'-I'+str(ROOT/'runtime/src'),'-I'+str(ROOT/'runtime/hip_compat'),'-I'+str(ROOT/'third_party/nlohmann/include'),'-I'+str(ggml/'include'),'-I'+str(ggml/'src'),'-I'+str(ggml/'src/ggml-cuda'),'-L'+str(libs),'-Wl,-rpath,'+str(libs),'-Wl,-l:libggml.so.0','-Wl,-l:libggml-base.so.0','-Wl,-l:libggml-hip.so.0','-L/opt/rocm/lib','-lhipblas','-lamdhip64']
commands={role:common+(['-DDS41_DENSE_OUTPUT_B']if role=='output_b'else[])+['-o',str(out/role)]for role in['query_b','output_b']}
pins={str(p):sha(p)for p in[ROOT/'bench/dense_umc_phase.cpp',ROOT/'bench/qb_workspace_control.h',*(ROOT/h for h in headers),*(libs/n for n in ['libggml.so.0','libggml-base.so.0','libggml-cpu.so.0','libggml-hip.so.0'])]}
plan={'status':'prepared; no GPU','commands':commands,'private_ABI_definitions':defs,'pins':pins,'installed_rocm_version':Path('/opt/rocm/.info/version').read_text().strip(),'handshake':'READY -> GO -> DONE -> ACK -> validate outside measurement; PASS after physical refund','scope':'actual GGML graph and isolated GEMM using same pool spans, synthetic weights/activations, controlled native/mapped owners, no model tuning'}
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
if a.build:
 with Path('/home/llm-server/.cache/ds41-gpu.lock').open('a')as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  for role,cmd in commands.items():
   with(out/(role+'-build.log')).open('w')as log:subprocess.run(['nice','-n','19',*cmd],cwd=e['directory'],stdout=log,stderr=subprocess.STDOUT,timeout=90,check=True)
   pins[str(out/role)]=sha(out/role)
 plan['status']='host compile PASS; no GPU'
 jobs=[]
 for role in commands:
  for mode in ['native','mapped']:
   jobs.append({'name':role+'_'+mode,'argv':[str(out/role),'--run'],'environment':{'LD_LIBRARY_PATH':str(libs)+':/opt/rocm/lib','OMP_NUM_THREADS':'1','OPENBLAS_NUM_THREADS':'1','DS41_QB_MAPPED':'1'if mode=='mapped'else'0'},'pins':pins,'phases':[{'name':role+'_'+mode+'_'+phase,'timeout_s':15}for phase in['graph','gemm']],'startup_timeout_s':90,'exit_timeout_s':30})
 (out/'jobs.json').write_text(json.dumps(jobs,indent=2)+'\n')
 (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(out/'plan.json')
