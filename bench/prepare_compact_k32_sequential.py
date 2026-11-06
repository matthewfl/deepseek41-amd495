#!/usr/bin/env python3
"""Prepare/compile one appended device TU. Never launches kernels or queries GPU."""
import argparse,hashlib,json,os,pathlib,shlex,subprocess
p=argparse.ArgumentParser();p.add_argument('--compile',action='store_true');a=p.parse_args();r=pathlib.Path(__file__).resolve().parents[1];b=pathlib.Path('/home/llm-server/ds41-adaptive-runtime/build/server');out=pathlib.Path.home()/'.cache/ds41-runs/compact-k32-sequential-v1';out.mkdir(exist_ok=True)
original=r/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';helper=r/'bench/compact_gu_k32_sequential.cuh';source=out/'mmb.cu';source.write_bytes(original.read_bytes()+('\n#include "'+str(helper)+'"\n').encode())
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
base=pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.out';dso=pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-qualification-v1/candidate/libggml-hip.so.0'
assert sha(base)=='c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420';assert sha(dso)=='d42af260b1ecea6d3c99787dcbe033967b2a4bd728daffbe7fb65cfe4bd0bef3'
e=next(x for x in json.load(open(b/'compile_commands.json'))if x['file'].endswith('/mmb.cu'));cmd=shlex.split(e['command']);cmd[cmd.index('-o')+1]=str(out/'mmb.o');cmd[cmd.index(e['file'])]=str(source);cmd+=['-I'+str(original.parent),'--save-temps=obj'];assert all(x in cmd for x in ['-DDS41_MMB_IQ2_PREFETCH','-DDS41_MMB_PAIRED_BM128','-DDS41_MMB_PAIRED_K16_LOOP','-DDS41_MMB_PAIRED_SHORT_A','-DDS41_MMB_Q2_PREFETCH'])
plan={'scope':'one fixed append-only TU compile/resource gate; no GPU execution','HEAD':subprocess.check_output(['git','rev-parse','HEAD'],cwd=r,text=True).strip(),'compile':cmd,'cwd':str(out),'baseline_ELF':str(base),'baseline_DSO':str(dso),'pins':{str(p):sha(p)for p in [original,helper,source,base,dso]},'resource_gate':'both candidate block256 wave32 LDS20480 private0/spills0; module API>=2blocks at256threads/dynamicshared0 vs currentselector1; no timing without root review'};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('PLAN',out,flush=True)
if a.compile:
 with (out/'build.log').open('w')as f:subprocess.run(cmd,cwd=out,stdout=f,stderr=subprocess.STDOUT,timeout=240,check=True,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'))
 assert all(sha(p)==h for p,h in plan['pins'].items());print('COMPILE terminal0, pins unchanged; no GPU',flush=True)
