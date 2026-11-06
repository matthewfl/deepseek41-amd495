#!/usr/bin/env python3
"""Prepare/compile resource-only async pairedGU probe; never executes a GPU kernel."""
import argparse,json,pathlib,shlex,subprocess,fcntl,hashlib
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,default=pathlib.Path('/home/llm-server/ds41-adaptive-runtime/build/server'));p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--compile',action='store_true');a=p.parse_args();root=pathlib.Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
if (out/'plan.json').exists():raise SystemExit('Refuse prior plan overwrite')
e=next(x for x in json.loads((a.build/'compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'));original=pathlib.Path(e['file']);src=root/'bench/compact_gu_async_weight_ring_probe.cu';frozen=out/src.name;frozen.write_bytes(src.read_bytes());cmd=shlex.split(e['command']);cmd[cmd.index(str(original))]=str(frozen);cmd[cmd.index('-o')+1]=str(out/'probe.o');cmd+=['-I'+str(original.parent)];plan={'scope':'resource-only no hostlauncher or GPU execution','compile':cmd,'cwd':e['directory'],'source_sha256':hashlib.sha256(frozen.read_bytes()).hexdigest(),'physical_VGPR_gate':240,'private_gate':0,'LDS_gate':65536};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('PREPARED',out)
if a.compile:
 with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lease:
  fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with (out/'build.log').open('w') as log:subprocess.run(cmd,cwd=e['directory'],stdout=log,stderr=subprocess.STDOUT,timeout=180,check=True)
