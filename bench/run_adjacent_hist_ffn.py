"""Bounded one-process GDB control under shared GPU flock."""
from pathlib import Path
import os,json,hashlib,subprocess,sys,signal,time,ast
root=Path(__file__).resolve().parents[1];main=Path('/home/llm-server/ds41-adaptive-runtime');p=Path('/home/llm-server/.cache/ds41-runs/adjacent-hist-ffn-v1')
plan=json.loads((p/'plan.json').read_text());pins=plan['pins'];pins[str(root/'bench/adjacent_hist_ffn.cpp')]=hashlib.sha256((root/'bench/adjacent_hist_ffn.cpp').read_bytes()).hexdigest();pins[str(p/'weights.inc')]=hashlib.sha256((p/'weights.inc').read_bytes()).hexdigest();pins[str(p/'fixture')]=hashlib.sha256((p/'fixture').read_bytes()).hexdigest()
payload=Path('/home/llm-server/.cache/ds41-runs/prefill-native-big-payloads')
for e in range(48):
 for s in range(6):
  f=payload/f'expert-{e}-{s}.bin';pins[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
(p/'run-pins.json').write_text(json.dumps(pins,indent=2))
env=dict(os.environ);env.update(json.loads((main.parent/'ds41-benchmarks/prefill1000/four128k-selector-prepare-timing-v1/launch-receipt.json').read_text())['environment']);env['LD_LIBRARY_PATH']=str(p/'lib')+':/opt/rocm/lib';env['DS41_FFN_NATIVE_DIR']=str(payload)
r=subprocess.run(['ldd','-r',str(p/'fixture')],env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True);(p/'ldd-r.log').write_text(r.stdout);assert r.returncode==0 and 'undefined symbol' not in r.stdout and 'not found' not in r.stdout
for n in ['ggml','ggml-base','ggml-hip']:assert str(p/'lib'/f'lib{n}.so.0') in r.stdout
sys.path.insert(0,str(main/'tools'));from gpu_lock import exclusive_gpu
# Reuse qualified descendant/PGID cleanup rather than release lock with a child alive.
s=(root/'bench/run_native_packed_bf16.py').read_text();node=next(n for n in ast.parse(s).body if isinstance(n,ast.FunctionDef) and n.name=='run');records=[]
# Shared helper uses pathlib namespace.
import pathlib
exec(compile(ast.Module(body=[node],type_ignores=[]),'<bounded-qualified-run>','exec'))
with exclusive_gpu():
 print('GPU_LOCK_ACQUIRED adjacent complete routed FFN',flush=True)
 for f,h in pins.items():assert hashlib.sha256(Path(f).read_bytes()).hexdigest()==h,f
 cmd=['gdb','-q','-batch','-ex','set pagination off','-ex','set confirm off','-ex','run','-ex','thread apply all bt','--args',str(p/'fixture'),str(p)]
 run('qualification',cmd,env=env,cwd=str(main),limit=300)
 log=(p/'qualification.log').read_text();assert 'exited normally' in log and 'IMMUTABLE all_compact_and_native_payloads=1 PASS=1' in log
 assert log.count('when=post_poison_replay')==4 and log.count('all16boundaryrows=1')==4 and log.count('RESULT layer=')==8
 print('\n'.join(x for x in log.splitlines() if x.startswith(('RESULT ','CHECK ','GRAPH ','GUARDS ','IMMUTABLE '))),flush=True)
 (p/'completion.json').write_text(json.dumps({'status':'PASS','gdb_normal_exit':True,'correctness':'all outputs, source immutability, all payloads, boundary guards, poison and replay','records':records},indent=2))
print('GPU_LOCK_RELEASED terminal0',flush=True)
