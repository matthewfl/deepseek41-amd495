#!/usr/bin/env python3
"""Prepare existing current-build four128K profile launchers. NEVER launches/builds."""
import argparse,pathlib,shutil,json,subprocess,hashlib
p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
bench=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1600');profile=bench/'cohort2048-two-pass-marker-profile-v2';baseline=bench/'cohort2048-two-pass-four128k-v1'
for name,src in [('server.toml',baseline/'server.toml'),('profile_clock.py',profile/'profile_clock.py'),('diagnostic_driver.py',baseline/'diagnostic_driver.py')]:shutil.copy2(src,out/name)
s=(profile/'launch.py').read_text().replace('cohort-prefill16k4','cohort-prefill128k4').replace('kernel-only fresh4x16K actual2048 profile; not128K goal qualification; runtime reused immutable source snapshot','fresh4x128K actual2048 full kernel+marker profile; unchanged policy; instrumented result not an unprofiled speedup claim')
s=s.replace('command=config.command(binary)',"env.pop('LUCE_DS41_PREFILL_ROSTER_DUMP_DIR',None)  # keep diagnostic readback OFF\ncommand=config.command(binary)")
(out/'launch.py').write_text(s)
s=(profile/'control.py').read_text().replace("'--context-tokens','16384'","'--context-tokens','131072'").replace("'--deadline','900'","'--deadline','3600'").replace("'control16k'","'control128k'").replace('short diagnostic complete; stop native server cleanly','four fresh128K profile complete; stop authenticated native cleanly')
(out/'control.py').write_text(s)
s=(profile/'analyze.py').read_text().replace('control16k','control128k').replace('cohort-prefill16k4','cohort-prefill128k4').replace('Actual four fresh16k prompts, instrumented synchronized2048 shared-arena serving path; not128kqualification','Actual four fresh128K prompts, instrumented synchronized2048 shared-arena path; profile overhead not yet quantified')
s=s.replace("r'copy|cpy|fill'","r'copy|cpy|fill|concat_outer1_uint4'")
(out/'analyze.py').write_text(s)
# Snapshot is an explicit later light-IO action after parent releases current GPU test.
(out/'snapshot.py').write_text('''import pathlib,json,hashlib,shutil,subprocess
out=pathlib.Path(__file__).resolve().parent
root=pathlib.Path('/home/llm-server/ds41-adaptive-runtime')
assert not subprocess.check_output(['git','diff','d39802f..HEAD','--','runtime'],cwd=root), 'runtime changed since Q2 production build: verify/rebuild paired artifacts before snapshot'
build=root/'build/server';runtime=out/'runtime';runtime.mkdir(exist_ok=False)
files={'ds41-server':build/'ds41-server','libggml.so.0':build/'runtime/deps/llama.cpp/ggml/src/libggml.so.0','libggml-base.so.0':build/'runtime/deps/llama.cpp/ggml/src/libggml-base.so.0','libggml-cpu.so.0':build/'runtime/deps/llama.cpp/ggml/src/libggml-cpu.so.0','libggml-hip.so.0':build/'runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0'}
receipt={'runtime_production_commit':'d39802f','verified_build_session':18685,'current_source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'files':{}}
for name,source in files.items():
 target=runtime/name;shutil.copy2(source.resolve(),target);receipt['files'][name]=hashlib.sha256(target.read_bytes()).hexdigest();target.chmod(0o555 if name=='ds41-server' else 0o444)
(out/'snapshot-receipt.json').write_text(json.dumps(receipt,indent=2)+'\\n')
print(out/'snapshot-receipt.json')
''')
# Verify the loader path without running the server; snapshot.py has NOT executed.
(out/'PLAN.json').write_text(json.dumps({'scope':'source preparation only; no build/GPU/launch/snapshot yet','runtime_production_commit':'d39802f','paired_build':18685,'context_capacity':401408,'slots':4,'member_rows':2048,'streams':4,'fresh_tokens_per_stream':131072,'driver_deadline_seconds':3600,'ready_deadline_seconds':900,'profile':['--kernel-trace','--marker-trace'],'capture_gating':'full trace chosen: existing binary has no position-qualified prefill Resume/Pause; collection-period is wall-clock only','offline_positions':[0,65536,126976,129024],'original_config_sha256':hashlib.sha256((baseline/'server.toml').read_bytes()).hexdigest(),'copied_config_sha256':hashlib.sha256((out/'server.toml').read_bytes()).hexdigest(),'commands_after_release':[['python3',str(out/'snapshot.py')],['python3',str(out/'launch.py')],['python3',str(out/'control.py')],['python3',str(out/'analyze.py')]],'note':'launch holds inherited GPU flock; controller runs concurrently in separate process. Stop only authenticated native. No 10min workload cap.'},indent=2)+'\n')
for q in out.glob('*.py'):compile(q.read_text(),str(q),'exec')
print(out/'PLAN.json')
