#!/usr/bin/env python3
"""Same qualified Native48 host/device: marker-scoped stage trace, not ABBA timing."""
import ast,hashlib,json,os,pathlib,re,signal,subprocess,time
p=pathlib.Path.home()/'.cache/ds41-runs/native-raw-prefetch-big-only-48';records=[]
# Reuse the qualified descendant/PGID cleanup without executing its driver body.
source=pathlib.Path(__file__).with_name('run_native_raw_prefetch.py').read_text().replace('run-completion.json','trace-completion-live.json');node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef)and x.name=='run');exec(compile(ast.Module(body=[node],type_ignores=[]),'<shared-bounded-run>','exec'))
signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14';frozen=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-ring-spans-marker-profile-v1/runtime')
for arm,lib in [('baseline',frozen),('candidate',p/'lib')]:
 env=os.environ.copy();env.update({'LD_LIBRARY_PATH':':'.join(map(str,[lib,pathlib.Path.home()/'.cache/ds41-runs/iq2-gu-att/provider',sdk/'lib',pathlib.Path('/opt/rocm/lib')])),'DS41_FFN_NATIVE_DIR':str(pathlib.Path.home()/'.cache/ds41-runs/prefill-native-big-payloads'),'DS41_FFN_NATIVE_ATT_Q1024':'0','DS41_FFN_EVENT_REPEATS':'3'});out=p/(arm+'-trace');out.mkdir(exist_ok=True)
 cmd=['python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--kernel-trace','--marker-trace','--selected-regions','true','--selected-regions-ref-count','true','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out),'--output-file','stages','--',str(p/'pipeline'),'--run','--profile'];(out/'plan.json').write_text(json.dumps({'argv':cmd,'environment':{k:env[k]for k in ['LD_LIBRARY_PATH','DS41_FFN_NATIVE_DIR','DS41_FFN_NATIVE_ATT_Q1024']},'binary_sha256':hashlib.sha256((p/'pipeline').read_bytes()).hexdigest(),'libhip_sha256':hashlib.sha256((lib/'libggml-hip.so.0').read_bytes()).hexdigest()},indent=2));run(arm+'-trace',cmd,env=env,limit=90)
(p/'trace-completion.json').write_text(json.dumps(records,indent=2)+'\n');print('Both traces normal0; stage durations remain instrumented')
