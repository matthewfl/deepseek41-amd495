#!/usr/bin/env python3
"""Current maintained stager, paired current backend versus native BIG prefetch."""
import ast,hashlib,json,os,pathlib,shlex,shutil,signal,subprocess,time
p=pathlib.Path.home()/'.cache/ds41-runs/native-raw-prefetch-production-isolated';build=pathlib.Path('/home/llm-server/ds41-adaptive-runtime/build/server');repo=build.parent.parent;records=[]
source=pathlib.Path(__file__).with_name('run_native_raw_prefetch.py').read_text().replace('run-completion.json','stager-completion.json');node=next(x for x in ast.parse(source).body if isinstance(x,ast.FunctionDef)and x.name=='run');exec(compile(ast.Module(body=[node],type_ignores=[]),'<shared-bounded-run>','exec'));signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
sha=lambda path:hashlib.sha256(path.read_bytes()).hexdigest()
# Snapshot exactly current paired backend and common archives; never rebuild root.
baseline=p/'baseline';candidate=p/'candidate';baseline.mkdir(exist_ok=True);candidate.mkdir(exist_ok=True)
for name in ['libggml.so.0.9.11','libggml-base.so.0.9.11','libggml-cpu.so.0.9.11']:
 src=build/'runtime/deps/llama.cpp/ggml/src'/name
 for dest in [baseline,candidate]:shutil.copy2(src,dest/name.split('.0.9.11')[0].__add__('.0'))
hip=build/'runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0.9.11';shutil.copy2(hip,baseline/'libggml-hip.so.0')
hiplink=shlex.split((pathlib.Path.home()/'.cache/ds41-runs/native-raw-prefetch-big-only/ninja-commands.txt').read_text().splitlines()[-2])[2:-2];hiplink[hiplink.index('-o')+1]=str(candidate/'libggml-hip.so.0');hiplink[next(i for i,x in enumerate(hiplink)if x.endswith('/mmb.cu.o'))]=str(p/'mmb-native-raw-prefetch.o');run('stager-hiplink',hiplink,cwd=build)
lines=(p/'stager-ninja-commands.txt').read_text().splitlines();compile=shlex.split(next(x for x in lines if 'check_stager_executor.cpp' in x and ' -c 'in x));oldobject=compile[compile.index('-o')+1];compile[compile.index('-o')+1]=str(p/'stager.o')
if '-MF'in compile:compile[compile.index('-MF')+1]=str(p/'stager.d')
link=shlex.split(lines[-1])[2:-2];link[link.index('-o')+1]=str(p/'stager');link=[str(p/'stager.o')if x==oldobject else x for x in link]
archives={}
for i,x in enumerate(link):
 if x.endswith('.a')and not pathlib.Path(x).is_absolute():
  src=build/x;dest=p/src.name;shutil.copy2(src,dest);link[i]=str(dest);archives[str(src)]={'sha256':sha(dest),'bytes':dest.stat().st_size}
receipt={'root_HEAD':subprocess.check_output(['git','rev-parse','HEAD'],cwd=repo,text=True).strip(),'compile':compile,'link':link,'archives':archives,'current_baseline_HIP_sha256':sha(hip),'candidate_HIP_sha256':sha(candidate/'libggml-hip.so.0'),'graph_source_sha256':sha(repo/'runtime/src/deepseek4/deepseek4_graph.cpp'),'fixture_source_sha256':sha(repo/'tests/runtime/prefill/check_stager_executor.cpp')};(p/'stager-plan.json').write_text(json.dumps(receipt,indent=2)+'\n');run('stager-compile',compile,cwd=build,limit=120);run('stager-link',link,cwd=build)
base=json.loads((pathlib.Path.home()/'.cache/ds41-runs/indexer-direct-topk-stager/candidate-env.json').read_text());base={k:v for k,v in base.items()if k.startswith(('LUCE_','GGML_','DS41_'))};base.update({'DS41_COHORT_FIXTURE':'1','DS41_COHORT_ROWS':'2048','DS41_COHORT_MEMBERS':'4','DS41_COHORT_TAIL':'6','DS41_COHORT_CANONICAL_ARENA':'1','LUCE_DS41_HC_SAME_CALL_BOUNDARY':'0','LUCE_DS41_RAW_RING_TAIL_SPANS':'1'});base.pop('DS41_HC_STAGER_CONTROL',None)
results=[]
for arm,lib in [('baseline',baseline),('candidate',candidate)]:
 dump=p/('stager-'+arm+'.bin');env=os.environ|base|{'LD_LIBRARY_PATH':str(lib)+':/opt/rocm/lib','DS41_COHORT_STATE_DUMP':str(dump)};(p/('stager-'+arm+'-env.json')).write_text(json.dumps({k:env[k]for k in base}|{'LD_LIBRARY_PATH':env['LD_LIBRARY_PATH'],'DS41_COHORT_STATE_DUMP':str(dump)},indent=2));cmd=['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','set print thread-events off','-ex','run','-ex','thread apply all bt 8','--args',str(p/'stager'),'2','3'];run('stager-'+arm,cmd,env=env,limit=90);log=(p/('stager-'+arm+'.log')).read_text();assert 'exited normally'in log;results.append({'arm':arm,'bytes':dump.stat().st_size,'sha256':sha(dump)})
assert results[0]['bytes']==results[1]['bytes']and results[0]['sha256']==results[1]['sha256'];(p/'stager-results.json').write_text(json.dumps({'complete_state_dump_exact':True,'arms':results,'scope':'actualcurrentgraph/common/provider; isolated16GiBfixturebank is NOTproductionadmission;4members2048+2048+6,mixedhot3,ratio2,cancel/restart/journals/state'},indent=2)+'\n');print('PASS maintained actual mixed stager fullstate exact')
