#!/usr/bin/env python3
# Invoke only after the paired-ABI build, under the parent's exclusive GPU flock.
import json, os, pathlib, subprocess, time
root=pathlib.Path('/home/llm-server/ds41-adaptive-runtime')
out=pathlib.Path(__file__).resolve().parent
binary=root/'build/server/ds41-gpu-stager_executor'
cases=[('singleton-mixed',1,2048,3,{}),
       ('two-causal',2,512,0,{'DS41_COHORT_CONE':'1','LUCE_DS41_MONOLITHIC_PREFILL_FLASH':'1'}),
       ('three-engram',3,512,0,{'DS41_COHORT_ENGRAM':'1','LUCE_DS4_ENGRAM_DEVICE':'1'})]
results=[]
for name,count,rows,hot,extra in cases:
    env=os.environ.copy()
    for flag in ['DS41_COHORT_CONE','DS41_COHORT_ENGRAM']:env.pop(flag,None)
    env.update(DS41_COHORT_FIXTURE='1',DS41_COHORT_MEMBERS=str(count),DS41_COHORT_ROWS=str(rows),LUCE_DS4_PREFILL_ARENA_CHUNK_MB='0')
    env.update(extra)
    command=['gdb','-q','-batch','-ex','set auto-solib-add off','-ex','set debuginfod enabled off',
             '-ex','run','-ex','thread apply all bt 4','--args',str(binary),'2',str(hot)]
    start=time.monotonic()
    run=subprocess.run(command,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=180)
    (out/(name+'.log')).write_text(run.stdout)
    marker=f'PASS actual coordinator {count} initial distinct requests'
    normal=('exited normally' in run.stdout)
    passed=run.returncode==0 and normal and marker in run.stdout and 'Program received signal' not in run.stdout
    results.append(dict(case=name,members=count,rows=rows,hot=hot,seconds=time.monotonic()-start,passed=passed,normal_exit=normal))
    print(json.dumps(results[-1]),flush=True)
    (out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
    if not passed:raise SystemExit(f'{name} failed; see {out/(name+".log")}')
