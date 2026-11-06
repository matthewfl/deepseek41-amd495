#!/usr/bin/env python3
"""Prepare fixed maintained-stager three-arm qualification; no build/GPU."""
import pathlib,json,hashlib,shutil,os,subprocess
p=pathlib.Path.home()/'.cache/ds41-runs/cohort-prepare-timing-v1';sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest();gate=json.loads((p/'compile-gate.json').read_text())
for f,h in gate['private_pins'].items():assert sha(f)==h
candidate=pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/libggml-hip.so.0';assert candidate.is_file()
cd=p/'candidate-runtime';cd.mkdir(exist_ok=False)
for n in ['libggml.so.0','libggml-base.so.0','libggml-cpu.so.0']:shutil.copyfile(p/'runtime'/n,cd/n)
shutil.copyfile(candidate,cd/'libggml-hip.so.0')
base=json.loads((pathlib.Path.home()/'.cache/ds41-runs/indexer-direct-topk-stager/candidate-env.json').read_text());base={k:v for k,v in base.items()if k.startswith(('LUCE_','GGML_','DS41_'))};base.update(DS41_COHORT_FIXTURE='1',DS41_COHORT_ROWS='2048',DS41_COHORT_MEMBERS='4',DS41_COHORT_TAIL='6',DS41_COHORT_CANONICAL_ARENA='1',LUCE_DS41_HC_SAME_CALL_BOUNDARY='0',LUCE_DS41_RAW_RING_TAIL_SPANS='1');base.pop('DS41_HC_STAGER_CONTROL',None)
arms=[]
for name,lib,timing in [('baseline-off',p/'runtime','0'),('candidate-off',cd,'0'),('candidate-on',cd,'1')]:
 env=dict(base,LD_LIBRARY_PATH=str(lib)+':/opt/rocm/lib',LUCE_DS4_TIMING=timing,DS41_COHORT_STATE_DUMP=str(p/(name+'-state.bin')),OMP_NUM_THREADS='32',OPENBLAS_NUM_THREADS='32');ldd=subprocess.check_output(['ldd',str(p/'fixture')],env=dict(os.environ,**env),text=True);assert all(str(lib/n)in ldd for n in ['libggml.so.0','libggml-base.so.0','libggml-cpu.so.0','libggml-hip.so.0']);(p/(name+'-ldd.txt')).write_text(ldd)
 cmd=['timeout','--kill-after=5s','120s','gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','set print thread-events off','-ex','run','-ex','thread apply all bt 8','--args',str(p/'fixture'),'2','3'];arms.append({'name':name,'environment':env,'command':cmd})
plan={'scope':'maintained actual mixed cohort fixture,4members2048+2048+6,ratio2hot3,fullstate/cancel/restart/journals; synthetic notproductionadmission/modelquality','arms':arms,'pins':{**gate['private_pins'],str(candidate):sha(candidate),**{str(f):sha(f)for f in cd.iterdir()}},'assertions':['all3GDBnormalexit','all3fullstateSHA256equal','timingOFF emitsno wall/prepare summary','timingON eachwall has3group summaries andgroupcallssumwallcallsprepare','allengineaccountingvalid','statuspartial/cancelledpreserved','no rootbuild/source mutation'],'GPU_executed':False};(p/'qualification-plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('QUALIFICATION PLAN READY; noGPU',p)
