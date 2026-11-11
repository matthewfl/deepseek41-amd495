#!/usr/bin/env python3
"""One fixed native-runtime ATT diagnostic; no retries, source changes, or timing."""
import os,pathlib,json,hashlib,subprocess,fcntl,time
root=pathlib.Path.home()/'.cache/ds41-runs'; out=root/'q2-quad-palette-att-v1';out.mkdir(exist_ok=True)
host=root/'q2-quad-palette-host-v1';sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14'
provider=root/'iq2-gu-att/provider';aql=root/'prefill-gu-counters/provider'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[host/'fixture',host/'baseline.hsaco',host/'candidate.hsaco',host/'libggml-base.so.0',pathlib.Path('/opt/rocm/lib/libamdhip64.so.7.2.53211'),pathlib.Path('/opt/rocm/lib/libhsa-runtime64.so.1.18.0'),provider/'librocprof-trace-decoder.so',aql/'libhsa-amd-aqlprofile64.so']
plan={'scope':'One q128 numerical-only exact Q2 quad-palette ATT capture; original timing gate remains FAIL','pins':{str(f):sha(f) for f in files},'expected_capture_count':2,'per_kernel_matching_ordinal':1,'expected_WMMA_per_real_wave':{'baseline':1152,'candidate':1152},'buffer_bytes':67108864,'selected_CU':1,'selected_SIMD':0,'failure_policy':'Stop on unsupported native ATT, overflow, incomplete decode, wrong module/runtime, or failed numerical oracle. No retry.','interpretation':'Recorded waves are not CTA counts; cadence and barriers are raw ticks, not wall fractions.'}
if '--plan-only' in __import__('sys').argv:
 (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(json.dumps(plan,indent=2));raise SystemExit
assert json.loads((out/'plan.json').read_text())==plan
assert not (out/'capture-driver.log').exists(), 'Refuse capture overwrite'
original=json.loads((host/'plan.json').read_text())
assert all(sha(pathlib.Path(f))==h for f,h in original['pins'].items())
locks=[open(x,'a') for x in [pathlib.Path.home()/'.cache/ds41-gpu.lock',pathlib.Path.home()/'llm-lab/run/suite.lock']]
for lock in locks:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy()
for k in list(env):
 if k.startswith(('ROCP','HSA_TOOLS','ROCM_TOOL','ATT_','DS41_','GGML_','LUCE_')) or k in ('LD_PRELOAD','LD_AUDIT'):env.pop(k,None)
env.update(OMP_NUM_THREADS='16',OPENBLAS_NUM_THREADS='16',LD_LIBRARY_PATH=':'.join(map(str,[host,pathlib.Path('/opt/rocm/lib'),provider,aql,sdk/'lib'])))
cmd=['python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--att','true','--att-library-path',str(provider),'--att-target-cu','1','--att-simd-select','0','--att-buffer-size','67108864','--att-shader-engine-mask','1','--kernel-include-regex','(mmb_routed_kernel|q2_quad_palette_routed_kernel)<128, 128, 32, 64, 42, false>','--kernel-iteration-range','1','--kernel-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out/'capture'),'--output-file','q2-palette','--',str(host/'fixture'),'128',str(host/'baseline.hsaco'),str(host/'candidate.hsaco'),'numerical']
gdb=out/'capture.gdb'
gdb.write_text('set pagination off\nset confirm off\nset auto-solib-add off\nset debuginfod enabled off\nset print thread-events off\ncatch load libhsa-runtime64.so\ncommands\nsilent\ninfo sharedlibrary\npython\nimport gdb,pathlib\npid=gdb.selected_inferior().pid\npathlib.Path('+repr(str(out/'loaded-runtime-maps.txt'))+').write_text(pathlib.Path("/proc/%d/maps"%pid).read_text())\nend\ncontinue\nend\nrun\n')
full=['timeout','--kill-after=5s','120s','gdb','--batch','--return-child-result','-x',str(gdb),'--args']+cmd
(out/'command.json').write_text(json.dumps({'argv':full,'LD_LIBRARY_PATH':env['LD_LIBRARY_PATH']},indent=2)+'\n')
start=time.time()
with (out/'capture-driver.log').open('w') as log:r=subprocess.run(full,env=env,stdout=log,stderr=subprocess.STDOUT)
(out/'execution.json').write_text(json.dumps({'returncode':r.returncode,'elapsed_seconds':time.time()-start,'no_retry':True},indent=2)+'\n')
assert all(sha(pathlib.Path(f))==h for f,h in plan['pins'].items()), 'capture input changed'
print(json.dumps({'returncode':r.returncode,'artifact':str(out)}));raise SystemExit(r.returncode)
