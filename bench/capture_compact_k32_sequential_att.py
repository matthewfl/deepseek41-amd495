#!/usr/bin/env python3
"""One fixed native-runtime ATT diagnostic; no retries, source changes, or timing."""
import os,pathlib,json,hashlib,subprocess,fcntl,time
root=pathlib.Path.home()/'.cache/ds41-runs'; out=root/'compact-k32-sequential-att-v1';out.mkdir(exist_ok=True)
host=root/'compact-k32-sequential-host-v1';sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14'
provider=root/'iq2-gu-att/provider';aql=root/'prefill-gu-counters/provider'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
files=[host/'fixture',host/'baseline.hsaco',host/'production.hsaco',host/'reference.hsaco',pathlib.Path('/opt/rocm/lib/libamdhip64.so.7.2.53211'),pathlib.Path('/opt/rocm/lib/libhsa-runtime64.so.1.18.0'),provider/'librocprof-trace-decoder.so',aql/'libhsa-amd-aqlprofile64.so']
plan={'scope':'One q128 numerical-only native-runtime ATT capture, no timing or retry','pins':{str(f):sha(f) for f in files},'expected_dispatch_ids':[4,5,6],'per_kernel_matching_ordinal':1,'expected_WMMA_per_real_wave':{'baseline':5120,'gate':2560,'up':2560},'buffer_bytes':67108864,'selected_CU':1,'selected_SIMD':0,'failure_policy':'Stop on unsupported native ATT, overflow, incomplete decode, wrong module/runtime, or failed numerical oracle. No retry.','interpretation':'Recorded waves are not CTA counts; cadence and barriers are raw ticks, not wall fractions.'}
if '--plan-only' in __import__('sys').argv:
 (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(json.dumps(plan,indent=2));raise SystemExit
assert json.loads((out/'plan.json').read_text())==plan
lock=open(pathlib.Path.home()/'.cache/ds41-gpu.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
env=os.environ.copy()
for k in list(env):
 if k.startswith(('ROCP','HSA_TOOLS','ROCM_TOOL')) or k=='LD_PRELOAD':env.pop(k,None)
env.update(DS41_K32_NUMERICAL_ONLY='1',LD_LIBRARY_PATH=':'.join(map(str,[host,pathlib.Path('/opt/rocm/lib'),provider,aql,sdk/'lib'])))
cmd=['python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--att','true','--att-library-path',str(provider),'--att-target-cu','1','--att-simd-select','0','--att-buffer-size','67108864','--att-shader-engine-mask','1','--kernel-include-regex','mmb_iq2_selector_routed_glu_kernel<128, 128, 32, 64, 48, true>|compact_k32_sequential<(true|false)>','--kernel-iteration-range','1','--kernel-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out/'capture'),'--output-file','k32','--',str(host/'fixture'),'128']
gdb=out/'capture.gdb'
gdb.write_text('set pagination off\nset confirm off\nset auto-solib-add off\nset debuginfod enabled off\nset print thread-events off\ncatch load libhsa-runtime64.so\ncommands\nsilent\ninfo sharedlibrary\npython\nimport gdb,pathlib\npid=gdb.selected_inferior().pid\npathlib.Path('+repr(str(out/'loaded-runtime-maps.txt'))+').write_text(pathlib.Path("/proc/%d/maps"%pid).read_text())\nend\ncontinue\nend\nrun\n')
full=['timeout','240s','gdb','--batch','--return-child-result','-x',str(gdb),'--args']+cmd
(out/'command.json').write_text(json.dumps({'argv':full,'LD_LIBRARY_PATH':env['LD_LIBRARY_PATH']},indent=2)+'\n')
start=time.time()
with (out/'capture-driver.log').open('w') as log:r=subprocess.run(full,env=env,stdout=log,stderr=subprocess.STDOUT)
(out/'execution.json').write_text(json.dumps({'returncode':r.returncode,'elapsed_seconds':time.time()-start,'no_retry':True},indent=2)+'\n')
print(json.dumps({'returncode':r.returncode,'artifact':str(out)}));raise SystemExit(r.returncode)
