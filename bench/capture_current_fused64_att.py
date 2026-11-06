#!/usr/bin/env python3
"""Prepared only: run after parent releases the full benchmark window. No build."""
import argparse,pathlib,json,os,subprocess,hashlib
p=argparse.ArgumentParser();p.add_argument('--run-after-parent-release',action='store_true');a=p.parse_args()
if not a.run_after_parent_release:raise SystemExit('Prepared capture only; explicit parent window release required.')
run=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-ring-spans-marker-profile-v1')
for name in ['launcher-result.json','control-result.json']:
 result=json.loads((run/name).read_text());assert result['returncode']==0,(name,result)
pid=json.loads((run/'control-result.json').read_text())['native_pid']
assert not pathlib.Path('/proc',str(pid)).exists(),'native PID still exists; parent must resolve identity'
base=pathlib.Path('/home/llm-server/.cache');sdk=base/'ds41-sdk-attach-7.14';provider=base/'ds41-runs/iq2-gu-att/provider';out=base/'ds41-runs/current-production-fused64-att';assert not out.exists();out.mkdir()
binary=base/'ds41-runs/ds41-fused64-integration/operator-2048/check';assert binary.exists()
env=dict(os.environ);env.update(json.loads((run/'launch-receipt.json').read_text())['environment']);env['LD_LIBRARY_PATH']=f'{run}/runtime:{provider}:{base}/ds41-runs/prefill-gu-counters/provider:{sdk}/lib:/opt/rocm/lib';env['GGML_CUDA_DS41_PREFILL_FUSED64']='1'
for key in ['LUCE_DS41_FINAL_SELECTION_CAPTURE_DIR','LUCE_DS41_INDEXER_CAPTURE_DIR','LUCE_DS41_DENSE_CAPTURE_DIR','LUCE_DS41_FFN_ROSTER_CAPTURE_DIR','LUCE_DS4_ROCTX','LUCE_DS4_PROFILE']:env.pop(key,None)
cmd=['flock','-w60',str(base/'ds41-gpu.lock'),'timeout','120','python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--att','true','--att-library-path',str(provider),'--att-target-cu','1','--att-simd-select','0','--att-buffer-size','67108864','--att-shader-engine-mask','1','--kernel-include-regex',r'^ds41_prefill_fused64::kernel\(','--kernel-iteration-range','1','--kernel-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(out),'--output-file','fused64','--',str(binary),'--run']
manifest={'command':cmd,'binary':str(binary),'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest(),'frozen_runtime_snapshot':json.loads((run/'snapshot-receipt.json').read_text()),'scope':'first full512-selection synthetic late-ratio2 T2048 actualGGML forward+inverse operator; not actual captured model selections','library_path':env['LD_LIBRARY_PATH']};(out/'plan.json').write_text(json.dumps(manifest,indent=2)+'\n')
with(out/'driver.log').open('w')as f:r=subprocess.run(cmd,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=130)
(out/'result.json').write_text(json.dumps({'returncode':r.returncode})+'\n');raise SystemExit(r.returncode)
