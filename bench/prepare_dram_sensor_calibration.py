#!/usr/bin/env python3
import pathlib,hashlib,json,subprocess,fcntl,os
repo=pathlib.Path(__file__).resolve().parents[1];old=pathlib.Path.home()/'.cache/ds41-runs/cache-request-domain-source';out=pathlib.Path.home()/'.cache/ds41-runs/dram-sensor-calibration-v1';out.mkdir(exist_ok=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
s=(repo/'bench/cache_request_domain_probe.cu').read_text();assert s[:s.index('int main(')]==(old/'probe.cu').read_text().split('int main(',1)[0]
(out/'probe.cu').write_text(s.split('int main(',1)[0]+(repo/'bench/dram_sensor_calibration_main.inc').read_text());cmd=['/opt/rocm/bin/hipcc','-O3','-std=c++17','--offload-arch=gfx1151','--save-temps',str(out/'probe.cu'),'-o',str(out/'probe')]
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with (out/'build.log').open('w') as log:subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=120,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'))
obj='/opt/rocm/llvm/bin/llvm-objcopy'
for name,path in [('baseline',old/'probe-hip-amdgcn-amd-amdhsa-gfx1151.out'),('candidate',out/'probe-hip-amdgcn-amd-amdhsa-gfx1151.out')]:subprocess.run([obj,'--dump-section',f'.text={out/name}.text',str(path)],check=True)
assert (out/'baseline.text').read_bytes()==(out/'candidate.text').read_bytes()
plan={'compile':cmd,'source_sha256':sha(out/'probe.cu'),'binary_sha256':sha(out/'probe'),'codeobject_sha256':sha(out/'probe-hip-amdgcn-amd-amdhsa-gfx1151.out'),'baseline_binary_sha256':sha(old/'probe'),'device_text_sha256':sha(out/'candidate.text'),'device_text_equal':True,'GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(json.dumps(plan,indent=2))
