#!/usr/bin/env python3
"""Parent-approved serialized host build, actual pipeline oracles, one ATT."""
import pathlib,json,subprocess,os,hashlib,time
out=pathlib.Path('/home/llm-server/.cache/ds41-runs/native-packet-current1024-att');p=json.loads((out/'plan.json').read_text());env=dict(os.environ);env.update(p['environment']);records=[]
def run(cmd,name,limit,e):
 start=time.monotonic()
 with(out/(name+'.log')).open('w')as f:r=subprocess.run(cmd,env=e,stdout=f,stderr=subprocess.STDOUT,timeout=limit)
 records.append({'name':name,'returncode':r.returncode,'seconds':time.monotonic()-start});(out/'completion.json').write_text(json.dumps(records,indent=2)+'\n');assert r.returncode==0,name
run(p['compile'],'compile',60,env)
binary=pathlib.Path(p['compile'][-1]);ldd=subprocess.check_output(['ldd',str(binary)],env=env,text=True);assert 'not found'not in ldd and '/four128k-ring-spans-marker-profile-v1/runtime/libggml-hip.so.0' in ldd
libs={}
for name in ['libggml.so.0','libggml-base.so.0','libggml-hip.so.0']:
 f=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-ring-spans-marker-profile-v1/runtime')/name;libs[str(f)]=hashlib.sha256(f.read_bytes()).hexdigest()
(out/'library-identity.json').write_text(json.dumps({'ldd':ldd,'libraries':libs,'binary_sha256':hashlib.sha256(binary.read_bytes()).hexdigest()},indent=2)+'\n')
for flag in ['0','1']:
 e=dict(env,DS41_FFN_NATIVE_ATT_Q1024=flag);run(p['gdb'],'gdb-knob-'+flag,90,e);s=(out/('gdb-knob-'+flag+'.log')).read_text();assert 'exited normally' in s and s.count('NMSE=0 maxabs=0 bitexact=1')==3
 if flag=='1':assert 'expert0_routes=1024 native_experts=1 total_tokens=8192 unique_routes_checked=1' in s
run(p['profile'],'profile',120,env)
print('PASS host off/on numerical/replay and ATT driver normal0')
