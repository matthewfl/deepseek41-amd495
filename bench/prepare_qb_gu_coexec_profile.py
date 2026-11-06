#!/usr/bin/env python3
"""One host-only trace derivative of qualified QB/GU v2; compile only."""
import pathlib,json,hashlib,subprocess,fcntl,os,shutil
p=pathlib.Path.home()/'.cache/ds41-runs/qb-selector-gu-coexec-v2';out=p.parent/'qb-selector-gu-coexec-profile-v1';out.mkdir(exist_ok=False);plan=json.loads((p/'plan.json').read_text());gate=json.loads((p/'compile-gate.json').read_text());sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest()
for f,h in gate['pins'].items():assert sha(f)==h
sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14';lib=sdk/'lib/librocprofiler-sdk-roctx.so.1';header=lib.resolve().parent.parent/'include/roctracer/roctx.h';assert header.exists()
h=(p/'fixture.inc').read_text().replace('#include <hipblas/hipblas.h>','#include <hipblas/hipblas.h>\n#include "'+str(header)+'"')
b=h.index(' sustained(0,3000,');e=h.index(' verify_packet(0);verify_packet(1);hidden_check("after_timing");',b)
h=h[:b]+''' roctxRangePushA("QB_GU_SERIAL_ONE_PACKET");packet(0);roctxRangePop();
 roctxRangePushA("QB_GU_CONCURRENT_ONE_PACKET");packet(1);roctxRangePop();
'''+h[e:];(out/'fixture.inc').write_text(h)
s=(p/'selector-gu.cu').read_text().replace(str(p/'fixture.inc'),str(out/'fixture.inc')).replace(str(p/'selector-codebooks.inc'),str(out/'selector-codebooks.inc'));(out/'selector-gu.cu').write_text(s)
for n in ['selector-codebooks.inc','libggml-base.so.0','libggml-hip.so.0']:shutil.copyfile(p/n,out/n)
cmd=[v.replace(str(p),str(out))for v in plan['compile']];link=[v.replace(str(p),str(out))for v in plan['link']]+[str(lib),'-Wl,-rpath,'+str(sdk/'lib')]
result={'scope':'one serial packet +one concurrent packet inside separate ROCTX ranges; all repaired v2 oracles retained; no warm/timing loop','compile':cmd,'link':link,'parent':str(p),'header':str(header),'header_sha256':sha(header),'roctx':str(lib),'roctx_sha256':sha(lib),'GPU_executed':False};(out/'plan.json').write_text(json.dumps(result,indent=2)+'\n')
with(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with(out/'build.log').open('w')as log:
  for c,t in [(cmd,300),(link,60)]:subprocess.run(c,cwd=out,stdout=log,stderr=subprocess.STDOUT,timeout=t,check=True,env=dict(os.environ,MAX_JOBS='32'))
print('PROFILE COMPILE DONE',out)
