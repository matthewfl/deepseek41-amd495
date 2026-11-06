#!/usr/bin/env python3
"""Authorized host-only fixed-count warmed ATT fixture; no GPU launch."""
import pathlib,json,subprocess,fcntl,hashlib,shutil,os
cache=pathlib.Path.home()/'.cache/ds41-runs';old=cache/'iq2-selector-codebook-gu-v2';out=cache/'iq2-selector-codebook-gu-att-v1';out.mkdir(exist_ok=False);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();p=json.loads((old/'plan.json').read_text());h=(old/'fixture.inc').read_text()
a=h.index(' auto sustained=');b=h.index(' hidden_check("after_timing");',a)
h=h[:a]+''' for(int arm=0;arm<2;arm++){printf("ATT_WARM_BEGIN arm%d calls256\\n",arm);for(int j=0;j<256;j++)launch(arm);CK(hipDeviceSynchronize());printf("ATT_WARM_END arm%d calls256 per_kernel_last258\\n",arm);}
 for(int arm=0;arm<2;arm++){printf("ATT_FINAL_BEGIN arm%d per_kernel259\\n",arm);launch(arm);CK(hipDeviceSynchronize());printf("ATT_FINAL_END arm%d per_kernel259\\n",arm);}
'''+h[b:]
(out/'fixture.inc').write_text(h);shutil.copyfile(old/'selector-codebooks.inc',out/'selector-codebooks.inc');source=(old/'selector-gu.cu').read_text().replace(str(old/'fixture.inc'),str(out/'fixture.inc')).replace(str(old/'selector-codebooks.inc'),str(out/'selector-codebooks.inc'));(out/'selector-gu.cu').write_text(source)
cmd=[v.replace(str(old),str(out)) for v in p['compile']];link=[v.replace(str(old),str(out)) for v in p['link']]
with(cache.parent/'ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for n in ['libggml-base.so.0','libggml-hip.so.0']:shutil.copyfile(old/n,out/n)
 with(out/'build.log').open('w') as log:
  subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));subprocess.run(link,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
# Extract section read-only directly fromELF.
import struct
def section(path,name):
 b=path.read_bytes();o=struct.unpack_from('<Q',b,40)[0];sz,n,ni=struct.unpack_from('<HHH',b,58);hs=[struct.unpack_from('<IIQQQQIIQQ',b,o+i*sz) for i in range(n)];x=hs[ni];strings=b[x[4]:x[4]+x[5]]
 for x in hs:
  if strings[x[0]:].split(b'\0',1)[0].decode()==name:return b[x[4]:x[4]+x[5]]
 raise AssertionError(name)
proof={}
for sec in ['.text','.note']:
 before=section(old/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out',sec);after=section(out/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out',sec);assert before==after;proof[sec]={'equal':True,'sha256':hashlib.sha256(after).hexdigest(),'bytes':len(after)}
plan={'compile':cmd,'link':link,'source_sha256':sha(out/'selector-gu.cu'),'fixture_sha256':sha(out/'fixture.inc'),'binary_sha256':sha(out/'fixture'),'codebooks_sha256':sha(out/'selector-codebooks.inc'),'DSO_hashes':{str(out/n):sha(out/n) for n in ['libggml-base.so.0','libggml-hip.so.0']},'device_sections_vs_frozen_v2':proof,'host_protocol':'two numerical calls/entrypoint;256 warmcalls/arm;one finalcall/arm; ordinal259 perentrypoint; all original oraclechecks','GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(json.dumps(plan,indent=2))
