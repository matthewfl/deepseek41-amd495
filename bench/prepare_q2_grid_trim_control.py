#!/usr/bin/env python3
"""Prepare same-kernel ideal-grid-trim control, retaining full original oracles."""
import argparse,hashlib,json,pathlib,shutil,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();p=a.output.resolve();p.mkdir(exist_ok=False)
old=pathlib.Path.home()/'.cache/ds41-runs/q2-quad-palette-host-v1';prior=json.loads((old/'plan.json').read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for name in ['fixture.cpp','baseline.hsaco','libggml-base.so.0']:
 f=old/name;assert sha(f)==prior['pins'][str(f)]
shutil.copyfile(old/'baseline.hsaco',p/'baseline.hsaco');shutil.copyfile(old/'baseline.hsaco',p/'candidate.hsaco');shutil.copyfile(old/'libggml-base.so.0',p/'libggml-base.so.0')
s=(old/'fixture.cpp').read_text()
s=s.replace('_ZN12_GLOBAL__N_129q2_quad_palette_routed_kernelILi128ELi128ELi32ELi64ELi42ELb0EEEvPKhPKPKvmPKtPfPtbPKiSC_SC_PKjiiS2_','_ZN12_GLOBAL__N_117mmb_routed_kernelILi128ELi128ELi32ELi64ELi42ELb0EEEvPKhPKPKvmPKtPfPtbPKiSC_SC_PKjiiS2_')
needle='desc.push_back(UINT32_MAX);std::vector<uint8_t>formats'
assert s.count(needle)==1;s=s.replace(needle,'desc.push_back(UINT32_MAX);const unsigned tight_grid=desc.size();desc.resize(769,UINT32_MAX);printf("GRID_CONTROL full769 tight%u actualDescriptors%d sameKernel1 sameOwners1\\n",tight_grid,E*((Q+127)/128));std::vector<uint8_t>formats')
needle='fn[arm],M/128,desc.size(),1,256';assert s.count(needle)==1;s=s.replace(needle,'fn[arm],M/128,arm? tight_grid:unsigned(desc.size()),1,256')
s=s.replace('PASS fixed_Q2_down','PASS fixed_Q2_grid_trim').replace('guards1 sentinels2 affine_min1','guards1 sentinelGrid769 affine_min1')
(p/'fixture.cpp').write_text(s)
cmd=[v.replace(str(old),str(p))for v in prior['compile']];t=time.monotonic()
with(p/'compile.log').open('w')as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=45)
pins={str(f):sha(f)for f in [p/'fixture.cpp',p/'fixture',p/'baseline.hsaco',p/'candidate.hsaco',p/'libggml-base.so.0',pathlib.Path('/opt/rocm/lib/libamdhip64.so.7.2.53211'),pathlib.Path('/opt/rocm/lib/libhsa-runtime64.so.1.18.0')]}
(p/'plan.json').write_text(json.dumps({'scope':'same current c382 Q2 down with identical real descriptors/weights/inputs; fixedY769 vs nearly trimmed Y10/26; synthetic data, not fullserver roster; ideal trimming excludes GPU count retrieval and scheduling costs','pins':pins,'compile':cmd,'compile_seconds':time.monotonic()-t,'binary_SHA256':sha(p/'fixture'),'q':[128,341],'gates':['Full unchanged CPUdecoded/FP64/F32 and poison/guards/immutability before and after each run.','At least1.20x bothq, bothABBAroundspositive before any dynamic scheduler prototype; otherwise close this lead.','No server speedup or hard upper bound inferred from a synthetic sparse roster.'],'GPU_execution':False},indent=2)+'\n')
runner=(old/'run.py').read_text().replace(str(old),str(p)).replace('PASS fixed_Q2_down','PASS fixed_Q2_grid_trim').replace('ratio>=1.25','ratio>=1.20')
(p/'run.py').write_text(runner);print(p)
