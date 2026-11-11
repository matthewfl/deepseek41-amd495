#!/usr/bin/env python3
"""Prepare frozen Q2 palette module fixture from the existing canonical oracle."""
import argparse,hashlib,json,pathlib,shutil,subprocess
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('device',type=pathlib.Path);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();r=pathlib.Path(__file__).resolve().parents[1];d=a.device.resolve();out=a.output.resolve();out.mkdir(exist_ok=False);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
gate=json.loads((d/'compile-gate.json').read_text());assert gate['gate_PASS']
for f,h in gate['pins'].items():assert sha(pathlib.Path(f))==h
base=pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.out';assert sha(base)=='c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420'
for src,name in [(base,'baseline.hsaco'),(d/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.out','candidate.hsaco'),(r/'build/server/runtime/deps/llama.cpp/ggml/src/libggml-base.so.0','libggml-base.so.0')]:shutil.copyfile(src.resolve(),out/name)
s=(r/'bench/check_q2_xor_modules.cpp').read_text();s=s.replace('_ZN12_GLOBAL__N_120q2_xor_routed_kernel','_ZN12_GLOBAL__N_129q2_quad_palette_routed_kernel')
old='struct Allocation{void*p=nullptr;size_t bytes;explicit Allocation(size_t n):bytes(n){CK(hipMalloc(&p,n));}~Allocation(){hipFree(p);}Allocation(const Allocation&)=delete;};'
new='''struct Allocation{void*owner=nullptr,*p=nullptr;size_t bytes;explicit Allocation(size_t n):bytes(n){CK(hipMalloc(&owner,n+512));p=(char*)owner+256;CK(hipMemset(owner,0xa7,256));CK(hipMemset((char*)p+n,0xa7,256));}void guardcheck(){unsigned char a[256],b[256];CK(hipMemcpy(a,owner,256,hipMemcpyDeviceToHost));CK(hipMemcpy(b,(char*)p+bytes,256,hipMemcpyDeviceToHost));for(int i=0;i<256;++i)need(a[i]==0xa7&&b[i]==0xa7,"allocation guard changed");}~Allocation(){if(hipFree(owner)!=hipSuccess)std::abort();}Allocation(const Allocation&)=delete;};'''
assert old in s;s=s.replace(old,new)
s=s.replace('auto immutable=[&](){','auto immutable=[&](){for(auto*b:{&weights,&activation,&ids,&bd,&ds,&fmt,&ptr,&out0,&out1})b->guardcheck();')
(out/'fixture.cpp').write_text(s)
cmd=['/usr/bin/c++','-O3','-DNDEBUG','-std=c++17','-D__HIP_PLATFORM_AMD__=1','-I/opt/rocm/include','-I'+str(r/'runtime/deps/llama.cpp/ggml/include'),'-I'+str(r/'runtime/deps/llama.cpp/ggml/src'),str(out/'fixture.cpp'),str(out/'libggml-base.so.0'),'-lopenblas','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'fixture')]
with(out/'compile.log').open('w')as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
runner=(r/'bench/run_q2_xor_module_host.py').read_text().replace("p=pathlib.Path.home()/'.cache/ds41-runs/q2-xor-module-host-v1'",'p=pathlib.Path('+repr(str(out))+')')
runner=runner.replace('import pathlib,json,hashlib,os,subprocess,signal,re,time,statistics','import pathlib,json,hashlib,os,subprocess,signal,re,time,statistics,fcntl\nlease=(pathlib.Path.home()/".cache/ds41-gpu.lock").open("a");fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)')
runner=runner.replace("'-ex','run',","'-ex','set debuginfod enabled off','-ex','start','-ex','info proc mappings','-ex','continue',")
runner=runner.replace("log=p/f'{mode}-q{q}-gdb.log';start=time.time()", "log=p/f'{mode}-q{q}-gdb.log';assert not log.exists();start=time.time()")
runner=runner.replace("'full_pass':f'PASS fixed_Q2_down q{q} mode{mode}'in text", "'full_pass':f'PASS fixed_Q2_down q{q} mode{mode}'in text and 'exited normally' in text")
runner=runner.replace('ratio>=1.2','ratio>=1.25')
(out/'run.py').write_text(runner)
pins={str(f):sha(f)for f in [base,r/'bench/check_q2_xor_modules.cpp',r/'bench/run_q2_xor_module_host.py',out/'baseline.hsaco',out/'candidate.hsaco',out/'fixture.cpp',out/'libggml-base.so.0',out/'run.py']}
for f in ['/opt/rocm/lib/libamdhip64.so.7','/opt/rocm/lib/libhsa-runtime64.so.1']:pins[str(pathlib.Path(f).resolve())]=sha(pathlib.Path(f).resolve())
plan={'compile':cmd,'pins':pins,'binary_SHA256':sha(out/'fixture'),'q':[128,341],'GPU_execution':False,'numerical':'original independent full CPU canonical BF16 / FP64 and exact current F32 oracle, both sizes before timing; all allocation guard pairs, source snapshots and output poison/guards before/after','performance_gate':'at least1.25x both route counts, positive both ABBA rounds; no variants if failed','scope':'complete Q2down only; guards add4608bytes; no extra candidate owner, no model/FFN result'}
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out,flush=True)
