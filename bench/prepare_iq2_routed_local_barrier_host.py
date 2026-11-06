#!/usr/bin/env python3
"""Host-only module runner preparation/link; device modules remain immutable."""
from pathlib import Path
import json,hashlib,re,shutil,subprocess,fcntl,os
cache=Path.home()/'.cache/ds41-runs';old=cache/'iq2-selector-scale-reuse-varying-v2';device=cache/'iq2-routed-local-barrier-compile-v1';out=cache/'iq2-routed-local-barrier-host-v2';out.mkdir(exist_ok=False);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();gate=json.loads((device/'compile-gate.json').read_text());assert gate['status'].startswith('PASS');p=json.loads((old/'plan.json').read_text());h=(old/'fixture.inc').read_text();assert sha(old/'fixture.inc')==p['fixture_sha256'];ref=old/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out';prod=device/'mmb-hip-amdgcn-amd-amdhsa-gfx1151.out';shutil.copy2(ref,out/'reference.hsaco');shutil.copy2(prod,out/'production.hsaco')
a=h.index('__global__ void control_decode(');b=h.index('static double event_ms',a);h=h[:a]+h[b:];h='#include <hip/hip_runtime.h>\n#include <vector>\n#include <cmath>\n#include <cstdint>\n#include <cstdlib>\n#include <limits>\n'+h
# Host-only, exact already compiled device kernels. All explicit args passed by address.
setup=r'''
 hipModule_t ref_module,prod_module;CK(hipModuleLoad(&ref_module,"REFERENCE_PATH"));CK(hipModuleLoad(&prod_module,"PRODUCTION_PATH"));
 hipFunction_t decoder,raw_gu,bf_gu,cached_gu,local_gu;
 CK(hipModuleGetFunction(&decoder,ref_module,"_Z14control_decodePKhPtii"));
 CK(hipModuleGetFunction(&raw_gu,ref_module,"RAW_NAME"));CK(hipModuleGetFunction(&bf_gu,ref_module,"BF_NAME"));
 CK(hipModuleGetFunction(&cached_gu,prod_module,"BASELINE_NAME"));CK(hipModuleGetFunction(&local_gu,prod_module,"CANDIDATE_NAME"));
 auto module_gu=[&](hipFunction_t fn,dim3 grid,const uint8_t*g,const uint8_t*u,const void*const*gp,const void*const*up,size_t eb,const uint16_t*x,float*d,uint16_t*dh,bool sf,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,float limit,const uint8_t*formats){
  void*args[]={&g,&u,&gp,&up,&eb,&x,&d,&dh,&sf,&src,&dst,&bounds,&desc,&M,&K,&limit,&formats};
  CK(hipModuleLaunchKernel(fn,grid.x,grid.y,grid.z,256,1,1,0,nullptr,args,nullptr));
 };
'''
s=(old/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.s').read_text();names=re.findall(r'\.type\s+(\S+),@function',s);raw=next(n for n in names if 'mmb_routed_glu_kernelILi128ELi128ELi32ELi64ELi48ELb1' in n);bf=next(n for n in names if 'mmb_routed_glu_kernelILi128ELi128ELi32ELi64ELi2ELb1' in n)
for a,b in {'REFERENCE_PATH':str(out/'reference.hsaco'),'PRODUCTION_PATH':str(out/'production.hsaco'),'RAW_NAME':raw,'BF_NAME':bf,'BASELINE_NAME':gate['baseline_name'],'CANDIDATE_NAME':gate['candidate_name']}.items():setup=setup.replace(a,b)
needle=' constexpr int E=8,K=5120,M=2304,N=8192;';assert needle in h;h=h.replace(needle,setup+needle)
a=h.index(' auto decode=[&]');b=h.index(' // Every expanded BF16',a);h=h[:a]+''' auto decode=[&]{for(int role=0;role<2;++role){const uint8_t*q=(const uint8_t*)(role?u.p:g.p);uint16_t*dest=(uint16_t*)(role?bu.p:bg.p);int rows=E*M,k=K;void*args[]={&q,&dest,&rows,&k};CK(hipModuleLaunchKernel(decoder,E*M,K/64,1,8,1,1,0,nullptr,args,nullptr));}};decode();CK(hipDeviceSynchronize());
'''+h[b:]
a=h.index(' auto launch=[&]');b=h.index(' auto full_equal=',a)
launch=r'''
 std::vector<const void*>gate_ptr(E),up_ptr(E);for(int e=0;e<E;e++){gate_ptr[e]=(const uint8_t*)g.p+size_t(e)*qb;up_ptr[e]=(const uint8_t*)u.p+size_t(e)*qb;}std::vector<uint8_t>formats(E,16);
 Allocation agp(E*8),aup(E*8),af(E);CK(hipMemcpy(agp.p,gate_ptr.data(),E*8,hipMemcpyHostToDevice));CK(hipMemcpy(aup.p,up_ptr.data(),E*8,hipMemcpyHostToDevice));CK(hipMemcpy(af.p,formats.data(),E,hipMemcpyHostToDevice));
 auto launch=[&](int arm,bool bf=false){hipFunction_t fn=bf?bf_gu:arm==0?raw_gu:arm==1?cached_gu:local_gu;
  auto gp=arm==0?(const void*const*)nullptr:(const void*const*)agp.p;auto up=arm==0?(const void*const*)nullptr:(const void*const*)aup.p;
  module_gu(fn,grid,(uint8_t*)(bf?bg.p:g.p),(uint8_t*)(bf?bu.p:u.p),gp,up,bf?size_t(M)*K*2:qb,(uint16_t*)x.p,(float*)(bf?reference.p:arm==0?base.p:arm==1?cand.p:ldsout.p),(uint16_t*)(bf?referenceh.p:arm==0?bh.p:arm==1?ch.p:ldsh.p),!hidden_only,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,10.f,arm==0?nullptr:(uint8_t*)af.p);
 };
 printf("MODULE_ROUTED explicit_args17 nonnull_pointer_arrays1 formats16 immutable_device_modules1 baseline_and_candidate_same_module1\n");
'''
h=h[:a]+launch+h[b:];h=h.replace('canonical_vs_cached_scale_selector','canonical_vs_local_barrier_selector').replace('canonical_vs_selector','canonical_vs_cached_selector')
needle=' hidden_check("after_timing");';assert h.count(needle)==1;h=h.replace(needle,' hidden_only=true;for(void*p:{bh.p,ch.p,referenceh.p,ldsh.p})CK(hipMemset(p,0xff,count*2));launch(0);launch(1);launch(2);launch(0,true);CK(hipDeviceSynchronize());\n'+needle)
# Pointer arrays and formats are additional immutable owners, checked before and after timing.
needle=' immutable(g.p,qg.data(),qg.size());';check=' auto pointer_immutable=[&](){std::vector<const void*>gp(E),up(E);std::vector<uint8_t>fmt(E);CK(hipMemcpy(gp.data(),agp.p,E*8,hipMemcpyDeviceToHost));CK(hipMemcpy(up.data(),aup.p,E*8,hipMemcpyDeviceToHost));CK(hipMemcpy(fmt.data(),af.p,E,hipMemcpyDeviceToHost));if(gp!=gate_ptr||up!=up_ptr||fmt!=formats)throw std::runtime_error("routed pointer/format mutated");puts("IMMUTABLE_ROUTED pointer_arrays_formats exact1");};\n';idx=h.index(needle);h=h[:idx]+check+h[idx:];h=h.replace(needle,' pointer_immutable();'+needle);h=h.replace('PASS canonical/global/cachedscale IQ2 GU','PASS canonical/cached/localbarrier IQ2 GU');(out/'fixture.cpp').write_text(h)
for f,hsh in p['DSO_hashes'].items():assert sha(f)==hsh;shutil.copy2(f,out/Path(f).name)
repo=Path(__file__).resolve().parents[1];ggml=repo/'runtime/deps/llama.cpp/ggml';cmd=['/opt/rocm/lib/llvm/bin/clang++','-x','hip','--cuda-host-only','--offload-arch=gfx1151','-O3','-std=c++17','-D__HIP_PLATFORM_AMD__','-I/opt/rocm/include','-I'+str(ggml/'src'),'-I'+str(ggml/'include'),str(out/'fixture.cpp'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'fixture')]
plan={'host_compile':cmd,'source_sha256':sha(out/'fixture.cpp'),'device_modules':{str(out/n):sha(out/n) for n in ['reference.hsaco','production.hsaco']},'DSO_hashes':{str(out/Path(f).name):sha(out/Path(f).name) for f in p['DSO_hashes']},'compile_gate':gate,'GPU_executed':False,'timing':'q128/q341,3s matched warmup,2xABBA >=1s/event window; >=1.2both followup gate'};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out,flush=True)
with(Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with(out/'host-build.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=60,check=True)
plan['binary_sha256']=sha(out/'fixture');(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('HOST ONLY terminal0; no GPU',flush=True)
