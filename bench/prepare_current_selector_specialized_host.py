#!/usr/bin/env python3
"""Prepare/build a guarded module-only host; never launch GPU work."""
import argparse, hashlib, json, pathlib, shutil, subprocess
ap=argparse.ArgumentParser(description=__doc__)
ap.add_argument('artifact',type=pathlib.Path)
ap.add_argument('--output',required=True,type=pathlib.Path)
ap.add_argument('--compile',action='store_true')
a=ap.parse_args();root=pathlib.Path(__file__).resolve().parents[1];p=a.artifact.resolve();out=a.output.resolve();out.mkdir(exist_ok=False)
plan=json.loads((p/'plan.json').read_text());gate=json.loads((p/'resource-gate.json').read_text())
assert plan['current_selector_both_arms'] and gate['candidate_private_bytes']==0
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
device=p/'control.o.0.hipv4-amdgcn-amd-amdhsa--gfx1151'
assert sha(device)==gate['device_sha256'];shutil.copyfile(device,out/'kernel.hsaco')
lib=root/'build/server/runtime/deps/llama.cpp/ggml/src/libggml-base.so.0';shutil.copyfile(lib.resolve(),out/lib.name)
s=(p/'host.inc').read_text();start=s.index('__global__');end=s.index('static float probe_event',start);s=s[:start]+s[end:]
s='#include <hip/hip_runtime.h>\n#include <cmath>\n#include <chrono>\n#include <cstdlib>\n'+s
old='struct ProbeBuffer{void*p;ProbeBuffer(size_t n){PCHECK(hipMalloc(&p,n));}~ProbeBuffer(){hipFree(p);}};'
new='''struct ProbeBuffer{
 void *owner,*p;size_t n;
 ProbeBuffer(size_t bytes):n(bytes){PCHECK(hipMalloc(&owner,n+512));p=(char*)owner+256;PCHECK(hipMemset(owner,0xa7,256));PCHECK(hipMemset((char*)p+n,0xa7,256));}
 void check()const{unsigned char a[256],b[256];PCHECK(hipMemcpy(a,owner,256,hipMemcpyDeviceToHost));PCHECK(hipMemcpy(b,(char*)p+n,256,hipMemcpyDeviceToHost));for(int i=0;i<256;++i)if(a[i]!=0xa7||b[i]!=0xa7)throw std::runtime_error("buffer guard changed");}
 ~ProbeBuffer(){if(hipFree(owner)!=hipSuccess)std::abort();}
};
static void snapshot(const ProbeBuffer&b,const void*reference){std::vector<unsigned char> v(b.n);PCHECK(hipMemcpy(v.data(),b.p,b.n,hipMemcpyDeviceToHost));if(memcmp(v.data(),reference,b.n))throw std::runtime_error("input snapshot changed");}
'''
assert old in s;s=s.replace(old,new)
s=s.replace('setvbuf(stdout,nullptr,_IONBF,0);','''setvbuf(stdout,nullptr,_IONBF,0);
 hipModule_t module;hipFunction_t baseline,candidate;
 PCHECK(hipModuleLoad(&module,"'''+str(out/'kernel.hsaco')+'''"));
 PCHECK(hipModuleGetFunction(&baseline,module,"_Z15baseline_gu_rawPKhS0_PKtPKiPfS5_ii"));
 PCHECK(hipModuleGetFunction(&candidate,module,"compact_gu_wave_specialized_probe"));
''',1)
s=s.replace('for(int tail: {128,97,64})','for(int tail: {97,64,128})')
start=s.index(' auto base=');end=s.index(' base();next();',start)
s=s[:start]+''' auto launch=[&](bool c){void*gp=g.p,*up=u.p,*xp=x.p,*ip=dids.p,*og=c?cg.p:bg.p,*ou=c?cu.p:bu.p;int nc=N,ar=M;void*args[]={&gp,&up,&xp,&ip,&og,&ou,&nc,&ar};PCHECK(hipModuleLaunchKernel(c?candidate:baseline,E,1,1,c?384:256,1,1,0,nullptr,args,nullptr));};
 auto base=[&]{launch(false);};auto next=[&]{launch(true);};
 auto owners=[&]{for(auto*b:{&g,&u,&x,&dids,&bg,&bu,&cg,&cu})b->check();snapshot(g,hg.data());snapshot(u,hu.data());snapshot(x,hx.data());snapshot(dids,ids.data());};
'''+s[end:]
s=s.replace('hipMemset(p,0,words*4)','hipMemset(p,0xff,words*4)')
s=s.replace('if(!std::isfinite(cv[i]))throw std::runtime_error("nonfinite");', '''if((i/M)%NP<size_t(N)){if(!std::isfinite(cv[i])||!std::isfinite(bv[i]))throw std::runtime_error("nonfinite/unwritten");}else{uint32_t a,b;memcpy(&a,&bv[i],4);memcpy(&b,&cv[i],4);if(a!=0xffffffffu||b!=0xffffffffu)throw std::runtime_error("tail overwritten");}''')
s=s.replace(' if(N!=128)continue;', ''' owners();printf("PASS owners N%d guards=1 input_snapshots=1\\n",N);
 if(N!=128||std::getenv("DS41_NUMERICAL_ONLY"))continue;''')
start=s.index(' for(auto f:{');end=s.index(' float bm=',start)
s=s[:start]+''' for(auto f:{baseline,candidate}){int regs,shared,local;PCHECK(hipFuncGetAttribute(&regs,HIP_FUNC_ATTRIBUTE_NUM_REGS,f));PCHECK(hipFuncGetAttribute(&shared,HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES,f));PCHECK(hipFuncGetAttribute(&local,HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES,f));printf("RESOURCE %s regs%d shared%d private%d\\n",f==baseline?"baseline":"candidate",regs,shared,local);if(local)throw std::runtime_error("private allocation");}
 for(int arm=0;arm<2;++arm){auto start=std::chrono::steady_clock::now();do{probe_event(arm?std::function<void()>(next):std::function<void()>(base),8);}while(std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<3.);}
'''+s[end:]
s=s.replace('150/bm','1000/bm').replace('150/nm','1000/nm')
s=s.replace('float ms=probe_event(arm?', 'float ms=probe_event(arm?')
# Keep windows long even if calibration clocks differ: repeat same batches and
# combine event durations, without adding correctness readbacks inside timing.
s=s.replace('times[arm].push_back(ms);printf(','''int batches=1;double total=ms*reps[arm];while(total<1000.){total+=probe_event(arm?std::function<void()>(next):std::function<void()>(base),reps[arm])*reps[arm];++batches;}ms=total/(batches*reps[arm]);times[arm].push_back(ms);printf(''')
s=s.replace('w,arm,reps[arm],ms,ms*reps[arm]', 'w,arm,batches*reps[arm],ms,total')
s=s.replace(' }\n printf("PASS all rawGU', ''' owners();base();next();PCHECK(hipDeviceSynchronize());
 for(int role=0;role<2;++role){PCHECK(hipMemcpy(bv.data(),role?bu.p:bg.p,words*4,hipMemcpyDeviceToHost));PCHECK(hipMemcpy(cv.data(),role?cu.p:cg.p,words*4,hipMemcpyDeviceToHost));if(memcmp(bv.data(),cv.data(),words*4))throw std::runtime_error("post-timing mismatch");}
 owners();printf("PASS post_timing_outputs_and_owners=1\\n");
 }
 printf("PASS all rawGU''')
(out/'host.cpp').write_text(s)
flags=[x for x in plan['compile'] if x.startswith(('-I','-D'))]
cmd=['/opt/rocm/bin/hipcc','-O3','-std=c++17',*flags,str(out/'host.cpp'),'-L'+str(out),'-l:libggml-base.so.0','-Wl,-rpath,'+str(out),'-o',str(out/'fixture')]
receipt={'command':cmd,'GPU_execution':False,'pins':{str(q):sha(q) for q in [out/'kernel.hsaco',out/lib.name,out/'host.cpp']},'scope':'module-only frozen paired kernels; N97/64/128 before timing; guards/snapshots; original FP64 gate; >=1s event windows, ABBA twice'}
(out/'host-plan.json').write_text(json.dumps(receipt,indent=2)+'\n')
if a.compile:
 with (out/'build.log').open('w') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
print(out/'host-plan.json')
