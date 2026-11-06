#!/usr/bin/env python3
"""Host-only extraction of qualified Q_B operation; one fixed sensor protocol."""
from pathlib import Path
import json,hashlib,subprocess,fcntl
repo=Path(__file__).resolve().parents[1];old=Path.home()/'.cache/ds41-runs/qb-selector-gu-coexec-v2';out=old.parent/'qb-sensor-integral-v1';out.mkdir(exist_ok=False);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest();prior=json.loads((old/'plan.json').read_text());assert sha(old/'fixture.inc')==prior['host_sha256'];pulse=old.parent/'sensor-integral-pulse-v1/integral-analysis.json';assert json.loads(pulse.read_text())['gate_pass']
h=(old/'fixture.inc').read_text();qb=h[h.index(' constexpr int QM='):h.index(' hipEvent_t start,qdone')];qb=qb.replace('hipStream_t qb_stream=nullptr,join=nullptr;CK(hipStreamCreateWithFlags(&gu_stream,hipStreamNonBlocking));','hipStream_t qb_stream=nullptr;').replace('CK(hipStreamCreateWithFlags(&join,hipStreamNonBlocking));','')
head='''#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hipblas/hipblas.h>
#include <vector>
#include <algorithm>
#include <cmath>
#include <chrono>
#include <thread>
#include <stdexcept>
#include <cstdio>
#include <cstring>
#define CK(x) do{auto e=(x);if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}while(0)
struct Allocation{void*p=nullptr;Allocation(size_t n){CK(hipMalloc(&p,n));}~Allocation(){if(p)(void)hipFree(p);}};
int main(){try{
'''
body='''
 hipEvent_t a,b;CK(hipEventCreateWithFlags(&a,hipEventBlockingSync));CK(hipEventCreateWithFlags(&b,hipEventBlockingSync));
 auto mono=[](){return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch()).count();};
 auto verify=[&](const char*phase){std::vector<hip_bfloat16>v(qgold.size());CK(hipMemcpy(v.data(),qdy.p,v.size()*2,hipMemcpyDeviceToHost));if(memcmp(v.data(),qgold.data(),v.size()*2))throw std::runtime_error("QB fulloutput changed");printf("QB_FULL phase%s words%zu bitexact1\\n",phase,v.size());};
 verify("before");printf("QB_IDLE_BEFORE_BEGIN mono_ns%llu\\n",(unsigned long long)mono());fflush(stdout);std::this_thread::sleep_for(std::chrono::seconds(6));auto begin=mono();printf("QB_INTEGRAL_BEGIN mono_ns%llu\\n",(unsigned long long)begin);fflush(stdout);
 for(int i=0;i<8;i++){auto t0=mono();CK(hipEventRecord(a,qb_stream));for(int j=0;j<10;j++)dense();CK(hipEventRecord(b,qb_stream));CK(hipEventSynchronize(b));float ms;CK(hipEventElapsedTime(&ms,a,b));auto t1=mono();printf("QB_INTEGRAL_CALL index%d begin_ns%llu end_ns%llu gpu_ms%.9g wall_ms%.9g GEMMs10\\n",i,(unsigned long long)t0,(unsigned long long)t1,ms,double(t1-t0)*1e-6);fflush(stdout);if(i<7)std::this_thread::sleep_until(std::chrono::steady_clock::time_point(std::chrono::nanoseconds(begin+(i+1)*2000000000LL)));}
 printf("QB_IDLE_AFTER_BEGIN mono_ns%llu\\n",(unsigned long long)mono());fflush(stdout);std::this_thread::sleep_for(std::chrono::seconds(6));printf("QB_IDLE_AFTER_END mono_ns%llu\\n",(unsigned long long)mono());fflush(stdout);verify("after");
 auto immutable=[&](const char*name,void*ptr,const std::vector<hip_bfloat16>&gold){std::vector<hip_bfloat16>v(gold.size());CK(hipMemcpy(v.data(),ptr,v.size()*2,hipMemcpyDeviceToHost));if(memcmp(v.data(),gold.data(),v.size()*2))throw std::runtime_error("QB inputmutated");printf("QB_IMMUTABLE %s bytes%zu exact1\\n",name,v.size()*2);};immutable("weights",qdw.p,qw);immutable("input",qdx.p,qx);blas_ok(hipblasDestroy(handle));CK(hipEventDestroy(a));CK(hipEventDestroy(b));CK(hipStreamDestroy(qb_stream));printf("PASS QB_sensor_integral samequalifiedBF16operation CPU_FP64_full_output_immutable\\n");return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\\n",e.what());return 1;}}
'''
(out/'fixture.cpp').write_text(head+qb+body)
cmd=['/opt/rocm/llvm/bin/clang++','-x','hip','--offload-host-only','--rocm-path=/opt/rocm','-O3','-std=c++17','-D__HIP_PLATFORM_AMD__=1','-I/opt/rocm/include',str(out/'fixture.cpp'),'-L/opt/rocm/lib','-Wl,-rpath,/opt/rocm/lib','-lamdhip64','-lhipblas','-o',str(out/'fixture')]
pins={str(old/'fixture.inc'):sha(old/'fixture.inc'),str(pulse):sha(pulse)}
for f in [Path('/opt/rocm/lib/libamdhip64.so.7'),Path('/opt/rocm/lib/libhipblas.so.3'),Path('/opt/rocm/lib/librocblas.so.5'),Path('/opt/rocm/lib/libhipblaslt.so.1'),*Path('/opt/rocm/lib/rocblas/library').glob('*gfx1151*')]:pins[str(f)]=sha(f)
plan={'compile':cmd,'qualified_parent':str(old),'source_sha256':sha(out/'fixture.cpp'),'operation':'hipblasGemmEx TN BF16 W/X/Y F32 accumulation M32768 N2048 K1280; exact copiedbody','packets':8,'GEMMs_per_packet':10,'spacing_seconds':2,'idle_before_after_seconds':6,'nominal_tile_read_bytes_per_packet':26843545600,'nominal_bytes_are_not_DRAM':True,'pins':pins,'GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('SOURCE READY',out,flush=True)
with(Path.home()/'.cache/ds41-gpu.lock').open('a')as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with(out/'build.log').open('w')as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,timeout=60,check=True)
assert all(sha(f)==h for f,h in pins.items());plan['binary_sha256']=sha(out/'fixture');(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('COMPILE PASS hostonly/vendorpins unchanged',flush=True)
