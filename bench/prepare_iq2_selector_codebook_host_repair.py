#!/usr/bin/env python3
"""New host-only oracle/duration repair. Frozen first compile remains untouched."""
import pathlib,json,subprocess,fcntl,hashlib,shutil,os
cache=pathlib.Path.home()/'.cache/ds41-runs';old=cache/'iq2-selector-codebook-gu-v1';out=cache/'iq2-selector-codebook-gu-v2';out.mkdir(exist_ok=True);sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();p=json.loads((old/'plan.json').read_text());h=(old/'fixture.inc').read_text();h=h.replace('(uint32_t*)de.p,M,K,10.f);','(uint32_t*)de.p,M,K,10.f);') # no device/source policy change
needle='(uint32_t*)de.p,M,K,10.f);'
# BF16 operand reference must honor requested output plane rather than hardcode F32.
oldcall='(float*)reference.p,(uint16_t*)referenceh.p,true,(int*)ds.p';assert h.count(oldcall)==1;h=h.replace(oldcall,'(float*)reference.p,(uint16_t*)referenceh.p,!hidden_only,(int*)ds.p')
a=h.index(' launch(0);launch(1);launch(0,true);');b=h.index(' std::vector<float>actual(count);',a)
new='''
 auto hidden_check=[&](const char*phase){full_equal(bh.p,ch.p,count*2,"canonical_vs_selector_full_hidden");full_equal(bh.p,referenceh.p,count*2,"hidden_vs_CPUdecoded_BF16_GEMM");std::vector<uint16_t>v(count);CK(hipMemcpy(v.data(),ch.p,count*2,hipMemcpyDeviceToHost));size_t nz=0;for(uint16_t x:v){if((x&0x7f80)==0x7f80)throw std::runtime_error("hidden NaN/Inf or poison");nz+=(x&0x7fff)!=0;}if(!nz)throw std::runtime_error("zero hidden signal");printf("CHECK hidden_phase%s words%zu finite1 nonzero%zu no_NaN_poison1\\n",phase,count,nz);};
 for(void*p:{base.p,cand.p,reference.p})CK(hipMemset(p,0xff,count*4));
 launch(0);launch(1);launch(0,true);CK(hipDeviceSynchronize());full_equal(base.p,cand.p,count*4,"canonical_vs_selector_F32_poisoned");full_equal(base.p,reference.p,count*4,"F32_vs_CPUdecoded_BF16_GEMM_poisoned");
 hidden_only=true;for(void*p:{bh.p,ch.p,referenceh.p})CK(hipMemset(p,0xff,count*2));launch(0);launch(1);launch(0,true);CK(hipDeviceSynchronize());hidden_check("before_timing");
''';h=h[:a]+new+h[b:]
h=h.replace('auto immutable=[&](void*ptr,const void*src,size_t bytes){','size_t immutable_index=0;auto immutable=[&](void*ptr,const void*src,size_t bytes){')
needle='if(memcmp(got.data(),src,bytes))throw std::runtime_error("input mutated");};';assert h.count(needle)==1;h=h.replace(needle,'if(memcmp(got.data(),src,bytes))throw std::runtime_error("input mutated");uint64_t hash=14695981039346656037ULL;for(uint8_t v:got){hash^=v;hash*=1099511628211ULL;}const char*labels[]={"gate","up","activation","src","dst","bounds","desc"};printf("IMMUTABLE %s bytes%zu fnv1a64%016llx exact1\\n",labels[(immutable_index++)%7],bytes,(unsigned long long)hash);};')
a=h.index(' hidden_only=true;\n for(int arm=0;arm<2;arm++)');b=h.index('\n immutable(g.p',a)
protocol='''
 hidden_only=true;
 auto sustained=[&](int arm,double target,const char*phase,int window){hipEvent_t begin,end;CK(hipEventCreate(&begin));CK(hipEventCreate(&end));double elapsed=0;int count=0;printf("BEGIN phase%s arm%d window%d queries%d\\n",phase,arm,window,queries);while(elapsed<target){CK(hipEventRecord(begin));launch(arm);CK(hipEventRecord(end));CK(hipEventSynchronize(end));float ms;CK(hipEventElapsedTime(&ms,begin,end));elapsed+=ms;count++;}printf("WINDOW phase%s arm%d window%d queries%d launches%d elapsed_ms%.9g mean_ms%.9g hidden_only1\\n",phase,arm,window,queries,count,elapsed,elapsed/count);CK(hipEventDestroy(begin));CK(hipEventDestroy(end));};
 sustained(0,3000,"warmup",-1);sustained(1,3000,"warmup",-1);int window=0;for(int round=0;round<2;round++)for(int arm:{0,1,1,0})sustained(arm,1000,"timing",window++);
 hidden_check("after_timing");
''';h=h[:a]+protocol+h[b:];h=h.replace('int main(int argc,char **argv)try{','int main(int argc,char **argv)try{\n setvbuf(stdout,nullptr,_IONBF,0);');(out/'fixture.inc').write_text(h);shutil.copyfile(old/'selector-codebooks.inc',out/'selector-codebooks.inc');source=(old/'selector-gu.cu').read_text().replace(str(old/'fixture.inc'),str(out/'fixture.inc')).replace(str(old/'selector-codebooks.inc'),str(out/'selector-codebooks.inc'));(out/'selector-gu.cu').write_text(source)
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
plan={'compile':cmd,'link':link,'source_sha256':sha(out/'selector-gu.cu'),'fixture_sha256':sha(out/'fixture.inc'),'binary_sha256':sha(out/'fixture'),'codebooks_sha256':sha(out/'selector-codebooks.inc'),'DSO_hashes':{str(out/n):sha(out/n) for n in ['libggml-base.so.0','libggml-hip.so.0']},'device_sections_vs_frozen_v1':proof,'host_repair':'separateNaNpoisoned F32 and BF16hidden storemodes inclindependentBF16reference; fullfinite/nonzerosignal +posttiminghidden;7inputFNV beforeafter;3smatchedwarmarms+8timingwindows>=1s','GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(json.dumps(plan,indent=2))
