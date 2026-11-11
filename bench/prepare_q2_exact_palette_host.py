#!/usr/bin/env python3
"""Build the frozen Q2 oracle with a charged exact-palette producer/consumer."""
import argparse,hashlib,json,pathlib,shutil,subprocess
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('device',type=pathlib.Path);ap.add_argument('--output',required=True,type=pathlib.Path);a=ap.parse_args();r=pathlib.Path(__file__).resolve().parents[1];d=a.device.resolve();p=a.output.resolve();p.mkdir(exist_ok=False);sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
gate=json.loads((d/'compile-gate.json').read_text());assert gate['gate_PASS']
for f,h in gate['pins'].items():assert sha(pathlib.Path(f))==h
base=pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.out';assert sha(base)=='c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420'
for src,name in [(base,'baseline.hsaco'),(d/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.out','candidate.hsaco'),(r/'build/server/runtime/deps/llama.cpp/ggml/src/libggml-base.so.0','libggml-base.so.0')]:shutil.copyfile(src.resolve(),p/name)
s=(r/'bench/check_q2_xor_modules.cpp').read_text().replace('_ZN12_GLOBAL__N_120q2_xor_routed_kernel','_ZN12_GLOBAL__N_130q2_exact_palette_routed_kernel')
old='struct Allocation{void*p=nullptr;size_t bytes;explicit Allocation(size_t n):bytes(n){CK(hipMalloc(&p,n));}~Allocation(){hipFree(p);}Allocation(const Allocation&)=delete;};'
new='''struct Allocation{void*owner=nullptr,*p=nullptr;size_t bytes;explicit Allocation(size_t n):bytes(n){CK(hipMalloc(&owner,n+512));p=(char*)owner+256;CK(hipMemset(owner,0xa7,256));CK(hipMemset((char*)p+n,0xa7,256));}void guardcheck(){unsigned char a[256],b[256];CK(hipMemcpy(a,owner,256,hipMemcpyDeviceToHost));CK(hipMemcpy(b,(char*)p+bytes,256,hipMemcpyDeviceToHost));for(int i=0;i<256;++i)need(a[i]==0xa7&&b[i]==0xa7,"allocation guard changed");}~Allocation(){if(hipFree(owner)!=hipSuccess)std::abort();}Allocation(const Allocation&)=delete;};
struct alignas(16) Palette{uint8_t qs[64];uint16_t values[64];};static_assert(sizeof(Palette)==192);
''';assert old in s;s=s.replace(old,new)
anchor=' // All source data/pointer tables are identical';s=s.replace(anchor,' hipFunction_t producer;CK(hipModuleGetFunction(&producer,modules[1],"q2_exact_palette_produce"));\n'+anchor)
anchor=' Allocation out0('
insert=''' const size_t blocks=quant.size()/sizeof(block_q2_K),palette_eb=size_t(M)*(K/256)*sizeof(Palette);
 Allocation palettes(blocks*sizeof(Palette)),palette_ptr(E*8);
 std::vector<const void*>palette_pointers(E);for(int e=0;e<E;++e)palette_pointers[e]=(const uint8_t*)palettes.p+size_t(e)*palette_eb;
 auto produce=[&](){const void*src=weights.p;void*dst=palettes.p;size_t n=blocks;void*args[]={&src,&dst,&n};CK(hipModuleLaunchKernel(producer,(blocks*64+255)/256,1,1,256,1,1,0,nullptr,args,nullptr));};
 // This initial production is only for the independent full-word oracle.
 // Every measured candidate call still rebuilds all palettes.
 CK(hipMemset(palettes.p,0xff,palettes.bytes));produce();CK(hipDeviceSynchronize());
 std::vector<Palette>host_palette(blocks);CK(hipMemcpy(host_palette.data(),palettes.p,palettes.bytes,hipMemcpyDeviceToHost));
 for(size_t b=0;b<blocks;++b){const auto&raw=reinterpret_cast<const block_q2_K*>(quant.data())[b];need(!memcmp(host_palette[b].qs,raw.qs,64),"palette code bytes differ");for(int g=0;g<16;++g)for(int c=0;c<4;++c){const unsigned scale=raw.scales[g];const float value=std::fma(ggml_fp16_to_fp32(raw.d)*float(scale&15),float(c),-(ggml_fp16_to_fp32(raw.dmin)*float(scale>>4)));need(host_palette[b].values[4*g+c]==ggml_fp32_to_bf16(value).bits,"palette affine BF16 value differs");}}
 printf("PALETTE all_entries%zu code_bytes%zu exact_FMA_BF16=1 additional_payload_bytes%zu\\n",blocks*64,blocks*64,palettes.bytes);
'''
assert anchor in s;s=s.replace(anchor,insert+anchor,1)
old='const void*const*table=(const void*const*)ptr.p;size_t bytes=eb;'
new='''if(arm){CK(hipMemcpyAsync(palette_ptr.p,palette_pointers.data(),E*8,hipMemcpyHostToDevice,nullptr));produce();}const void*const*table=(const void*const*)(arm?palette_ptr.p:ptr.p);size_t bytes=arm?palette_eb:eb;''';assert old in s;s=s.replace(old,new)
old='for(int k=0;k<K;++k)decoded[size_t(m)*K+k]=ggml_bf16_to_fp32(ggml_fp32_to_bf16(row[k]));'
new='''for(int k=0;k<K;++k){const auto&pb=host_palette[(size_t(e)*M+m)*(K/256)+k/256];const int kk=k%256;const unsigned code=(pb.qs[32*(kk/128)+kk%32]>>(2*((kk%128)/32)))&3;const uint16_t canonical=ggml_fp32_to_bf16(row[k]).bits;need(pb.values[4*(kk/16)+code]==canonical,"all-weight canonical BF16 decode mismatch");decoded[size_t(m)*K+k]=ggml_bf16_to_fp32(ggml_bf16_t{canonical});}''';assert old in s;s=s.replace(old,new)
s=s.replace('auto immutable=[&](){','auto immutable=[&](){for(auto*b:{&weights,&activation,&ids,&bd,&ds,&fmt,&ptr,&out0,&out1,&palettes,&palette_ptr})b->guardcheck();')
s=s.replace('check("pointers",ptr,pointers.data(),E*8);','check("pointers",ptr,pointers.data(),E*8);check("palettes",palettes,host_palette.data(),palettes.bytes);check("palette_pointers",palette_ptr,palette_pointers.data(),E*8);')
s=s.replace('auto qualify=[&](const char*phase){poison();','auto qualify=[&](const char*phase){CK(hipMemset(palettes.p,0xff,palettes.bytes));poison();')
s=s.replace('no_extra_candidate_owner1','additional_palette_owner1 producer_and_metadata_charged1')
(p/'fixture.cpp').write_text(s)
cmd=['/usr/bin/c++','-O3','-DNDEBUG','-std=c++17','-D__HIP_PLATFORM_AMD__=1','-I/opt/rocm/include','-I'+str(r/'runtime/deps/llama.cpp/ggml/include'),'-I'+str(r/'runtime/deps/llama.cpp/ggml/src'),str(p/'fixture.cpp'),str(p/'libggml-base.so.0'),'-lopenblas','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(p)+':/opt/rocm/lib','-o',str(p/'fixture')]
with(p/'compile.log').open('w')as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
runner=(r/'bench/run_q2_xor_module_host.py').read_text().replace("p=pathlib.Path.home()/'.cache/ds41-runs/q2-xor-module-host-v1'",'p=pathlib.Path('+repr(str(p))+')')
runner=runner.replace('import pathlib,json,hashlib,os,subprocess,signal,re,time,statistics','import pathlib,json,hashlib,os,subprocess,signal,re,time,statistics,fcntl\nlease=(pathlib.Path.home()/".cache/ds41-gpu.lock").open("a");fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)')
runner=runner.replace("'-ex','run',","'-ex','set debuginfod enabled off','-ex','start','-ex','info proc mappings','-ex','continue',")
runner=runner.replace("log=p/f'{mode}-q{q}-gdb.log';start=time.time()", "log=p/f'{mode}-q{q}-gdb.log';assert not log.exists();start=time.time()")
runner=runner.replace("'full_pass':f'PASS fixed_Q2_down q{q} mode{mode}'in text", "'full_pass':f'PASS fixed_Q2_down q{q} mode{mode}'in text and 'exited normally' in text and 'exact_FMA_BF16=1' in text")
runner=runner.replace('ratio>=1.2','ratio>=1.25');(p/'run.py').write_text(runner)
pins={str(f):sha(f)for f in [base,r/'bench/check_q2_xor_modules.cpp',r/'bench/run_q2_xor_module_host.py',p/'baseline.hsaco',p/'candidate.hsaco',p/'fixture.cpp',p/'libggml-base.so.0',p/'run.py']}
for f in ['/opt/rocm/lib/libamdhip64.so.7','/opt/rocm/lib/libhsa-runtime64.so.1']:pins[str(pathlib.Path(f).resolve())]=sha(pathlib.Path(f).resolve())
plan={'compile':cmd,'pins':pins,'binary_SHA256':sha(p/'fixture'),'q':[128,341],'GPU_execution':False,'numerical':'all23592960 palette BF16 values plus all94371840 decoded weights exact; full current F32/CPU/FP64;11 allocation guard pairs; snapshots/poison','charged_each_candidate_call':'64B pointer-table upload then producer then complete palette consumer, same default stream and event interval; no free cached payload','additional_payload_bytes':70778880,'additional_pointer_bytes':64,'extra_guard_bytes':5632,'gate':'at least1.25x both sizes, positive both ABBA rounds; no fullmodel/admission claim'}
(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(p,flush=True)
