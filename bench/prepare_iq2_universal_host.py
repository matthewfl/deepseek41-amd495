#!/usr/bin/env python3
"""Compile frozen GU oracle with exhaustive universal-table checks; no GPU."""
import argparse,hashlib,json,pathlib,re,shutil,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('device',type=pathlib.Path);ap.add_argument('--output',required=True,type=pathlib.Path);a=ap.parse_args();r=pathlib.Path(__file__).resolve().parents[1];d=a.device.resolve();p=a.output.resolve();p.mkdir(exist_ok=False);sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();cache=pathlib.Path.home()/'.cache/ds41-runs';old=cache/'compact-k32-paired-host-v2';origin=json.loads((old/'plan.json').read_text())
assert sha(old/'fixture.cpp')==origin['source_sha256']
gate=json.loads((d/'resource-gate.json').read_text());cfg=json.loads((d/'spill-cfg.json').read_text());assert gate['candidate']['encoded_VGPR_eight_word_units']==gate['baseline']['encoded_VGPR_eight_word_units']==256 and cfg['all_spill_sites_outside_cycles'] and gate['no_indirect_control_in_candidate']
device=d/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.out';assert sha(device)==gate['candidate']['module_sha256']
exception={'recorded_before_GPU_execution':True,'initial_zero_scratch_gate_PASS':False,'candidate_sha256':sha(device),'exception':'Permit the single4-byte spill with store/reload statically outside every CFGcycle; same encodedVGPR/LDS, at most8bytes/thread explicit scratch payload perCTA. Time it, do not assume free.','unchanged_gates':'All finite magnitude values/padding/guards and original complete GU F32/BF16/CPUdecode/FP64/immutables; >=1.25x bothsizes, positive bothABBArounds; no retry/sweep or production integration from a microcontrol.'};(p/'pre-runtime-exception.json').write_text(json.dumps(exception,indent=2)+'\n')
for src,name in [(old/'reference.hsaco','reference.hsaco'),(old/'baseline.hsaco','baseline.hsaco'),(device,'production.hsaco'),(old/'libggml-hip.so.0','libggml-hip.so.0'),(old/'libggml-base.so.0','libggml-base.so.0')]:shutil.copyfile(src.resolve(),p/name)
assert sha(p/'baseline.hsaco')=='c382e33160a13dc979dc1e1bb5a31c79bc9324f3f503fddfefff383c3ddf8420'
s=(d/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.s').read_text();name,=re.findall(r'(?m)^(_ZN\S*iq2_universal_routed_glu_kernel\S*):\s*',s)
h=(old/'fixture.cpp').read_text().replace(str(old),str(p)).replace('_ZN12_GLOBAL__N_118compact_k32_pairedEPKhS1_PKPKvS5_mPKtPfPtbPKiSB_SB_PKjiifS1_',name).replace('paired_K32','universal_magnitude').replace('pairedK32','universalMagnitude').replace('DS41_K32_NUMERICAL_ONLY','DS41_IQ2_LUT_NUMERICAL_ONLY')
init='''
 hipFunction_t initialize;CK(hipModuleGetFunction(&initialize,prod_module,"iq2_magnitude_cache_init"));
 hipDeviceptr_t cache_pointer;size_t cache_bytes=0;CK(hipModuleGetGlobal(&cache_pointer,&cache_bytes,prod_module,"iq2_magnitude_cache"));
 if(cache_bytes!=8389120)throw std::runtime_error("cache extent");
 hipEvent_t cache_start,cache_stop;CK(hipEventCreate(&cache_start));CK(hipEventCreate(&cache_stop));CK(hipEventRecord(cache_start));
 CK(hipModuleLaunchKernel(initialize,4096,1,1,256,1,1,0,nullptr,nullptr,nullptr));CK(hipEventRecord(cache_stop));CK(hipEventSynchronize(cache_stop));float cache_ms;CK(hipEventElapsedTime(&cache_ms,cache_start,cache_stop));CK(hipEventDestroy(cache_start));CK(hipEventDestroy(cache_stop));
 std::vector<uint32_t>cache_words(cache_bytes/4);CK(hipMemcpy(cache_words.data(),(void*)cache_pointer,cache_bytes,hipMemcpyDeviceToHost));
 auto cache_guards=[&](const std::vector<uint32_t>&words){for(size_t i=0;i<64;++i)if(words[i]!=0xa7a7a7a7u||words[words.size()-64+i]!=0xa7a7a7a7u)throw std::runtime_error("universal cache guard");};cache_guards(cache_words);
 size_t finite_entries=0,signed_magnitudes=0;
 for(unsigned bits=0;bits<65536;++bits)for(unsigned nibble=0;nibble<16;++nibble){size_t offset=64+2*((bits<<4)|nibble);uint32_t lo=cache_words[offset],hi=cache_words[offset+1];if(hi>>16)throw std::runtime_error("cache padding not zero");if((bits&0x7c00)==0x7c00)continue;
  const float dd=ggml_fp16_to_fp32(bits)*(0.5f+nibble)*0.25f;
  const uint16_t values[]={uint16_t(lo),uint16_t(lo>>16),uint16_t(hi)};const float mag[]={8.f,25.f,43.f};
  for(int j=0;j<3;++j){for(int sign:{1,-1}){const uint16_t expected=ggml_fp32_to_bf16(dd*mag[j]*float(sign)).bits;const uint16_t got=values[j]^(sign<0?0x8000u:0u);if(got!=expected)throw std::runtime_error("universal finite-domain magnitude mismatch");++signed_magnitudes;}}++finite_entries;
 }
 if(finite_entries!=1015808||signed_magnitudes!=6094848)throw std::runtime_error("universal-domain count");
 auto immutable_cache=[&]{std::vector<uint32_t>after(cache_words.size());CK(hipMemcpy(after.data(),(void*)cache_pointer,cache_bytes,hipMemcpyDeviceToHost));cache_guards(after);if(after!=cache_words)throw std::runtime_error("universal cache changed");puts("UNIVERSAL_CACHE immutable1 guards1");};
 printf("UNIVERSAL_CACHE startup_ms%.9g owner_bytes%zu finite_entries%zu signed_magnitudes%zu padding1 full_domain_exact1 once_per_module1\\n",cache_ms,cache_bytes,finite_entries,signed_magnitudes);
'''
anchor=' auto module_gu=';assert h.count(anchor)==1;h=h.replace(anchor,init+anchor,1)
h=h.replace(' pointer_immutable(); immutable(g.p', ' immutable_cache();pointer_immutable(); immutable(g.p')
(p/'fixture.cpp').write_text(h)
cmd=[x.replace(str(old),str(p))for x in origin['command']]
with(p/'compile.log').open('w')as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=45)
pins={str(f):sha(f)for f in [p/'fixture.cpp',p/'reference.hsaco',p/'production.hsaco',p/'baseline.hsaco',p/'libggml-hip.so.0',p/'libggml-base.so.0',p/'pre-runtime-exception.json']}
plan={'command':cmd,'pins':pins,'source_sha256':sha(p/'fixture.cpp'),'scope':'same complete IQ2 GU; one universal8MiB+guards module owner, startup reported; original encoded weights/precision/versions','exception':exception,'q':[128,341],'performance_gate':'at least1.25x bothsizes and bothABBAroundspositive; startup not an inference-call cache build'};(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');(p/'build-result.json').write_text(json.dumps({'exit':0,'binary_sha256':sha(p/'fixture')},indent=2)+'\n')
runner=(r/'bench/run_compact_k32_paired.py').read_text().replace("'.cache/ds41-runs/compact-k32-paired-host-v2'",repr(str(p))).replace('DS41_K32_NUMERICAL_ONLY','DS41_IQ2_LUT_NUMERICAL_ONLY').replace('pairedK32','universalMagnitude').replace('one-bank K32 paired complete GU','universal exact magnitudes complete GU').replace('fixed current cached-selector versus one-bank K32 paired complete GU','fixed current cached-selector versus universal exact magnitudes complete GU')
# Absolute task path must not be joined to home accidentally (Path / absolute
# intentionally resolves to the absolute right operand).
(p/'run.py').write_text(runner)
print(p,flush=True)
