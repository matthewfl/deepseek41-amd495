#!/usr/bin/env python3
"""Prepare/review fixed module-only GU host; optional host compile, no GPU."""
from pathlib import Path
import json,hashlib,shutil,subprocess,os,argparse
ap=argparse.ArgumentParser();ap.add_argument('--compile',action='store_true');a=ap.parse_args();root=Path(__file__).resolve().parents[1];cache=Path.home()/'.cache/ds41-runs';old=cache/'iq2-routed-local-barrier-host-v2';device=cache/'compact-k32-sequential-v1';out=cache/'compact-k32-sequential-host-v1';out.mkdir(exist_ok=True);p=json.loads((old/'plan.json').read_text());sha=lambda f:hashlib.sha256(Path(f).read_bytes()).hexdigest();assert sha(old/'fixture.cpp')==p['source_sha256']
gate=json.loads((root/'docs/evidence/compact-gu-k32-sequential/compile-gate.json').read_text());assert gate['compile_gate_pass'];original=(old/'fixture.cpp').read_text();h=original.replace(str(old),str(out));changes=[]
def change(x,y,count=1):
 global h
 assert h.count(x)==count,(x,h.count(x));h=h.replace(x,y);changes.append({'old':x,'new':y,'count':count})
change('hipModule_t ref_module,prod_module;','hipModule_t ref_module,prod_module,baseline_module;')
change('hipFunction_t decoder,raw_gu,bf_gu,cached_gu,local_gu;','CK(hipModuleLoad(&baseline_module,"'+str(out/'baseline.hsaco')+'"));\n hipFunction_t decoder,raw_gu,bf_gu,cached_gu,local_gu,gate_gu;')
change('hipModuleGetFunction(&cached_gu,prod_module,','hipModuleGetFunction(&cached_gu,baseline_module,')
oldname=p['compile_gate']['candidate_name'];assert oldname in h
up=next(x['name']for x in gate['candidates']if 'ILb1E'in x['name']);gn=next(x['name']for x in gate['candidates']if 'ILb0E'in x['name']);change(oldname,up)
needle=' auto module_gu=[&]';change(needle,' CK(hipModuleGetFunction(&gate_gu,prod_module,"'+gn+'"));\n'+needle)
change('Allocation base(count*4),','Allocation gate_plane(count*4);\n Allocation base(count*4),')
needle='auto launch=[&](int arm,bool bf=false){';candidate='''auto launch=[&](int arm,bool bf=false){
  if(arm==2&&!bf){
   const uint16_t*input=(const uint16_t*)x.p;const int32_t*si=(const int32_t*)ds.p,*di=(const int32_t*)dd.p,*bo=(const int32_t*)db.p;const uint32_t*des=(const uint32_t*)de.p;
   int m=M,k=K;float limit=10.f;size_t eb=qb;const float*gp=nullptr;const uint8_t*weight=(const uint8_t*)g.p;float*outg=(float*)gate_plane.p;uint16_t*nohidden=nullptr;bool sf=true;
   void*ga[]={&weight,&eb,&input,&outg,&nohidden,&sf,&si,&di,&bo,&des,&m,&k,&limit,&gp};
   CK(hipModuleLaunchKernel(gate_gu,grid.x,grid.y,grid.z,256,1,1,0,nullptr,ga,nullptr));
   weight=(const uint8_t*)u.p;gp=(const float*)gate_plane.p;float*out=(float*)ldsout.p;uint16_t*hout=(uint16_t*)ldsh.p;sf=!hidden_only;
   void*ua[]={&weight,&eb,&input,&out,&hout,&sf,&si,&di,&bo,&des,&m,&k,&limit,&gp};
   CK(hipModuleLaunchKernel(local_gu,grid.x,grid.y,grid.z,256,1,1,0,nullptr,ua,nullptr));return;
  }
''';change(needle,candidate)
change('for(void*p:{base.p,cand.p,reference.p,ldsout.p})','CK(hipMemset(gate_plane.p,0xff,count*4));\n for(void*p:{base.p,cand.p,reference.p,ldsout.p})')
change('hidden_only=true;for(void*p:{bh.p,ch.p,referenceh.p,ldsh.p})','hidden_only=true;CK(hipMemset(gate_plane.p,0xff,count*4));for(void*p:{bh.p,ch.p,referenceh.p,ldsh.p})',2)
change('std::vector<float>rg(K),ru(K);','std::vector<float>rg(K),ru(K),gate_words(count);CK(hipMemcpy(gate_words.data(),gate_plane.p,count*4,hipMemcpyDeviceToHost));for(float v:gate_words)if(!std::isfinite(v))throw std::runtime_error("raw F32 gate unwritten/nonfinite");double gate_error=0,gate_norm=0;')
change('vg=std::min(vg,10.0);','double gdiff=gate_words[(size_t(e)*queries+qr)*M+m]-vg;gate_error+=gdiff*gdiff;gate_norm+=vg*vg;vg=std::min(vg,10.0);')
change('size_t immutable_index=0;','if(gate_error/std::max(gate_norm,1e-30)>1e-9)throw std::runtime_error("raw G FP64 spot reference");printf("CHECK RAW_GATE FP64spots32 NMSE%.12g owner_bytes%zu all_finite1\\n",gate_error/std::max(gate_norm,1e-30),count*4);\n size_t immutable_index=0;')
change(' hidden_check("after_timing");','''
 hidden_check("after_timing");
 hidden_only=false;CK(hipMemset(gate_plane.p,0xff,count*4));for(void*p:{base.p,cand.p,reference.p,ldsout.p})CK(hipMemset(p,0xff,count*4));
 launch(0);launch(1);launch(2);launch(0,true);CK(hipDeviceSynchronize());
 full_equal(base.p,cand.p,count*4,"fresh_post_F32_cached");full_equal(base.p,ldsout.p,count*4,"fresh_post_F32_K32");full_equal(base.p,reference.p,count*4,"fresh_post_F32_CPUdecoded_reference");
 std::vector<float> post_f32(count),post_gate(count);CK(hipMemcpy(post_f32.data(),ldsout.p,count*4,hipMemcpyDeviceToHost));CK(hipMemcpy(post_gate.data(),gate_plane.p,count*4,hipMemcpyDeviceToHost));
 if(std::memcmp(post_f32.data(),actual.data(),count*4)||std::memcmp(post_gate.data(),gate_words.data(),count*4))throw std::runtime_error("fresh post F32 or gate differs from FP64-qualified initial values");
 hidden_check("after_fresh_F32");puts("CHECK fresh_post_F32_gate_FP64qualified_exact1");
''')
# Numerical-only mode executes the complete inherited oracles before/after the
# skipped timing region; the timed mode uses the identical fixed binary.
change('sustained(0,3000,"warmup",-1);','if(!std::getenv("DS41_K32_NUMERICAL_ONLY")){sustained(0,3000,"warmup",-1);')
change('sustained(arm,1000,"timing",window++);','sustained(arm,1000,"timing",window++);}')
h=h.replace('baseline_and_candidate_same_module1','baseline_separate_c382_candidate_sequential2launches1').replace('canonical_vs_local_barrier_selector','canonical_vs_K32_sequential').replace('canonical/cached/localbarrier IQ2 GU','canonical/cached/K32sequential IQ2 GU');(out/'fixture.cpp').write_text(h)
for name,source in [('reference.hsaco',old/'reference.hsaco'),('production.hsaco',device/'mmb-hip-amdgcn-amd-amdhsa-gfx1151.out'),('baseline.hsaco',Path(json.load(open(device/'plan.json'))['baseline_ELF']))]:shutil.copyfile(source,out/name)
for f,expected in p['DSO_hashes'].items():assert sha(f)==expected;shutil.copyfile(f,out/Path(f).name)
cmd=[x.replace(str(old),str(out))for x in p['host_compile']];record={'source_origin':str(old/'fixture.cpp'),'source_origin_SHA256':sha(old/'fixture.cpp'),'source_SHA256':sha(out/'fixture.cpp'),'changes':changes,'compile':cmd,'modules':{str(out/n):sha(out/n)for n in ['reference.hsaco','production.hsaco','baseline.hsaco']},'DSOs':{str(out/Path(f).name):sha(out/Path(f).name)for f in p['DSO_hashes']},'GPU_executed':False,'timing':'optional identical binary after NUMERICAL_ONLY PASS; currentc382cached-selector baseline vs two sequential256thread passes+explicitF32G;3swarmupeach,2ABBA>=1s/window, >=1.20x BOTHq128/q341+bothroundsdirection; no retries'};(out/'plan.json').write_text(json.dumps(record,indent=2)+'\n');print(out,flush=True)
if a.compile:
 with(out/'host-build.log').open('w')as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,timeout=60,check=True,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'))
 record['binary_SHA256']=sha(out/'fixture');(out/'plan.json').write_text(json.dumps(record,indent=2)+'\n');print('HOST COMPILE ONLY PASS no GPU',flush=True)
