#!/usr/bin/env python3
"""One complete FFN cached-scale compile; immutable previous artifact; NO GPU."""
import pathlib,json,hashlib,shutil,subprocess,fcntl,os,time
cache=pathlib.Path.home()/'.cache/ds41-runs';old=cache/'selector-codebook-ffn-v1';out=cache/'selector-cachedscale-ffn-v1';out.mkdir(exist_ok=False);(out/'runtime').mkdir();sha=lambda f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest();p=json.loads((old/'plan.json').read_text())
for n,h in p['generated_hashes'].items():assert sha(old/n)==h
for item in p['link_objects']:assert sha(item['path'])==item['sha256']
for f,h in p['archive_hashes'].items():assert sha(f)==h
qualified=cache/'iq2-selector-scale-reuse-varying-v2';q=json.loads((qualified/'plan.json').read_text());assert sha(qualified/'selector-gu.cu')==q['source_sha256'];assert sha(qualified/'fixture.inc')==q['fixture_sha256'];qs=(qualified/'selector-gu.cu').read_text()
def helper(s,name):
 a=s.index('void '+name+'(');a=s.rfind('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,',0,a);b=s.index('\n__global__ void __launch_bounds__(256,1)',a);return a,b,s[a:b]
s=(old/'mmb-selector.cu').read_text();a=s.index('void selector_codebook_tile_gemm_glu(');a=s.rfind('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,',0,a);b=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DS4 = false>',a);oldhelper=s[a:b];_,_,newhelper=helper(qs,'selector_scale_reuse_tile_gemm_glu')
normalized=newhelper.replace('selector_scale_reuse_tile_gemm_glu','selector_codebook_tile_gemm_glu').replace('if((ks&3)==0){iq2_gd[i]=g->d;iq2_ud[i]=u->d;}','iq2_gd[i]=g->d;iq2_ud[i]=u->d;').replace('if((ks&3)==0){iq2_gd[i]=iq2_ud[i]=half(0);}','iq2_gd[i]=iq2_ud[i]=half(0);');assert normalized.strip()==oldhelper.strip()
# Wrapper name/semantics/launchstream/pointers/formatguard unchanged; only helper name target changes.
s=s[:a]+newhelper+'\n'+s[b:];assert s.count('selector_codebook_tile_gemm_glu<')==1;s=s.replace('selector_codebook_tile_gemm_glu<','selector_scale_reuse_tile_gemm_glu<');s=s.replace(str(old),str(out));(out/'mmb-selector.cu').write_text(s)
for n in ['mmb-selector-bulk.cuh','selector-codebooks.inc']:(out/n).write_text((old/n).read_text().replace(str(old),str(out)))
h=(old/'fixture.cpp').read_text();needle='''            memcpy(v.data() + at + (role == 2 ? 80 : 0), &scale, 2);''';assert h.count(needle)==1
h=h.replace(needle,'''            if(role<2){
                const size_t row=(at/block)/(D/256), kb=(at/block)%(D/256);
                scale=ggml_fp32_to_fp16(.0005f+e*.0000005f+role*.00001f+.000001f*(kb+2*(row%13)));
                need((scale&0x7c00)!=0x7c00&&(scale&0x7fff)!=0,"finite nonzero IQ2 basehalf");
                if(kb){uint16_t previous;memcpy(&previous,v.data()+at-block,2);need(scale>previous,"20 distinct increasing K256 scales perrow");}
            }
            memcpy(v.data() + at + (role == 2 ? 80 : 0), &scale, 2);''')
needle='''        printf("WEIGHTS physical_bytes=%zu active_compact=336 active_native=48 "''';assert h.count(needle)==1
h=h.replace(needle,'''        puts("SCALE_STATE compact_gate_up_every_expert_row20distinct_K256_basehalfs validated1 role_expert_row_block_varying1");
'''+needle);(out/'fixture.cpp').write_text(h)
for n in ['libggml.so.0','libggml-base.so.0','libggml-cpu.so.0']:shutil.copyfile(old/'runtime'/n,out/'runtime'/n)
commands={k:[v.replace(str(old),str(out)) for v in vals] for k,vals in p['commands'].items()};plan={**p,'scope':'PRIVATE completeFFN canonical0/cachedscaleglobal-selector1; NO GPU','environment':{**p['environment'],'LD_LIBRARY_PATH':str(out/'runtime')+':/opt/rocm/lib'},'run_after_resource_review':[v.replace(str(old),str(out)) for v in p['run_after_resource_review']],'output':str(out),'commands':commands,'generated_hashes':{n:sha(out/n) for n in p['generated_hashes']},'qualified_cached_helper_sha256':hashlib.sha256(newhelper.encode()).hexdigest(),'helper_normalized_diff':'name plusONLYtwo(ks&3)guards; exactassertionpasses','data_repair':'IQ2G/U basehalf variesrole/expert/row/K256block; everyrow20strictlyincreasinghalfs asserted ininit+verify; down/nativeunchanged','GPU_executed':False,'build_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('Build artifact',out,flush=True)
results=[]
with(cache.parent/'ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX)
 with(out/'build.log').open('w') as log:
  for k in ['compile','link','host_compile','host_link']:
   start=time.monotonic();r=subprocess.run(commands[k],cwd=p['cwd'],stdout=log,stderr=subprocess.STDOUT,timeout=300,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));results.append({'command':k,'returncode':r.returncode,'elapsed_s':time.monotonic()-start});(out/'build-result.json').write_text(json.dumps(results,indent=2)+'\n');assert r.returncode==0,k
plan['build_executed']=True;(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('Compile complete; NO GPU; resource/link gate required',flush=True)
