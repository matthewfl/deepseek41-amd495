#!/usr/bin/env python3
"""Prepare maintained two-layer HC stager source/commands only; never compile/run."""
import argparse,hashlib,json,pathlib,shutil,difflib
p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();out=a.output.resolve();out.mkdir(exist_ok=False);tree=pathlib.Path(__file__).resolve().parents[1];sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest();src=tree/'tests/runtime/prefill';dst=out/'prefill';shutil.copytree(src,dst);(out/'references').mkdir();oldroot='/home/llm-server/ds41-hc-same-call'
def once(s,x,y):assert s.count(x)==1,x[:100];return s.replace(x,y)
graph=tree/'runtime/src/deepseek4/deepseek4_graph.cpp';original=graph.read_text();s=once(original,'static thread_local bool ds41_test_per_member_metadata = false;','static thread_local bool ds41_test_per_member_metadata = false;\nstatic thread_local std::function<void(ggml_backend_t,const AdaptivePrefillLayerBoundary&,ggml_tensor*)> ds41_test_prefill_finished_observer;');s=once(s,'    b.state = AdaptivePrefillLayerBoundary::State::Finished;','''#if defined(DS41_PREFILL_METADATA_OWNER_TEST)
    if(ds41_test_prefill_finished_observer) ds41_test_prefill_finished_observer(backend,b,result);
#endif
    b.state = AdaptivePrefillLayerBoundary::State::Finished;''');(out/'graph-observed.cpp').write_text(s);(out/'graph-observer.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),s.splitlines(True),fromfile=str(graph),tofile='graph-observed.cpp')))
q=dst/'check_stager_executor.cpp';s=q.read_text();s=once(s,'#include "deepseek4/deepseek4_graph.cpp"',f'#include "{out}/graph-observed.cpp"');s=once(s,' ds41_fixture::initialize_random_target(w, backend, ratio, hot, ptr);',''' ds41_fixture::initialize_random_target(w, backend, ratio, hot, ptr);
 // Actual blk0 attention HC payload reused for both roles and both synthetic layers.
 const char*wd=std::getenv("DS41_HC_ACTUAL_WEIGHTS");need(wd,"actual HC weight directory");
 auto upload_hc=[&](ggml_tensor*t,const char*name){std::ifstream file(std::string(wd)+"/"+name,std::ios::binary);need(bool(file),"actual HC open");std::vector<float>v(ggml_nelements(t));file.read(reinterpret_cast<char*>(v.data()),v.size()*4);need(size_t(file.gcount())==v.size()*4,"actual HC exact extent");for(float f:v)need(std::isfinite(f),"actual HC finite");ggml_backend_tensor_set(t,v.data(),0,v.size()*4);};
 for(auto*t:{w.layers[0].hc_attn_fn,w.layers[0].hc_ffn_fn})upload_hc(t,"hc_attn_fn.weight");
 for(auto*t:{w.layers[0].hc_attn_base,w.layers[0].hc_ffn_base})upload_hc(t,"hc_attn_base.weight");
 for(auto*t:{w.layers[0].hc_attn_scale,w.layers[0].hc_ffn_scale})upload_hc(t,"hc_attn_scale.weight");
 puts("HC_PAYLOAD actual_blk0_attn_fn_base_scale_reused_both_roles_two_layers synthetic_other_weights1");''');q.write_text(s)
q=dst/'random_target_fixture.h';s=q.read_text()
for role in ['attn','ffn']:
 s=once(s,f'L.hc_{role}_fn = tensor(GGML_TYPE_F16, 20480, 24);',f'L.hc_{role}_fn = tensor(GGML_TYPE_F32, 20480, 24);ggml_set_name(L.hc_{role}_fn,"blk.0.hc_{role}_fn.weight");')
q.write_text(s);shutil.copy2(tree/'bench/hc_f32_stager_boundary_fixture.h',dst/'hc_f32_stager_boundary_fixture.h')
q=dst/'cohort_stager_fixture.h';s=q.read_text();s=once(s,'#include "cone_error_budget.h"','#include "cone_error_budget.h"\n#include "hc_f32_stager_boundary_fixture.h"');s=once(s,' auto metadata=registry->owner_metadata_pool();std::string error;',' HcStagerBoundaryFixture hc_observer(w);\n auto metadata=registry->owner_metadata_pool();std::string error;')
s=once(s,' need(cohort.begin(requests.data(),size_t(members),error,&capture),"cohortcancelbegin");',' hc_stager_phase=1;\n need(cohort.begin(requests.data(),size_t(members),error,&capture),"cohortcancelbegin");')
needle=' mapping_checkpoint("cancelled_cohort_retired");';s=once(s,needle,needle+'''
 hc_stager_phase=2;clear_journal();need(cohort.begin(requests.data(),size_t(members),error,&capture),"HC full restart begin");run(cohort);
 for(int i=0;i<members;++i)compare(gold[i],collect(*cohort.member(i)));
 hc_stager_journal_compare(journal(),committed,layers);cohort.reset();need(bank->snapshot().stager_generation==0,"HC restart generation retired");hc_observer.complete();
''');s=once(s,'need(g==j,"perrequestbandjournalexact");','hc_stager_journal_compare(g,j);');q.write_text(s)
# Reuse original maintained host flags. All graph/fixture code is CPU-only.
cmds=json.loads((pathlib.Path.home()/'.cache/ds41-runs/hc-stager-control/commands.json').read_text());compile=[v.replace(oldroot,str(tree)) for v in cmds['compile']];compile[compile.index('-o')+1]=str(out/'fixture.o');compile[-1]=str(dst/'check_stager_executor.cpp');link=cmds['link'];bank=pathlib.Path.home()/'.cache/ds41-runs/hc-f32-rms-fusion-backend-v1/candidate';newlink=[]
for v in link:
 if v.endswith('/fixture.o'):v=str(out/'fixture.o')
 elif v.endswith('/fixture'):v=str(out/'fixture')
 elif pathlib.Path(v).name in ['libluce_common.a','libds41_quantization.a','libds41_checkpoint.a','libds41_roctx.a'] or ('libggml' in pathlib.Path(v).name and '.so' in v):v=str(bank/pathlib.Path(v).name)
 if v.startswith('-Wl,-rpath,'):v='-Wl,-rpath,'+str(bank)+':/opt/rocm/lib'
 newlink.append(v)
inputs={str(f):sha(f) for f in [graph,tree/'bench/hc_f32_stager_boundary_fixture.h',*src.glob('*.h'),src/'check_stager_executor.cpp']};generated={str(f):sha(f) for f in [out/'graph-observed.cpp',*dst.glob('*.h'),dst/'check_stager_executor.cpp']}
base_env=json.loads((pathlib.Path.home()/'.cache/ds41-runs/hc-collapse-direct-stager/baseline-env.json').read_text());env={k:v for k,v in base_env.items() if k.startswith(('LUCE_','GGML_','DS41_'))};env.update({'DS41_COHORT_FIXTURE':'1','DS41_COHORT_ROWS':'2048','DS41_COHORT_MEMBERS':'2','DS41_COHORT_TAIL':'6','DS41_COHORT_CANONICAL_ARENA':'1','DS41_COHORT_SHARED_MXFP8':'1','DS41_HC_STAGER_REFERENCE_ROOT':str(out/'references'),'DS41_HC_ACTUAL_WEIGHTS':str(pathlib.Path.home()/'.cache/ds41-runs/hc-f32-lt-current'),'LD_LIBRARY_PATH':str(bank)+':/opt/rocm/lib','LUCE_DS41_HC_SAME_CALL_BOUNDARY':'0'})
plan={'scope':'SOURCE ONLY no compile/GPU; two fixed OFF/ON processes','commands':[compile,newlink],'input_pins':inputs,'generated_pins':generated,'environment':env,'arms':[{'LUCE_DS41_HC_F32_RMS_DOT':'0'},{'LUCE_DS41_HC_F32_RMS_DOT':'1'}],'argv':[str(out/'fixture'),'2','3'],'reference_boundaries':31,'normal_boundary_count':12,'cancel_boundary_count':7,'restart_boundary_count':12,'bank_bytes':16<<30,'full_boundary_reference_bytes_approx':3600000000,'source_only_budget':'one hostTU~30s+link~5s; GDB180s/arm; noGPUyet','unset_environment':['DS41_COHORT_OWNER_COMPARE','DS41_HC_STAGER_DIAGNOSTIC','DS41_HC_STAGER_CONTROL','DS41_COHORT_ENGRAM','DS41_COHORT_CONE','DS41_COHORT_STATE_DUMP'],'fixture_shape':'two members/two layers/2048+2048+6 rows/ratio2/hot3','not_claimed':['checkpoint quality','official native payloads','timing','production capacity admission'],'execution_gate':'eventual OFF/ON process must verify loaded candidateDSO9d811cd8301212ae9b3ddf8664b4d897349d30506c57e41bfac7ffafb20a508a and trace actual ds4_hc_f32_partial/finish only ON/full2048; tail6 fallback','GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out/'plan.json')
