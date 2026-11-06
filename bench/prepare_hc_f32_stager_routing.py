#!/usr/bin/env python3
"""Generate diagnostic-only HC snapshots around the failed first boundary."""
import argparse,pathlib,subprocess,json,hashlib,difflib
p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();out=a.output.resolve();repo=pathlib.Path(__file__).resolve().parents[1];subprocess.run(['python3',str(repo/'bench/prepare_hc_f32_stager_qualification.py'),'--output',str(out)],check=True)
def once(s,x,y):assert s.count(x)==1,x[:100];return s.replace(x,y)
p=out/'graph-observed.cpp';s=p.read_text();original=s
needle='static thread_local std::function<void(ggml_backend_t,const AdaptivePrefillLayerBoundary&,ggml_tensor*)> ds41_test_prefill_finished_observer;'
extra=r'''
#include "ggml-ds41-bulk.h"
static void hc_causal_bytes(const ggml_tensor*t,size_t off,size_t bytes,const char*label){
 const char*root=std::getenv("DS41_HC_CAUSAL_DIR");const char*arm=std::getenv("LUCE_DS41_HC_F32_RMS_DOT");GGML_ASSERT(t&&off+bytes<=ggml_nbytes(t));std::vector<unsigned char>data(bytes);ggml_backend_tensor_get(t,data.data(),off,bytes);std::ofstream file(std::string(root)+"/arm"+arm+"-routing-"+label+".bin",std::ios::binary);file.write((const char*)data.data(),bytes);GGML_ASSERT(file.good());printf("HC_ROUTING arm%s field%s bytes%zu offset%zu\n",arm,label,bytes,off);
}

static void hc_causal_tensor(ggml_backend_t backend,const ggml_tensor*t,const char*role,const char*label){
 const char*root=std::getenv("DS41_HC_CAUSAL_DIR");if(!root)return;
 GGML_ASSERT(t&&t->type==GGML_TYPE_F32&&ggml_is_contiguous(t));
 std::vector<float>values(ggml_nelements(t));ggml_backend_tensor_get(t,values.data(),0,values.size()*4);
 const char*arm=std::getenv("LUCE_DS41_HC_F32_RMS_DOT");std::string path=std::string(root)+"/arm"+arm+"-"+role+"-"+label+".f32";
 std::ofstream file(path,std::ios::binary);file.write(reinterpret_cast<const char*>(values.data()),values.size()*4);GGML_ASSERT(file.good());
 printf("HC_CAUSAL arm%s role%s field%s elements%zu ne0%lld ne1%lld\n",arm,role,label,values.size(),(long long)t->ne[0],(long long)t->ne[1]);
}
static void hc_causal_pre(ggml_backend_t backend,const DeepSeek4PrefillHcPreGraph&pre,const char*role){
 hc_causal_tensor(backend,pre.sg.inp_embed,role,"input");hc_causal_tensor(backend,pre.split,role,"split");hc_causal_tensor(backend,pre.sg.hidden_states,role,"collapse");if(pre.prev_pre)hc_causal_tensor(backend,pre.prev_pre,role,"previous_pre");
 bool found=false;for(int i=0;i<ggml_graph_n_nodes(pre.sg.gf);++i){auto*t=ggml_graph_node(pre.sg.gf,i);if(t->op==GGML_OP_MUL_MAT&&t->ne[0]==24&&t->ne[1]==2048){GGML_ASSERT(!found);found=true;hc_causal_tensor(backend,t,role,"mix");}}GGML_ASSERT(found);
}
'''
s=once(s,needle,needle+extra)
s=once(s,'    ggml_tensor * mix = ggml_mul_mat(out.sg.ctx, fn_weights, normed);','''    ggml_tensor * mix = ggml_mul_mat(out.sg.ctx, fn_weights, normed);
#if defined(DS41_PREFILL_METADATA_OWNER_TEST)
    if(std::getenv("DS41_HC_CAUSAL_DIR"))ggml_set_output(mix); // norm stays elidable; preserve mix for observation
#endif''')
needle='            take_own_hc_pre(prefill_hc_pre_graph);';assert s.count(needle)==2
for role in ['attn','ffn']:
 insertion=needle+f'''
#if defined(DS41_PREFILL_METADATA_OWNER_TEST)
            if(phase&&phase->request_hash==900&&il==0&&kv_start==0&&n_tokens==2048)hc_causal_pre(backend,prefill_hc_pre_graph,"{role}");
#endif'''
 index=s.index(needle);s=s[:index]+s[index:].replace(needle,insertion,1)
 # Prevent finding the same inserted needle for the second role.
 s=s[:index]+s[index:].replace(needle,'            take_own_hc_pre( prefill_hc_pre_graph );',1)
needle='    auto &post = cache.layer_range_cache->prefill_hc_post_graph;';s=once(s,needle,'''#if defined(DS41_PREFILL_METADATA_OWNER_TEST)
    if(b.request_hash==900&&b.layer==0&&b.position==0){hc_causal_tensor(backend,ffn_output,"finish","ffn_output");hc_causal_tensor(backend,b.residual_hc,"finish","residual_input");hc_causal_tensor(backend,b.split,"finish","split");
      for(int i=2;i<=5;++i)hc_causal_bytes(completion->src[i],0,ggml_nbytes(completion->src[i]),i==2?"ids":i==3?"weights":i==4?"journal":"formats");
      auto*bulk=ffn_output;while(bulk->view_src)bulk=bulk->view_src;GGML_ASSERT(bulk->op==GGML_OP_DS41_BULK_FFN);auto*scratch=bulk->src[5];int inter=0;memcpy(&inter,bulk->op_params,4);const int tokens=bulk->ne[1],dim=bulk->ne[0],routes=bulk->src[1]->ne[0],experts=bulk->src[4]->ne[0];auto layout=ggml_ds41_bulk_layout(dim,inter,routes,tokens,experts);GGML_ASSERT(layout.bytes<=ggml_nbytes(scratch));
      hc_causal_bytes(scratch,layout.compact_input,size_t(tokens)*dim*2,"compact_input_bf16");hc_causal_bytes(scratch,layout.native_input,size_t(tokens)*dim*2,"native_input_fp8rounded_bf16");hc_causal_bytes(scratch,layout.hidden,size_t(tokens)*routes*inter*2,"hidden_bf16");hc_causal_bytes(scratch,layout.native_hidden,size_t(tokens)*routes*inter*2,"native_hidden");
      hc_causal_bytes(scratch,layout.ids_src,size_t(tokens)*routes*4,"ids_src");hc_causal_bytes(scratch,layout.ids_dst,size_t(tokens)*routes*4,"ids_dst");hc_causal_bytes(scratch,layout.bounds,size_t(experts+1)*4,"bounds");hc_causal_bytes(scratch,layout.desc_big,size_t(layout.big_tiles)*4,"desc_big");hc_causal_bytes(scratch,layout.desc_small,size_t(layout.small_tiles)*4,"desc_small");
    }
#endif
'''+needle)
p.write_text(s);(out/'causal-observer.patch').write_text(''.join(difflib.unified_diff(original.splitlines(True),s.splitlines(True),fromfile='qualified-observed.cpp',tofile='causal-observed.cpp')))
p=out/'prefill/hc_f32_stager_boundary_fixture.h';s=p.read_text();needle='    const bool valid=m.valid&&m.refmax>1e-15';insert='''    if(b.request_hash==900&&b.layer==0&&b.position==0){const char*dir=std::getenv("DS41_HC_CAUSAL_DIR");const char*arm=std::getenv("LUCE_DS41_HC_F32_RMS_DOT");if(dir){std::ofstream dump(std::string(dir)+"/arm"+arm+"-finish-"+label+".f32",std::ios::binary);dump.write(reinterpret_cast<const char*>(values),count*4);need(dump.good(),"failed ON tensor snapshot exported before gate");}}
''';s=once(s,needle,insert+needle);p.write_text(s)
p=out/'plan.json';j=json.loads(p.read_text());j['generated_pins']={f:hashlib.sha256(pathlib.Path(f).read_bytes()).hexdigest() for f in j['generated_pins']};(out/'causal').mkdir();j['environment']['DS41_HC_CAUSAL_DIR']=str(out/'causal');j['scope']='DIAGNOSTIC ONLY same older3408-derived bank; not current selector MMB; no full qualification';j['observational_change']='retain mix OUTPUT, norm still elidable; pre/post snapshot only; original arithmetic/gates unchanged';p.write_text(json.dumps(j,indent=2)+'\n');print(p)
