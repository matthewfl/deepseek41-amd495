#pragma once
static int hc_stager_phase=0;
// Test-only observation of the actual serving prepare/finish path. No runtime ABI.
#include <tuple>
#include <map>
#include <memory>
#include <cstdio>
#include <string>
struct HcStagerBoundaryFixture {
 using Key=std::tuple<int,uint64_t,int,int>;
 struct File {FILE*p;File(const std::string&path,bool read):p(std::fopen(path.c_str(),read?"rb":"wb")){need(p,"HC boundary persistent reference file");}~File(){std::fclose(p);}};
 std::string root;
 std::map<Key,std::unique_ptr<File>> references;
 std::map<Key,size_t> observed;
 std::map<Key,uint64_t> residual_hashes;
 bool candidate=false;size_t failures=0;size_t fields=0,heads=0;double worst_nmse=0,worst_abs=0;
 DeepSeek4Weights&w;
 explicit HcStagerBoundaryFixture(DeepSeek4Weights&weights):w(weights){
  const char*path=std::getenv("DS41_HC_STAGER_REFERENCE_ROOT");need(path&&*path,"HC reference root required");root=path;
  const char*mode=std::getenv("LUCE_DS41_HC_F32_RMS_DOT");need(mode&&(!std::strcmp(mode,"0")||!std::strcmp(mode,"1")),"fixed process fusion policy required");candidate=!std::strcmp(mode,"1");
  ds41_test_prefill_finished_observer=[this](ggml_backend_t backend,const AdaptivePrefillLayerBoundary&b,ggml_tensor*r){
   const Key key{hc_stager_phase,b.request_hash,b.layer,b.position};
   need(r&&ggml_is_contiguous(r)&&r->type==GGML_TYPE_F32,"hc actual residual layout");
   need(b.split&&ggml_is_contiguous(b.split)&&b.split->type==GGML_TYPE_F32,"hc actual split layout");
   need(b.pre_coefficients&&b.pre_coefficient_count>=size_t(b.rows)*4,"hc actual pre owner");
   need(!references.count(key),"exactly once cohort boundary per phase");
   const std::string path=root+"/"+std::to_string(hc_stager_phase)+"-"+std::to_string(b.request_hash)+"-"+std::to_string(b.layer)+"-"+std::to_string(b.position)+".bin";
   auto owner=std::make_unique<File>(path,candidate);FILE*f=owner->p;references.emplace(key,std::move(owner));++observed[key];
   auto check=[&](const char*label,const float*values,size_t count){
    for(size_t i=0;i<count;++i)need(std::isfinite(values[i]),"finite actual boundary");
    if(!candidate){need(std::fwrite(values,4,count,f)==count,"write full boundary reference");return;}
    std::vector<float>gold(count);need(std::fread(gold.data(),4,count,f)==count,"read full boundary reference");
    std::vector<float>actual(values,values+count);auto m=cone_error_metrics(gold,actual);
    if(!std::strcmp(label,"head")){auto g=std::max_element(gold.begin(),gold.end())-gold.begin(),a=std::max_element(actual.begin(),actual.end())-actual.begin();size_t rank=1;for(float v:actual)rank+=v>actual[g];printf("HC_STAGER_HEAD gold_top1=%zu actual_top1=%zu agreement=%d gold_rank=%zu\n",size_t(g),size_t(a),int(g==a),rank);}
    printf("HC_STAGER field=%s request=%llu layer=%d pos=%d rows=%d elements=%zu exact=%d nmse=%.9g maxabs=%.9g refmax=%.9g\n",label,(unsigned long long)b.request_hash,b.layer,b.position,b.rows,count,int(m.exact),m.nmse,m.maxabs,m.refmax);
    const bool valid=m.valid&&m.refmax>1e-15&&m.nmse<=1e-7&&m.maxabs<=1e-3*std::max(1.,m.refmax);
    if(!valid){++failures;need(false,"full actual boundary numeric budget");}
    worst_nmse=std::max(worst_nmse,m.nmse);worst_abs=std::max(worst_abs,m.maxabs);++fields;
   };
   std::vector<float>res(ggml_nelements(r));ggml_backend_tensor_get(r,res.data(),0,res.size()*4);check("canonicalR",res.data(),res.size());
   if(!candidate){uint64_t h=1469598103934665603ull;for(const auto value:res){uint32_t bits;std::memcpy(&bits,&value,4);h=(h^bits)*1099511628211ull;}residual_hashes[key]=h;}
   std::vector<float>split(ggml_nelements(b.split));ggml_backend_tensor_get(b.split,split.data(),0,split.size()*4);check("split",split.data(),split.size());
   check("pre",b.pre_coefficients,size_t(b.rows)*4);
   if(b.layer==w.n_layer-1){
    std::vector<float>input(5120);ds4_hc_collapse(input.data(),res.data()+size_t(b.rows-1)*20480,b.pre_coefficients+size_t(b.rows-1)*4,5120,4);
    DeepSeek4CachedDecodeOutputGraph head;need(build_cached_decode_output_graph(head,backend,w,1),"actual boundary head build");
    ggml_backend_tensor_set(head.sg.hidden_input,input.data(),0,input.size()*4);
    need(ggml_backend_graph_compute(backend,head.sg.gf)==GGML_STATUS_SUCCESS,"actual boundary head compute");
    std::vector<float>logits(64);ggml_backend_tensor_get(head.sg.logits,logits.data(),0,logits.size()*4);head.free();check("head",logits.data(),logits.size());++heads;
   }
   auto discrete=[&](const char*label,const void*data,size_t bytes,bool strict){
    if(!candidate){need(std::fwrite(data,1,bytes,f)==bytes,"write discrete boundary");return;}
    std::vector<uint8_t>gold(bytes);need(std::fread(gold.data(),1,bytes,f)==bytes,"read discrete boundary");size_t changed=0;auto*p=static_cast<const uint8_t*>(data);for(size_t i=0;i<bytes;++i)changed+=gold[i]!=p[i];
    printf("HC_STAGER_DISCRETE field=%s request=%llu layer=%d pos=%d differing_bytes=%zu bytes=%zu\n",label,(unsigned long long)b.request_hash,b.layer,b.position,changed,bytes);
    if(strict)need(!changed,"actual route counters and journal identities");
   };
   std::vector<uint64_t>journal(ggml_nbytes(b.journal)/8);ggml_backend_tensor_get(b.journal,journal.data(),0,journal.size()*8);
   discrete("usage",journal.data(),12*8,true);
   auto*tail=reinterpret_cast<const ds41_sample_tail*>(journal.data()+12);discrete("journal_header",tail,8*8,true);
   for(const auto&record:tail->records){discrete("sample_identity",&record,4*8,true);discrete("expert_ids",record.ids,sizeof(record.ids),true);discrete("sample_formats",record.formats,sizeof(record.formats),true);if(record.sequence){check("routing",record.routing,6);check("sample",record.values,5120);}else{discrete("unused_routing",record.routing,sizeof(record.routing),true);discrete("unused_sample",record.values,sizeof(record.values),true);}}
   auto*selected=b.cache->layer_range_cache->index_selection.rows;
   const uint64_t count=selected?uint64_t(selected->ne[0])*b.rows:0;discrete("selection_count",&count,sizeof(count),true);
   if(count){need(selected->type==GGML_TYPE_I32&&b.selection_first>=0&&b.selection_first+b.rows<=selected->ne[1],"actual selection carrier extent");std::vector<int32_t>ids(count);for(int row=0;row<b.rows;++row)ggml_backend_tensor_get(selected,ids.data()+size_t(row)*selected->ne[0],size_t(b.selection_first+row)*selected->nb[1],size_t(selected->ne[0])*4);discrete("selected_ids",ids.data(),ids.size()*4,true);}
   if(candidate)need(std::fgetc(f)==EOF,"whole baseline boundary consumed");
   std::fflush(f);
  };
 }
 void complete(){need(references.size()==31,"12normal +7cancel +12restart boundaries observed");for(auto&v:observed)need(v.second==1,"once-only complete boundary");printf("HC_STAGER_COMPLETE arm%d boundaries%zu fields%zu heads%zu worst_nmse%.9g worst_abs%.9g\n",int(candidate),references.size(),fields,heads,worst_nmse,worst_abs);}
 ~HcStagerBoundaryFixture(){ds41_test_prefill_finished_observer={};}
};

static void hc_stager_journal_compare(const std::vector<uint64_t>&a,const std::vector<uint64_t>&b,int layers=1){
 need(a.size()==b.size()&&a.size()%layers==0,"journal shape");const size_t stride=a.size()/layers;
 auto numeric=[](const float*a,const float*b,size_t n){std::vector<float>x(a,a+n),y(b,b+n);auto m=cone_error_metrics(x,y);need(m.valid&&m.nmse<=1e-7&&m.maxabs<=1e-3*std::max(1.,m.refmax),"journal floats unchanged numerical gate");};
 for(int il=0;il<layers;++il){const uint64_t*x=a.data()+il*stride,*y=b.data()+il*stride;need(!std::memcmp(x,y,12*8),"journal integer usage exact");auto*tx=reinterpret_cast<const ds41_sample_tail*>(x+12);auto*ty=reinterpret_cast<const ds41_sample_tail*>(y+12);need(!std::memcmp(tx,ty,8*8),"journal header exact");for(int r=0;r<DS41_SAMPLE_SLOTS;++r){auto&u=tx->records[r];auto&v=ty->records[r];need(!std::memcmp(&u,&v,4*8)&&!std::memcmp(u.ids,v.ids,sizeof(u.ids))&&!std::memcmp(u.formats,v.formats,sizeof(u.formats)),"journal sample identities exact");numeric(u.routing,v.routing,6);numeric(u.values,v.values,5120);}}
}
