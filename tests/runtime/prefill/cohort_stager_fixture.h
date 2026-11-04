// Actual stager/coordinator integration, synthetic immutable model only.
// This fixture does not publish production admission or claim model quality.
#include "cone_error_budget.h"
#include <map>
namespace ds41_fixture {
struct PrefillCohortFixtureAccess {
 static bool first_layer(const luce::common::AdaptivePrefillStager &s,int &position,std::vector<uint64_t>&journal) {
  if(s.layer_!=1 || !s.cpu_journal_)return false;position=s.position_;
  journal.assign(s.cpu_journal_,s.cpu_journal_+s.stride_);return true;
 }
};
}
static void check_prefill_coordinator(DeepSeek4Weights &w,ggml_backend_t backend,
 const std::shared_ptr<MandatoryWorkspaceBank>&bank,const std::vector<uint64_t>&ptr) {
 constexpr int N=1030; // 512 + 512 + 6: exercise band-local shared selection.
 auto registry=luce::deepseek4::AdaptiveMixedRegistry::create_pinned(5120,2304,6,1u<<20,
  [](int,int,auto&)->std::shared_ptr<PinnedExpertStorage>{return {};},0,false,false);
 const size_t stride=12+sizeof(ds41_sample_tail)/8;
 auto*jctx=ggml_init({ggml_tensor_overhead()+4096,nullptr,true});
 auto*global=ggml_new_tensor_1d(jctx,GGML_TYPE_I64,2*stride);
 auto*jbuf=ggml_backend_alloc_ctx_tensors(jctx,backend);need(jbuf,"cohortglobaljournal");
 ggml_backend_buffer_clear(jbuf,0);
 auto &L=w.layers[0];
 std::array<const void*,3>bases={L.ffn_gate_exps->data,L.ffn_up_exps->data,L.ffn_down_exps->data};
 for(auto*t:{L.ffn_gate_exps,L.ffn_up_exps,L.ffn_down_exps})
  need(ggml_cuda_ds41_register_expert_pointers(t->data,t->nb[2],6),"cohortregistercompact");
 for(int il=0;il<2;++il){
  registry->bind_layer(il,L.adaptive_expert_pointers->data,L.adaptive_expert_formats->data,ptr);
  registry->bind_prefill_publication(il,[bases](void*device,uint64_t epoch,hipStream_t stream){
   const void*tables[3]={device,static_cast<uintptr_t*>(device)+6,static_cast<uintptr_t*>(device)+12};
   return ggml_cuda_ds41_publish_expert_triple(bases.data(),tables,6,epoch,stream);});
 }
 registry->bind_journal(global->data,2,true);registry->initialize_paged_journal();
 registry->maintenance_state()->foreground=1;w.adaptive_runtime=registry;
 w.embedder.n_embd=5120;w.embedder.n_vocab=64;w.embedder.tok_embd_type=GGML_TYPE_F16;w.embedder.row_bytes=5120*2;
 w.embedder.tok_embd_owned.resize(size_t(64)*5120*2);
 for(size_t i=0;i<size_t(64)*5120;++i){auto v=ggml_fp32_to_fp16(std::sin(float(i)*.013f)*.1f);
  memcpy(w.embedder.tok_embd_owned.data()+i*2,&v,2);}
 w.embedder.tok_embd_bytes=w.embedder.tok_embd_owned.data();
 w.admitted_prefill_max_rows=512;
 // Isolated component domain only, not a production allocation receipt.
 w.admitted_prefill_cohort_members=4;w.admitted_prefill_cohort_history=131072;
 w.admitted_prefill_cohort_member_rows=512;
 std::array<std::vector<int32_t>,4>tokens;
 std::array<AdaptivePrefillCohortRequest,4>requests;
 for(int i=0;i<4;++i){tokens[i].resize(N);for(int t=0;t<N;++t)tokens[i][t]=(t*7+i*11)%64;
  requests[i]={uint64_t(900+i),uint64_t(10+i),i,N,0,tokens[i].data()};}
 struct State{std::vector<std::vector<float>>values;std::vector<int>counts;};
 auto snapshot=[&](DeepSeek4Cache&cache){State result;
  for(int il=0;il<2;++il){auto &c=cache.layers[il];
   result.counts.push_back(c.n_comp);result.counts.push_back(c.n_index_comp);
   auto copy=[&](ggml_tensor*t,size_t rows=0){if(!t)return;
    size_t bytes=rows?std::min(ggml_nbytes(t),rows*t->nb[1]):ggml_nbytes(t);
    std::vector<float>v(bytes/ggml_type_size(t->type));
    if(t->type==GGML_TYPE_F32)ggml_backend_tensor_get(t,v.data(),0,bytes);
    else{need(t->type==GGML_TYPE_F16,"cohortstatefloat");std::vector<ggml_fp16_t>h(v.size());
     ggml_backend_tensor_get(t,h.data(),0,bytes);for(size_t k=0;k<v.size();++k)v[k]=ggml_fp16_to_fp32(h[k]);}
    result.values.push_back(std::move(v));};
   copy(c.raw_kv);copy(c.comp_kv,size_t(c.n_comp));copy(c.index_comp_kv,size_t(c.n_index_comp));
   copy(c.attn_compressor.state_kv);copy(c.attn_compressor.state_score);
   copy(c.indexer_compressor.state_kv);copy(c.indexer_compressor.state_score);
  }return result;};
 auto compare=[&](const State&gold,const State&actual){need(gold.counts==actual.counts,"cohortcompressioncounts");
  need(gold.values.size()==actual.values.size(),"cohortstateshapes");
  for(size_t k=0;k<gold.values.size();++k){const auto m=cone_error_metrics(gold.values[k],actual.values[k]);
   printf("COHORT state%zu exact%d nmse%.9g maxabs%.9g refmax%.9g\n",k,int(m.exact),m.nmse,m.maxabs,m.refmax);
   need(m.valid&&m.nmse<=1e-7&&m.maxabs<=1e-3*std::max(1.0,m.refmax),"cohortstatenumericbudget");}};
 auto run=[&](auto &executor){std::string error;int steps=0;for(;;){auto p=executor.step(error);
  if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);
  if(p==AdaptivePrefillStager::Progress::Complete)break;need(++steps<32,"cohortboundedsteps");}};
 DeepSeek4PagedTargetCapturePlan capture{{0,1},128};
 auto collect=[&](AdaptivePrefillStager &stager){auto result=snapshot(*stager.completed_cache());
  auto f=stager.target_features();need(f.owner&&f.rows==128&&f.columns==10240&&f.first_position==N-128,"cohortfeaturewindow");
  result.values.emplace_back(f.data,f.data+f.rows*f.columns);return result;};
 std::array<State,4>gold;
 std::array<std::map<int,std::vector<uint64_t>>,4>journals;
 auto metadata=registry->owner_metadata_pool();std::string error;
 for(int i=0;i<4;++i){auto serial=AdaptivePrefillStager::create(metadata,bank,backend,0,w,131072);
  need(serial->begin(requests[i].request_hash,tokens[i].data(),N,false,error,0,&capture),"cohortserialbegin");
  for(int steps=0;;++steps){auto p=serial->step(false,error);if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);
   int position=0;std::vector<uint64_t>j;
   if(ds41_fixture::PrefillCohortFixtureAccess::first_layer(*serial,position,j))journals[i][position]=std::move(j);
   if(p==AdaptivePrefillStager::Progress::Complete)break;need(steps<32,"serialboundedsteps");}
  gold[i]=collect(*serial);serial->reset();
  need(bank->snapshot().stager_generation==0,"serialgenerationretired");}
 ggml_backend_buffer_clear(jbuf,0);
 AdaptivePrefillCohortCoordinator cohort(metadata,bank,backend,0,w);
 need(cohort.begin(requests,error,&capture),"cohortactualbegin");
 auto ordinary=AdaptivePrefillStager::create(metadata,bank,backend,0,w,401408);
 need(ordinary->waiting_for_retired_payloads(),"ordinaryexcludedbycohortgeneration");
 for(int steps=0;;++steps){auto p=cohort.step(error);
  if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);
  for(int i=0;i<4;++i){int position=0;std::vector<uint64_t>j;
   if(ds41_fixture::PrefillCohortFixtureAccess::first_layer(*cohort.member(i),position,j))
    need(journals[i].at(position)==j,"perrequestbandjournalexact");}
  if(p==AdaptivePrefillStager::Progress::Complete)break;need(steps<32,"cohortboundedsteps");}
 for(int i=0;i<4;++i){need(cohort.member(i)->completed_cache(),"cohortmembercomplete");compare(gold[i],collect(*cohort.member(i)));}
 auto journal=[&]{std::vector<uint64_t>v(2*stride);ggml_backend_tensor_get(global,v.data(),0,v.size()*8);return v;};
 auto committed=journal();
 for(int il=0;il<2;++il){uint64_t routes=0;for(int e=0;e<6;++e)routes+=committed[il*stride+e];
  need(routes==uint64_t(4*N*6),"cohortrequestroutepublication");
  auto*tail=reinterpret_cast<const ds41_sample_tail*>(committed.data()+il*stride+12);
  need(tail->counter==4*N,"cohortrequestrowpublication");}
 cohort.reset();need(bank->snapshot().stager_generation==0,"cohortretirementfence");
 ggml_backend_buffer_clear(jbuf,0);
 need(cohort.begin(requests,error,&capture),"cohortcancelbegin");
 need(cohort.step(error)==AdaptivePrefillStager::Progress::Yielded,"cohortfirstlayeryield");
 // Tentative layer journals must not publish before the whole member chunk.
 auto tentative=journal();need(std::all_of(tentative.begin(),tentative.end(),[](uint64_t x){return x==0;}),"cohorttentativejournalsprivate");
 cohort.cancel(1);run(cohort);
 for(int i:{0,2,3})compare(gold[i],collect(*cohort.member(i)));
 auto cancelled=journal();for(int il=0;il<2;++il){uint64_t routes=0;for(int e=0;e<6;++e)routes+=cancelled[il*stride+e];
  need(routes==uint64_t(3*N*6),"cancelledmemberneverpublished");}
 cohort.reset();ordinary.reset();need(bank->snapshot().stager_generation==0,"cancelledcohortretired");
 printf("PASS actual coordinator four distinct requests, 512+512+6 bands, serial-state budgets, private journals, cancellation, exclusive generation; compact synthetic model, no Engram/quality claim\n");
 w.adaptive_runtime.reset();registry.reset();ggml_backend_buffer_free(jbuf);ggml_free(jctx);
}
