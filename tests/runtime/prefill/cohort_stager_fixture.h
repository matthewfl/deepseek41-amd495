// Actual stager/coordinator integration, synthetic immutable model only.
// This fixture does not publish production admission or claim model quality.
#include "cone_error_budget.h"
#include <map>
#include <dlfcn.h>
#include <fstream>
#include "cohort_shared_codec_fixture.h"
#include "cohort_phase_arena_fixture.h"
#include "adaptive_target_fixture.h"
#include "paged_engram_split_fixture.h"
namespace ds41_fixture {
struct PrefillCohortFixtureAccess {
 static size_t peak(const luce::common::AdaptivePrefillStager&s){return deepseek4_prefill_phase_arena_highwater(s.phase_workspace_);}
 static bool first_layer(const luce::common::AdaptivePrefillStager &s,int &position,std::vector<uint64_t>&journal) {
  if(s.layer_!=1 || !s.cpu_journal_)return false;position=s.position_;
  journal.resize(s.stride_);ggml_backend_tensor_get(s.layer_journals_[0],journal.data(),0,s.stride_*8);return true;
 }
};
}
static void check_prefill_coordinator(DeepSeek4Weights &w,ggml_backend_t backend,
 const std::shared_ptr<MandatoryWorkspaceBank>&bank,const std::vector<uint64_t>&ptr,int hot) {
 // Test-only preserved attention context BEFORE HC/FFN or phase retirement.
 // Existing graph fixture marks it output, preventing allocator reuse.
 if(const char*path=std::getenv("DS41_COHORT_ATTENTION_DUMP")){
  std::ofstream truncate(path,std::ios::binary|std::ios::trunc);need(bool(truncate),"attentiondumpopen");
  setenv("DS41_COHORT_CAPTURE_BOUNDARIES","1",1);
  ds41_test_prefill_attention_observer=[](ggml_backend_t backend,ggml_cgraph*graph,int layer,int position,int rows){
   const int observed_rows=std::getenv("DS41_COHORT_ROWS")?std::atoi(std::getenv("DS41_COHORT_ROWS")):1024;
   if(layer!=0 || position!=observed_rows || rows!=observed_rows)return;
   using Counter=size_t(*)();auto counter=reinterpret_cast<Counter>(dlsym(RTLD_DEFAULT,"ggml_backend_cuda_get_mla_prefill_two_pass_launch_count"));
   const size_t launches=counter?counter():0;
   if(std::getenv("DS41_REQUIRE_TWO_PASS"))need(launches>0,"actualstagerqualifiedtwopassdispatch");
   ggml_tensor*context=nullptr;for(int i=0;i<ggml_graph_n_nodes(graph);i++){
    auto*t=ggml_graph_node(graph,i);if(!std::strcmp(t->name,"cohort_debug_rotated"))context=t;}
   need(context&&context->type==GGML_TYPE_F32&&ggml_is_contiguous(context),"preservedattentioncontext");
   std::vector<float>values(ggml_nelements(context));ggml_backend_tensor_get(context,values.data(),0,values.size()*4);
   const uint64_t header[6]={0x4154544e53544147ull,uint64_t(layer),uint64_t(position),uint64_t(rows),values.size(),launches};
   std::ofstream dump(std::getenv("DS41_COHORT_ATTENTION_DUMP"),std::ios::binary|std::ios::app);
   dump.write(reinterpret_cast<const char*>(header),sizeof(header));dump.write(reinterpret_cast<const char*>(values.data()),values.size()*4);need(bool(dump),"attentiondumpcomplete");
   printf("STAGER_ATTENTION layer%d position%d rows%d elements%zu actual_two_pass_total%zu\n",layer,position,rows,values.size(),launches);
  };
 }
 // Optional diagnostic preload observes real mapping syscalls, without
 // changing allocation policy or adding any production metrics.
 const auto mapping_checkpoint=[](const char *label){
  using Probe=void(*)(const char*);
  if(auto probe=reinterpret_cast<Probe>(dlsym(RTLD_DEFAULT,"ds41_metadata_probe_checkpoint")))probe(label);
 };
 // Test-domain knob only; production consumes the authenticated Weights field.
 const char *state_dump=std::getenv("DS41_COHORT_STATE_DUMP");
 if(state_dump){std::ofstream truncate(state_dump,std::ios::binary|std::ios::trunc);need(bool(truncate),"state dump open");}
 const int member_rows=std::getenv("DS41_COHORT_ROWS")?std::atoi(std::getenv("DS41_COHORT_ROWS")):512;
 need(adaptive_prefill_cohort_rows_supported(member_rows),"fixtureadmittedrowprofile");
 const int members=std::getenv("DS41_COHORT_MEMBERS")?std::atoi(std::getenv("DS41_COHORT_MEMBERS")):4;
 need(members>=1&&members<=4,"fixtureinitialmembercount");
 const int tail=std::getenv("DS41_COHORT_TAIL")?std::atoi(std::getenv("DS41_COHORT_TAIL")):6;
 need(tail>=6&&tail<=8,"fixturetail6to8");
 const int N=2*member_rows+tail; // Two maximum bands plus a six-row tail.
 const bool use_engram=std::getenv("DS41_COHORT_ENGRAM")!=nullptr;
 const bool use_cone=std::getenv("DS41_COHORT_CONE")!=nullptr;
 const int layers=use_cone?4:2;
 if(use_cone){need(!use_engram&&hot==0,"conecaseindependentcompact");
  const auto common=w.layers[0];w.layers.assign(layers,common);w.n_layer=layers;w.n_swa=128;
  w.compress_ratios={2,1,1,1};w.kv_src={0,1,1,1};w.idx_src={0,1,1,1};
  w.kv_source_flags={1,1,0,0};w.index_source_flags={1,1,0,0};
  w.kv_source_layer_ids={0,1};w.index_source_layer_ids={0,1};
  setenv("LUCE_DS41_CAUSAL_DECODER_TAIL","1",1);setenv("LUCE_DS41_KV_ONLY_SOURCE_PREFIX","1",1);
 }
 const auto executed_rows=[&](int layer){if(!use_cone)return N;int count=0;
  const auto cone=ds4_prefill_layer_rows(N,layers,layer,1,w.n_swa,true);
  for(auto band:{std::pair<int,int>{0,member_rows},{member_rows,member_rows},{2*member_rows,tail}}){
   const bool kv_only=layer==1&&ds4_prefill_kv_only_band(layer,1,band.first,band.second,cone);
   if(!kv_only)count+=ds4_prefill_suffix_slice(band.first,band.second,cone.first).count;
  }return count;};
 std::vector<uint64_t>engram_pointers=ptr;
 std::unique_ptr<PagedEngramSplitFixture>engram;
 if(use_engram){need(hot==0,"engramcasecompactauthority");
  engram=std::make_unique<PagedEngramSplitFixture>(w,engram_pointers);}
 // Real registry publication owns native4 payloads; baseline remains canonical16.
 auto loader=[&](int,int expert,auto&budget)->std::shared_ptr<PinnedExpertStorage>{
  if(expert>=hot)throw luce::deepseek4::AdaptiveMixedRegistry::CapacityDeferred("fixture preserves compact expert");
  return PinnedExpertStorage::allocate_and_fill(budget,
   std::array<size_t,6>{5898240,5898240,5898240,368640,368640,368640},
   [&](size_t slot,void*dst,size_t bytes){need(hipMemcpy(dst,reinterpret_cast<const void*>(ptr[slot*6+expert]),bytes,hipMemcpyDeviceToHost)==hipSuccess,"cohortnativeownedcopy");});
 };
 auto registry=luce::deepseek4::AdaptiveMixedRegistry::create_pinned(5120,2304,6,256u<<20,
  loader,0,false,hot>0);
 const size_t stride=12+sizeof(ds41_sample_tail)/8;
 auto*jctx=ggml_init({size_t(1+2*layers)*ggml_tensor_overhead()+4096,nullptr,true});
 auto*global=ggml_new_tensor_1d(jctx,GGML_TYPE_I64,layers*stride);
 for(int il=0;il<layers;++il){w.layers[il].adaptive_expert_pointers=ggml_new_tensor_2d(jctx,GGML_TYPE_I64,6,6);
  w.layers[il].adaptive_expert_formats=ggml_new_tensor_1d(jctx,GGML_TYPE_I8,6);}
 auto*jbuf=ggml_backend_alloc_ctx_tensors(jctx,backend);need(jbuf,"cohortglobaljournal");
 const auto clear_journal=[&]{std::vector<uint64_t>zero(layers*stride,0);ggml_backend_tensor_set(global,zero.data(),0,zero.size()*8);};
 clear_journal();
 auto &L=w.layers[0];
 std::array<const void*,3>bases={L.ffn_gate_exps->data,L.ffn_up_exps->data,L.ffn_down_exps->data};
 for(auto*t:{L.ffn_gate_exps,L.ffn_up_exps,L.ffn_down_exps})
  need(ggml_cuda_ds41_register_expert_pointers(t->data,t->nb[2],6),"cohortregistercompact");
 std::vector<uint64_t>baseline(36,0);
 for(int j=0;j<3;++j){auto*t=j==0?L.ffn_gate_exps:j==1?L.ffn_up_exps:L.ffn_down_exps;
  for(int e=0;e<6;++e)baseline[j*6+e]=use_engram?engram_pointers[j*6+e]:reinterpret_cast<uintptr_t>(t->data)+size_t(e)*t->nb[2];}
 for(int il=0;il<layers;++il){
  ggml_backend_tensor_set(w.layers[il].adaptive_expert_pointers,baseline.data(),0,36*8);
  const uint8_t compact[6]={16,16,16,16,16,16};ggml_backend_tensor_set(w.layers[il].adaptive_expert_formats,compact,0,6);
  registry->bind_layer(il,w.layers[il].adaptive_expert_pointers->data,w.layers[il].adaptive_expert_formats->data,baseline);
  registry->bind_prefill_publication(il,[bases](void*device,uint64_t epoch,hipStream_t stream){
   const void*tables[3]={device,static_cast<uintptr_t*>(device)+6,static_cast<uintptr_t*>(device)+12};
   return ggml_cuda_ds41_publish_expert_triple(bases.data(),tables,6,epoch,stream);});
 }
 registry->bind_journal(global->data,layers,true);registry->initialize_paged_journal();
 if(engram){registry->bind_baseline_catalog(engram->catalog,2);registry->require_baseline_ready();
  luce::common::LinuxPressureDecision quiet;quiet.pause_promotions=false;quiet.severe=false;
  quiet.optional_headroom=0;quiet.reason=luce::common::PressureReason::quiet;registry->notify_pressure(quiet);}
 registry->maintenance_state()->foreground=1;w.adaptive_runtime=registry;
 auto stream=static_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
 registry->before_graph(stream);registry->after_graph(stream);need(hipStreamSynchronize(stream)==hipSuccess,"cohortinitialpublication");
 for(int il=0;il<layers;++il)for(int e=0;e<hot;++e)registry->request_upgrade(il,e);
 auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
 while(registry->stats().hot_versions!=size_t(layers*hot)){
  registry->before_graph(stream);registry->after_graph(stream);need(hipStreamSynchronize(stream)==hipSuccess,"cohortnativepublication");
  need(std::chrono::steady_clock::now()<deadline,"cohortnativepublicationtimeout");std::this_thread::sleep_for(std::chrono::milliseconds(1));}
 for(int il=0;il<layers;++il){uint8_t formats[6];ggml_backend_tensor_get(w.layers[il].adaptive_expert_formats,formats,0,6);
  for(int e=0;e<6;++e)need(formats[e]==(e<hot?4:16),"cohortactualmixedformats");}

 w.embedder.n_embd=5120;w.embedder.n_vocab=64;w.embedder.tok_embd_type=GGML_TYPE_F16;w.embedder.row_bytes=5120*2;
 w.embedder.tok_embd_owned.resize(size_t(64)*5120*2);
 for(size_t i=0;i<size_t(64)*5120;++i){auto v=ggml_fp32_to_fp16(std::sin(float(i)*.013f)*.1f);
  memcpy(w.embedder.tok_embd_owned.data()+i*2,&v,2);}
 w.embedder.tok_embd_bytes=w.embedder.tok_embd_owned.data();
 w.admitted_prefill_max_rows=member_rows; // Isolated serial oracle shares the SAME numerical bands.
 // Isolated component domain only, not a production allocation receipt.
 w.admitted_prefill_cohort_members=4;w.admitted_prefill_cohort_history=131072;
 w.admitted_prefill_cohort_member_rows=member_rows;
 std::array<std::vector<int32_t>,4>tokens;
 std::array<AdaptivePrefillCohortRequest,4>requests;
 for(int i=0;i<4;++i){tokens[i].resize(N);for(int t=0;t<N;++t)tokens[i][t]=(t*7+i*11)%64;
  requests[i]={uint64_t(900+i),uint64_t(10+i),i,N,N,tokens[i].data()};}
 struct State{std::vector<std::vector<float>>values;std::vector<int>counts;DeepSeek4EngramTokens engram;};
 auto snapshot=[&](DeepSeek4Cache&cache){State result;result.engram=cache.engram_tokens;
  for(int il=0;il<layers;++il){auto &c=cache.layers[il];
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
 const bool owner_compare=std::getenv("DS41_COHORT_OWNER_COMPARE")!=nullptr;
 size_t numerical_failures=0;size_t observed_phase_peak=0;
 auto compare=[&](const State&gold,const State&actual){need(std::equal(std::begin(gold.engram.token),std::end(gold.engram.token),std::begin(actual.engram.token))&&std::equal(std::begin(gold.engram.pos),std::end(gold.engram.pos),std::begin(actual.engram.pos)),"cohortisolatedengramhistory");need(gold.counts==actual.counts,"cohortcompressioncounts");
  need(gold.values.size()==actual.values.size(),"cohortstateshapes");
  for(size_t k=0;k<gold.values.size();++k){const auto m=cone_error_metrics(gold.values[k],actual.values[k]);
   printf("COHORT state%zu exact%d nmse%.9g maxabs%.9g refmax%.9g\n",k,int(m.exact),m.nmse,m.maxabs,m.refmax);
   const bool valid=m.valid&&m.nmse<=1e-7&&m.maxabs<=1e-3*std::max(1.0,m.refmax);
   if(!valid){++numerical_failures;printf("NUMERICAL_FAILURE serial-state%zu owner_compare%d\n",k,int(owner_compare));}
   if(!owner_compare)need(valid,"cohortstatenumericbudget");}};
 auto run=[&](auto &executor){std::string error;int steps=0;for(;;){auto p=executor.step(error);
  if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);
  if(p==AdaptivePrefillStager::Progress::Complete)break;need(++steps<10000,"cohortboundedsteps");if(use_engram)std::this_thread::sleep_for(std::chrono::milliseconds(1));}};
 DeepSeek4PagedTargetCapturePlan capture{{0,1},128};
 auto collect=[&](AdaptivePrefillStager &stager){observed_phase_peak=std::max(observed_phase_peak,ds41_fixture::PrefillCohortFixtureAccess::peak(stager));auto result=snapshot(*stager.completed_cache());
  auto f=stager.target_features();need(f.owner&&f.rows==128&&f.columns==10240&&f.first_position==N-128,"cohortfeaturewindow");
  result.values.emplace_back(f.data,f.data+f.rows*f.columns);
  if(state_dump){std::ofstream dump(state_dump,std::ios::binary|std::ios::app);need(bool(dump),"state dump append");
   auto write=[&](const void *data,size_t bytes){dump.write(static_cast<const char*>(data),bytes);};
   const uint64_t n=result.counts.size();write(&n,sizeof(n));write(result.counts.data(),n*sizeof(int));
   write(result.engram.token,sizeof(result.engram.token));write(result.engram.pos,sizeof(result.engram.pos));
   const uint64_t count=result.values.size();write(&count,sizeof(count));
   for(const auto &v:result.values){const uint64_t size=v.size();write(&size,sizeof(size));write(v.data(),v.size()*sizeof(float));}
   need(bool(dump),"complete state dump");
  }
  return result;};
 std::array<State,4>gold;
 std::array<std::map<int,std::vector<uint64_t>>,4>journals;
 auto metadata=registry->owner_metadata_pool();std::string error;
 for(int i=0;i<members;++i){auto serial=AdaptivePrefillStager::create(metadata,bank,backend,0,w,131072);
  need(serial->begin(requests[i].request_hash,tokens[i].data(),N,false,error,0,&capture),"cohortserialbegin");
  for(int steps=0;;++steps){auto p=serial->step(false,error);if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);
   int position=0;std::vector<uint64_t>j;
   if(ds41_fixture::PrefillCohortFixtureAccess::first_layer(*serial,position,j)){
    uint64_t routes=0;for(int e=0;e<6;++e)routes+=j[e];need(routes>0,"actualtentativejournalnonzero");
    journals[i][position]=std::move(j);}
   if(p==AdaptivePrefillStager::Progress::Complete)break;need(steps<10000,"serialboundedsteps");if(use_engram)std::this_thread::sleep_for(std::chrono::milliseconds(1));}
  gold[i]=collect(*serial);serial->reset();
  need(bank->snapshot().stager_generation==0,"serialgenerationretired");}
 mapping_checkpoint("serial_references_retired");
 if(std::getenv("DS41_COHORT_CANONICAL_ARENA"))configure_cohort_phase_arena_fixture(w,backend,member_rows,N,capture);
 clear_journal();
 AdaptivePrefillCohortCoordinator cohort(metadata,bank,backend,0,w);
 need(cohort.begin(requests.data(),size_t(members),error,&capture),"cohortactualbegin");
 need(cohort.selected_member_rows()==w.admitted_prefill_cohort_member_rows,"endpointcheckpointpreservesadmitteddispatch");
 auto ordinary=AdaptivePrefillStager::create(metadata,bank,backend,0,w,401408);
 need(ordinary->waiting_for_retired_payloads(),"ordinaryexcludedbycohortgeneration");
 const auto before_denial=bank->snapshot().used;
 need(!ordinary->begin(999,tokens[0].data(),6,false,error),"ordinaryfullbeginrejectedwhilecohortlive");
 need(bank->snapshot().used==before_denial,"excludedmodeallocatesnothing");
 need(cohort.member_count()==size_t(members),"cohortactualinitialcount");
 for(int i=members;i<4;++i)need(!cohort.member(i),"unusedmemberallocatesnothing");
 for(int steps=0;;++steps){auto p=cohort.step(error);
  if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);
  for(int i=0;i<members;++i){if(w.admitted_prefill_cohort_phase_arena_bytes)need(ds41_fixture::PrefillCohortFixtureAccess::peak(*cohort.member(i))<=w.admitted_prefill_cohort_phase_arena_bytes,"canonicalphysicalpeakwithinreceipt");int position=0;std::vector<uint64_t>j;
   if(ds41_fixture::PrefillCohortFixtureAccess::first_layer(*cohort.member(i),position,j)){
    const auto &g=journals[i].at(position);
    if(g!=j){int printed=0;for(size_t k=0;k<j.size()&&printed<8;++k)if(g[k]!=j[k]){
     printf("COHORT journal mismatch member%d position%d word%zu gold%016llx actual%016llx\n",i,position,k,(unsigned long long)g[k],(unsigned long long)j[k]);++printed;}}
    need(g==j,"perrequestbandjournalexact");}}
  if(p==AdaptivePrefillStager::Progress::Complete)break;need(steps<10000,"cohortboundedsteps");if(use_engram)std::this_thread::sleep_for(std::chrono::milliseconds(1));}
 for(int i=0;i<members;++i){need(cohort.member(i)->completed_cache(),"cohortmembercomplete");compare(gold[i],collect(*cohort.member(i)));}
 auto journal=[&]{std::vector<uint64_t>v(layers*stride);ggml_backend_tensor_get(global,v.data(),0,v.size()*8);return v;};
 auto committed=journal();
 for(int il=0;il<layers;++il){uint64_t routes=0;for(int e=0;e<6;++e)routes+=committed[il*stride+e];
  need(routes==uint64_t(members*executed_rows(il)*6),"cohortrequestroutepublication");
  for(int e=0;e<6;++e)need(committed[il*stride+6+e]==uint64_t(e<hot?members*executed_rows(il):0),"cohortnativecounterauthority");
  auto*tail=reinterpret_cast<const ds41_sample_tail*>(committed.data()+il*stride+12);
  need(tail->counter==uint64_t(members*executed_rows(il)),"cohortrequestrowpublication");}
 printf("STAGER_AUTHORITY members%d rows%d layers%d committed_routes_exact=1 native_counts_exact=1 perrequest_journals_exact=1\n",members,N,layers);
 cohort.reset();need(bank->snapshot().stager_generation==0,"cohortretirementfence");
 mapping_checkpoint("normal_cohort_retired");
 if(w.admitted_prefill_cohort_phase_arena_bytes){
  const auto saved=w.admitted_prefill_cohort_phase_arena_bytes;
  const auto before=bank->snapshot().used;w.admitted_prefill_cohort_phase_arena_bytes=1;
  bool declined=false;error="old";
  need(!cohort.begin(requests.data(),size_t(members),error,&capture,&declined)&&declined&&error.empty(),"oversizepreflightdeclinesordinary");
  need(!cohort.active()&&bank->snapshot().stager_generation==0&&bank->snapshot().used==before,"oversizepreflightrollsbackbeforepayload");
  w.admitted_prefill_cohort_phase_arena_bytes=saved;
  printf("PASS canonical preflight malformed-cap fallback, zero payload/output/journal, generation rollback\n");
 }
 clear_journal();
 need(cohort.begin(requests.data(),size_t(members),error,&capture),"cohortcancelbegin");
 for(int attempts=0;;++attempts){
  need(cohort.step(error)==AdaptivePrefillStager::Progress::Yielded,"cohortfirstlayeryield");
  int position=0;std::vector<uint64_t>j;if(ds41_fixture::PrefillCohortFixtureAccess::first_layer(*cohort.member(0),position,j))break;
  need(attempts<10000,"cohortfirstlayerboundedwait");std::this_thread::sleep_for(std::chrono::milliseconds(1));
 }
 // Tentative layer journals must not publish before the whole member chunk.
 auto tentative=journal();need(std::all_of(tentative.begin(),tentative.end(),[](uint64_t x){return x==0;}),"cohorttentativejournalsprivate");
 const int cancelled_member=members==1?0:1;
 cohort.cancel(size_t(cancelled_member));
 if(members==1)need(!cohort.active(),"singletoncancelretirescohort");
 else run(cohort);
 for(int i=0;i<members;++i)if(i!=cancelled_member)compare(gold[i],collect(*cohort.member(i)));
 auto cancelled=journal();for(int il=0;il<layers;++il){uint64_t routes=0;for(int e=0;e<6;++e)routes+=cancelled[il*stride+e];
  need(routes==uint64_t((members-1)*executed_rows(il)*6),"cancelledmemberneverpublished");
  for(int e=0;e<6;++e)need(cancelled[il*stride+6+e]==uint64_t(e<hot?(members-1)*executed_rows(il):0),"cancelnativecounterauthority");}
 cohort.reset();need(bank->snapshot().stager_generation==0,"cancelledcohortretired");
 mapping_checkpoint("cancelled_cohort_retired");
 need(ordinary->begin(999,tokens[0].data(),6,false,error),"ordinaryfullbeginaftercohortretirement");
 ordinary->reset();need(bank->snapshot().stager_generation==0,"ordinarytransitionretired");
 if(use_engram){
  need(cohort.begin(requests.data(),size_t(members),error,&capture),"cohortasyncancelbegin");cohort.reset();
  const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(10);
  while(bank->snapshot().stager_generation){
   need(!ordinary->begin(999,tokens[0].data(),6,false,error),"retiredreaderchildblocksmodechange");
   need(std::chrono::steady_clock::now()<deadline,"asyncreaderchildrenretire");
   std::this_thread::sleep_for(std::chrono::milliseconds(1));
  }
  need(ordinary->begin(999,tokens[0].data(),6,false,error),"ordinaryafterasyncchildretirement");ordinary->reset();
 }
 ordinary.reset();
 mapping_checkpoint("all_cohort_owners_retired");
 if(w.admitted_prefill_cohort_phase_arena_bytes)printf("CANONICAL_PHYSICAL highwater=%zu cap=%llu tail=%d chunks_guard=1\n",observed_phase_peak,(unsigned long long)w.admitted_prefill_cohort_phase_arena_bytes,tail);
 if(!numerical_failures)printf("PASS actual coordinator %d initial distinct requests, %d+%d+6 bands, serial-state budgets, private journals, cancellation, exclusive generation; active mixed authority synthetic model, separate Engram mode, no fullmodelquality claim\n",members,member_rows,member_rows);
 if(use_cone){need(executed_rows(1)<N&&executed_rows(2)<N&&executed_rows(3)<N,"coneactuallyskipsffnwork");
  printf("PASS actual four-layer causal cone and KV-only cut, executed FFN rows %d/%d/%d/%d per member\n",executed_rows(0),executed_rows(1),executed_rows(2),executed_rows(3));}
 registry->shutdown_maintenance();w.adaptive_runtime.reset();registry.reset();
 if(engram){engram.reset();printf("PASS real Engram table/nonzero projection, per-member async readers/history, multi-band cancel and retired child tickets\n");}
 ggml_backend_buffer_free(jbuf);ggml_free(jctx);
 if(numerical_failures){printf("OWNER_COMPARE complete numerical_failures%zu; serial quality remains FAILED\n",numerical_failures);need(false,"cohortstatenumericbudget");}
}
