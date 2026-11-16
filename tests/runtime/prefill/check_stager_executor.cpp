#include "deepseek4/paged_target_feature_storage.h"
// Actual DS4 graph implementation, bounded synthetic one-layer weights, no model/NVMe.
#define DS41_PREFILL_METADATA_OWNER_TEST 1
#define DS41_COHORT_GRAPH_FIXTURE 1
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/deepseek4_snapshot.h"
#include "deepseek4/deepseek4_paged_prefix.h"
#include <random>
#include "deepseek4/adaptive_prefill_policy.h"
#include "deepseek4/adaptive_prefill_handoff.h"
#include "deepseek4/adaptive_prefill_stager.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "deepseek4/adaptive_mixed_registry.h"
#include <cstdio>
using namespace luce::common;
static void need(bool b,const char*m){if(!b)throw std::runtime_error(m);}
#include "stager_cone_fixture.h"
#include "mtp_handoff_fixture.h"
#include "random_target_fixture.h"
#include "cohort_stager_fixture.h"
static void check(int ratio,int hot){
 AdaptivePrefillProfile profile{true,true,ds4_env_flag("LUCE_DS41_MONOLITHIC_LAYER_MAJOR"),ds4_env_flag("LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC"),ds4_env_flag("LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL")};
 if(const char*error=ds41_stager_profile_error(profile))throw std::runtime_error(error);
 printf("PROFILE staggered1 dense1 monolithic1 GPUHC1 deviceResidual1 ratio%d hot%d\n",ratio,hot);
 auto backend=ggml_backend_cuda_init(0);need(backend,"backend");
 auto test_metadata=PinnedOwnerPool::create();auto test_bank=MandatoryWorkspaceBank::create_pinned(test_metadata,(std::getenv("DS41_COHORT_FIXTURE")?16ull:4ull)<<30);
 auto test_provider=std::make_shared<MandatoryWorkspaceCudaProvider>(test_bank,256u<<20);
 need(ggml_backend_cuda_set_workspace_provider(backend,test_provider),"componentphysicalproviderattach");
 test_bank->set_coverage(MandatoryWorkspaceBank::Required); // Isolated test domain, never production attestation.
 DeepSeek4Weights w;
 std::vector<uint64_t> ptr;
 ds41_fixture::initialize_random_target(w, backend, ratio, hot, ptr);
 auto &L = w.layers[0];

 if(std::getenv("DS41_PAGED_RESIZE_FIXTURE")) {
  DeepSeek4PagedCache cache;
  need(create_deepseek4_paged_cache(backend,w,2,1024,2,cache),"resizeinitialcache");
  auto *pool=cache.pool.get();
  PagedKvSequenceHandle handle;
  need(pool->acquire_reserved(901,256,handle)==PagedKvStatus::Ok,"resizeadmission");
  need(bool(pool->append(handle,256)),"resizeappend");
  PagedKvPrefix prefix;
  PagedKvPrefixCopy copy;
  need(pool->retain_prefix(handle,256,prefix,copy)==PagedKvStatus::Ok,"resizeprefix");
  auto tensors=[](DeepSeek4PagedCache &c){
   std::vector<ggml_tensor*> out;
   for(auto &l:c.layers)for(auto *t:{l.raw_kv,l.comp_kv,l.index_comp_kv,
       l.attn_compressor.state_kv,l.attn_compressor.state_score,
       l.indexer_compressor.state_kv,l.indexer_compressor.state_score})if(t)out.push_back(t);
   return out;
  };
  std::vector<std::vector<uint8_t>> original;
  for(auto *t:tensors(cache)){
   original.emplace_back(ggml_nbytes(t));auto &bytes=original.back();
   for(size_t i=0;i<bytes.size();++i)bytes[i]=uint8_t(i*13+original.size()*17);
   ggml_backend_tensor_set(t,bytes.data(),0,bytes.size());
  }
  cache.engram_tokens[0].put(255,123);
  const auto original_bytes=cache.plan.total_persistent_bytes;
  const auto original_buffer_bytes=ggml_backend_buffer_get_size(cache.buf);
  auto verify=[&]{
   auto current=tensors(cache);need(current.size()==original.size(),"resizetensorroster");
   for(size_t i=0;i<current.size();++i){
    std::vector<uint8_t> bytes(original[i].size());
    ggml_backend_tensor_get(current[i],bytes.data(),0,bytes.size());
    need(bytes==original[i],"resizepayloadexact");
   }
   need(cache.pool.get()==pool&&prefix.valid(),"resizepoolidentityandleases");
   need(cache.engram_tokens[0].at(255)==123,"resizeengramhistory");
  };
  need(!resize_deepseek4_paged_cache(backend,w,1,cache),"resizecannotdroplivepage");
  for(auto blocks:{8u,3u,16u,2u}){
   need(resize_deepseek4_paged_cache(backend,w,blocks,cache),"resizephysicalbuffer");
   verify();need(cache.plan.physical_blocks==blocks,"resizepublishedcapacity");
  }
  need(cache.plan.total_persistent_bytes==original_bytes,"resizeshrinkphysicalbytes");
  need(pool->release(handle)==PagedKvStatus::Ok,"resizereleaseactive");
  prefix.reset();
  need(resize_deepseek4_paged_cache(backend,w,1,cache),"resizeaftereviction");
  need(cache.plan.total_persistent_bytes<original_bytes,"resizeactuallyreleasespayload");
  need(ggml_backend_buffer_get_size(cache.buf)<original_buffer_bytes,"resizesmallerphysicalbuffer");
  free_deepseek4_paged_cache(cache);
  deepseek4_release_runtime_graphs(w);w.shared_hc_mirrors.reset();ggml_backend_buffer_free(w.buf);ggml_free(w.ctx);
  ggml_backend_cuda_trim_pool(backend);
  need(ggml_backend_cuda_clear_workspace_provider(0,test_provider),"resizephysicalproviderclear");
  ggml_backend_free(backend);test_provider->context_destroyed();
  need(test_bank->snapshot().used==0,"resizeallphysicalticketsrefunded");
  printf("PASS physical KV growth/shrink: byte-exact planes, live prefix leases, Engram, real buffer sizing and owner refunds\n");return;
 }
 if(std::getenv("DS41_CONE_FIXTURE")) {
  check_stager_cone(w,backend,test_bank,ptr);
  deepseek4_release_runtime_graphs(w);w.shared_hc_mirrors.reset();ggml_backend_buffer_free(w.buf);ggml_free(w.ctx);
  ggml_backend_cuda_trim_pool(backend);need(ggml_backend_cuda_clear_workspace_provider(0,test_provider),"coneproviderclear");
  ggml_backend_free(backend);test_provider->context_destroyed();need(test_bank->snapshot().used==0,"coneticketsrefunded");return;
 }
 w.layers[1]=w.layers[0]; // bounded two-layer fixture; immutable weight sharing is explicit
 if(std::getenv("DS41_COHORT_FIXTURE")) {
  const char *owner=std::getenv("DS41_METADATA_OWNER_TEST_MODE");
  if(owner && std::strcmp(owner,"per_member") && std::strcmp(owner,"generation"))
   throw std::invalid_argument("invalid fixture metadata owner selector");
  ds41_test_per_member_metadata=owner&&!std::strcmp(owner,"per_member");
  printf("METADATA_OWNER_TEST mode=%s shared_codec=%s\n",ds41_test_per_member_metadata?"per_member":"generation",
   std::getenv("DS41_COHORT_SHARED_MXFP8")?"MXFP8":"Q8_0");
  CohortSharedCodecFixture shared_codec(w,backend);
  check_prefill_coordinator(w,backend,test_bank,ptr,hot);
  deepseek4_release_runtime_graphs(w);w.shared_hc_mirrors.reset();shared_codec.reset();ggml_backend_buffer_free(w.buf);ggml_free(w.ctx);
  ggml_backend_cuda_trim_pool(backend);need(ggml_backend_cuda_clear_workspace_provider(0,test_provider),"cohortproviderclear");
  ggml_backend_free(backend);test_provider->context_destroyed();need(test_bank->snapshot().used==0,"cohortticketsrefunded");return;
 }
 DeepSeek4Cache a,b,c;need(create_deepseek4_cache(backend,w,128,a),"a");need(create_deepseek4_cache(backend,w,128,b),"b");need(create_deepseek4_cache(backend,w,128,c),"c");
 a.prefill_mode=b.prefill_mode=c.prefill_mode=PrefillAttentionMode::Dense;
 constexpr int N=64;std::vector<float>embed(N*5120);std::vector<int32_t>tokens(N);
 for(int t=0;t<N;++t){tokens[t]=t%64;for(int d=0;d<5120;++d)embed[t*5120+d]=ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::sin(float(t*5120+d)*.013f)*.1f));}
 auto signal=[&](const char*name,const std::vector<float>&v){double sum=0,max=0;for(float f:v){need(std::isfinite(f),"finitesignal");sum+=double(f)*f;max=std::max(max,double(std::abs(f)));}printf("SIGNAL %s size%zu l2sq%.12g max%.12g\n",name,v.size(),sum,max);};signal("input",embed);
 DeepSeek4LayerMajorTail tail;tail.rows=N;std::vector<float>baseline_logits;
 // The server's causal-tail profile deliberately omits final-layer prefix
 // residuals. This fixture requests those residuals as its reference, so first
 // verify the incompatible call is rejected, then select full canonical work.
 if(ds4_env_flag("LUCE_DS41_CAUSAL_DECODER_TAIL")){
  need(!deepseek4_prefill_layer_major(backend,0,w,a,embed.data(),tokens.data(),0,{N},nullptr,nullptr,nullptr,nullptr,0,&tail,nullptr),"causaltailrejectsfullresidualreference");
  printf("PASS causal-tail profile rejects full-HC-tail reference before allocation\n");
 }
 setenv("LUCE_DS41_CAUSAL_DECODER_TAIL","0",1);
 printf("PROFILE fullcanonicalreference causal_tail0 (complete HC residual comparison)\n");
 need(deepseek4_prefill_layer_major(backend,0,w,a,embed.data(),tokens.data(),0,{N},nullptr,nullptr,nullptr,nullptr,0,&tail,nullptr),"qualifiedwholepass");signal("baselineHCtail",tail.residual);signal("baselinePRE",tail.pre);
 std::vector<float>headinput(5120);ds4_hc_collapse(headinput.data(),tail.residual.data()+size_t(N-1)*20480,tail.pre.data()+size_t(N-1)*4,5120,4);
 DeepSeek4CachedDecodeOutputGraph head;need(build_cached_decode_output_graph(head,backend,w,1),"referencehead");ggml_backend_tensor_set(head.sg.hidden_input,headinput.data(),0,headinput.size()*4);need(ggml_backend_graph_compute(backend,head.sg.gf)==GGML_STATUS_SUCCESS,"referenceheadcompute");baseline_logits.resize(64);ggml_backend_tensor_get(head.sg.logits,baseline_logits.data(),0,64*4);head.free();signal("baselineLogits",baseline_logits);
 ggml_context*ctx=ggml_init({4*ggml_tensor_overhead(),nullptr,true});need(ctx,"resctx");
 auto*res=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,20480,N);auto*buf=ggml_backend_alloc_ctx_tensors(ctx,backend);need(buf,"resbuf");
 std::vector<float>pre(N*4,0),out,logits;for(int t=0;t<N;++t)pre[t*4]=1;
 DeepSeek4LayerMajorBand band;band.selection_columns=N;band.device_residual=res;band.staggered_pre=&pre;
 // The bank here accounts ONLY this bounded CPU payload fixture; GPU model
 // allocations are explicitly outside it. It is not production coverage proof.
 std::shared_ptr<PinnedOwnerPool>pinned_metadata;
 std::shared_ptr<MandatoryWorkspaceBank>pinned_bank;
 MandatoryWorkspaceBank::Ticket opaque,permit;
 std::shared_ptr<AdaptivePrefillPinnedStorage>pinned_hc;
 if(std::getenv("DS41_PINNED_HANDOFF")){
   pinned_metadata=PinnedOwnerPool::create(1u<<20);
   pinned_bank=MandatoryWorkspaceBank::create_pinned(pinned_metadata,1u<<20);
   pinned_bank->set_coverage(MandatoryWorkspaceBank::Required);
   opaque=pinned_bank->try_reserve_opaque(4096);permit=pinned_bank->try_begin_stager();
   pinned_hc=AdaptivePrefillPinnedStorage::create(pinned_metadata,pinned_bank,permit,size_t(N)*28*4);
   bind_adaptive_prefill_hc(band,pinned_hc,N,4,true);
 }

 // The exact same qualified inner layer primitive, but its canonical residual
 // and staggered coefficients now survive an owner yield between layers.
 for(int il=0;il<2;++il){
   band.selection_first=0;b.layer_major_band=&band;
   bool written=false;band.device_output_written=&written;
   need(deepseek4_step_layer_range(backend,0,w,b,out,il?nullptr:embed.data(),N,0,il,il+1,il==1?&logits:nullptr,tokens.data(),nullptr,true,nullptr,nullptr,nullptr,nullptr),"resumedlayer");
   b.layer_major_band=nullptr;
   if(pinned_hc)pre.assign(band.pinned_staggered_pre,band.pinned_staggered_pre+N*4);
   std::vector<float>devicehc(20480*N);ggml_backend_tensor_get(res,devicehc.data(),0,devicehc.size()*4);signal("resumedDeviceHC",devicehc);signal("resumedHostHC",out);signal("resumedPRE",pre);
   if(il==0){
      // Intervening ordinary decode uses the SAME backend/scratch allocator,
      // while the staged residual/pre coefficients remain independently owned.
      std::vector<float>hc,rowlogits;for(int pos=0;pos<3;++pos)need(deepseek4_step_layer_range(backend,0,w,c,hc,embed.data()+pos*5120,1,pos,0,2,&rowlogits,tokens.data()+pos),"interleaveddecode");
   }
 }
 need(out==tail.residual,"allHCresidualexact");need(pre==tail.pre,"carriedpreexact");need(logits==baseline_logits&&!logits.empty(),"logitsexact");
 double output_signal=0;for(float value:logits){need(std::isfinite(value),"finitelogits");output_signal+=double(value)*value;}need(output_signal>1e-20,"nonzerologits");
 std::vector<float>perturbed_head(5120);std::vector<float>wrong_pre(tail.pre.end()-4,tail.pre.end());wrong_pre[0]+=0.25f;
 ds4_hc_collapse(perturbed_head.data(),tail.residual.data()+size_t(N-1)*20480,wrong_pre.data(),5120,4);
 double perturbation=0;for(int d=0;d<5120;++d){double delta=perturbed_head[d]-headinput[d];perturbation+=delta*delta;}need(perturbation>1e-12,"wrongcarrymustchangeheadinput");
 printf("PASS resumedqualifiedprefill ratio%d hot%d two_layers rows64: allHC/carriedpre/logits exact after3 interleaved q1 forwards\n",ratio,hot);
 for(int il=0;il<2;++il){auto&A=a.layers[il];auto&B=b.layers[il];for(auto pair:{std::pair<ggml_tensor*,ggml_tensor*>{A.raw_kv,B.raw_kv},{A.comp_kv,B.comp_kv},{A.index_comp_kv,B.index_comp_kv},{A.attn_compressor.state_kv,B.attn_compressor.state_kv},{A.attn_compressor.state_score,B.attn_compressor.state_score}}){if(!pair.first)continue;std::vector<uint8_t>u(ggml_nbytes(pair.first)),v(u.size());ggml_backend_tensor_get(pair.first,u.data(),0,u.size());ggml_backend_tensor_get(pair.second,v.data(),0,v.size());need(u==v,"stateexact");}need(A.n_comp==B.n_comp&&A.n_index_comp==B.n_index_comp,"countersexact");}
 printf("PASS raw/comp/index/compressor bytes andcounts ratio%d; no historical tokens/NVMe\n",ratio);

 // Actual production executor, isolated synthetic-bank coverage ONLY. Model
 // weights/backend caches are deliberately outside this component-domain bank.
 need(hot==0,"executor fixture uses compact preferred reference");
 // The executor uses the qualified device-only boundary. Build its reference
 // with that SAME profile rather than comparing a CPU-tail reporting variant.
 reset_deepseek4_cache(a);std::vector<float>production_prefix_logits;
 need(deepseek4_prefill_layer_major(backend,0,w,a,embed.data(),tokens.data(),0,{N},nullptr,nullptr,nullptr,nullptr,0,nullptr,&production_prefix_logits),"productionprofileprefixreference");
 auto registry=luce::deepseek4::AdaptiveMixedRegistry::create_pinned(5120,2304,6,1u<<20,
   [](int,int,auto&)->std::shared_ptr<PinnedExpertStorage>{return {};},0,false,false);
 auto*jctx=ggml_init({5*ggml_tensor_overhead()+4096,nullptr,true});
 auto*global=ggml_new_tensor_1d(jctx,GGML_TYPE_I64,2*(12+sizeof(ds41_sample_tail)/8));
 for(auto &layer:w.layers) {
  layer.adaptive_profile_pointers=ggml_new_tensor_2d(jctx,GGML_TYPE_I64,18,6);
  layer.adaptive_profile_formats=ggml_new_tensor_1d(jctx,GGML_TYPE_I8,18);
 }
 auto*jbuf=ggml_backend_alloc_ctx_tensors(jctx,backend);need(jbuf,"globaljournal");ggml_backend_buffer_clear(jbuf,0);
 for(int il=0;il<2;il++){
  registry->bind_layer(il,L.adaptive_expert_pointers->data,L.adaptive_expert_formats->data,ptr,
    w.layers[il].adaptive_profile_pointers->data,w.layers[il].adaptive_profile_formats->data);

 }
 registry->bind_journal(global->data,2,true);registry->initialize_paged_journal();
 registry->maintenance_state()->foreground=1;w.adaptive_runtime=registry;
 w.embedder.n_embd=5120;w.embedder.n_vocab=64;w.embedder.tok_embd_type=GGML_TYPE_F16;w.embedder.row_bytes=5120*2;
 w.embedder.tok_embd_owned.resize(embed.size()*2);for(size_t i=0;i<embed.size();i++){const auto v=ggml_fp32_to_fp16(embed[i]);memcpy(w.embedder.tok_embd_owned.data()+i*2,&v,2);}w.embedder.tok_embd_bytes=w.embedder.tok_embd_owned.data();
 std::vector<float>embedded_check(embed.size());need(w.embedder.embed(tokens.data(),N,embedded_check.data())&&embedded_check==embed,"fixtureembeddinglookupmatchesreference");
 if(std::getenv("DS41_MTP_HANDOFF_FIXTURE")) {
  check_mtp_handoff(w,backend,a,global);
  ggml_backend_buffer_clear(jbuf,0); // Numerical subcase must not seed later executor assertions.
 }
 auto meta=registry->owner_metadata_pool();auto bank=test_bank;
 auto executor=AdaptivePrefillStager::create(meta,bank,backend,0,w,128);std::string error;
 std::vector<uint8_t>journal_before(ggml_nbytes(global)),journal_after(journal_before.size());
 ggml_backend_tensor_get(global,journal_before.data(),0,journal_before.size());
 if(!(executor->begin(771,tokens.data(),N,true,error)))throw std::runtime_error(error);
 need(executor->step(true,error)==AdaptivePrefillStager::Progress::Yielded,"actualfirstlayeryield");
 executor->reset();need(bank->snapshot().stager_generation==0,"cancelretiresprivategeneration");
 ggml_backend_tensor_get(global,journal_after.data(),0,journal_after.size());need(journal_before==journal_after,"cancelledtentativejournalnotcommitted");
 const bool exact_fixture = std::getenv("DS41_INTERVAL_RECEIPT_FIXTURE") != nullptr;
 std::shared_ptr<const DeepSeek4PrefillOwnerPlan> exact_receipt;
 const int broad_rows_before = w.admitted_prefill_max_rows;
 if(exact_fixture) {
  DeepSeek4PrefillOwnerRequest request;
  request.max_context=128;request.prefix_tokens=N;request.first_token=0;request.end_token=N;
  request.true_prompt_tokens=128;request.maximum_chunk_rows=N;
  request.history_ceiling=128;request.bounded_cache=true;request.decoders_present=true;
  request.images=false;request.include_image_topologies=false;
  request.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
  request.allocator_max_chunk_bytes=deepseek4_serial_prefill_arena_chunk_bytes();
  exact_receipt=std::make_shared<const DeepSeek4PrefillOwnerPlan>(
      deepseek4_size_prefill_interval(w,ggml_backend_get_default_buffer_type(backend),request));
  need(exact_receipt->concrete_interval,"exactfixturequalifiedinterval");
  if(!exact_receipt->kernel_scratch.complete)
      throw std::runtime_error("exactfixture incomplete kernel proof: "+exact_receipt->kernel_scratch.reason);
  // A malformed receipt must fail before acquiring the stager generation.
  auto wrong=std::make_shared<DeepSeek4PrefillOwnerPlan>(*exact_receipt);
  --wrong->interval_identity.end_token;
  need(!executor->begin(772,tokens.data(),N,true,error,0,nullptr,{}, {},ServingProfile::full,wrong),
      "exactfixturewrongendpointrejected");
  need(bank->snapshot().stager_generation==0,"exactfixturerejecthasnogeneration");
  error.clear();
  auto wrong_topology=std::make_shared<DeepSeek4PrefillOwnerPlan>(*exact_receipt);
  need(!wrong_topology->intervals.empty(),"exactfixturehasphaseidentities");
  wrong_topology->intervals.front().phases.hc_pre.topology_identity[0]^=1;
  if(!executor->begin(773,tokens.data(),N,true,error,0,nullptr,{}, {},ServingProfile::full,wrong_topology))
      throw std::runtime_error("exactfixture geometry-valid begin: "+error+"; kernel: "+exact_receipt->kernel_scratch.reason);
  need(executor->step(true,error)==AdaptivePrefillStager::Progress::Failed,
      "exactfixtureactualruntimechecksphaseidentity");
  executor->reset();
  need(bank->snapshot().stager_generation==0,"exactfixturefailedphaseretiresgeneration");
  ggml_backend_tensor_get(global,journal_after.data(),0,journal_after.size());
  need(journal_before==journal_after,"exactfixtureinvalidphasecannotcommitjournal");
  error.clear();
  w.admitted_prefill_max_rows=N/2; // Only this scoped receipt may exceed it.
 }
 if(!(executor->begin(772,tokens.data(),N,true,error,0,nullptr,{}, {},ServingProfile::full,exact_receipt)))
     throw std::runtime_error(error);
 int yields=0;for(;;){auto result=executor->step(true,error);if(result==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);if(result==AdaptivePrefillStager::Progress::Complete)break;++yields;need(yields<8,"boundedsteps");}
 ggml_backend_tensor_get(global,journal_after.data(),0,journal_after.size());
 for(int il=0;il<2;il++){
  const auto*layer=reinterpret_cast<const uint64_t*>(journal_after.data())+il*(12+sizeof(ds41_sample_tail)/8);
  uint64_t routes=0;for(int e=0;e<6;e++)routes+=layer[e];need(routes==N*6,"committedroutecountsexact");
  const auto*tail=reinterpret_cast<const ds41_sample_tail*>(layer+12);need(tail->counter==N,"committedrowcountsexact");
  for(const auto&record:tail->records)need(record.request_hash==772&&record.position<N&&record.precision_epoch==0,"sampleactualrequestpositionepoch");
 }
 if(exact_fixture) {
  need(w.admitted_prefill_max_rows==N/2,"exactfixtureglobalrowauthorityunchanged");
  w.admitted_prefill_max_rows=broad_rows_before;
  printf("PASS exact interval: malformed endpoint rejected before generation; scoped64-row execution over32-row global ceiling\n");
 }
 need(yields==1,"exactone-layer-yield");auto*completed=executor->completed_cache();need(completed,"completedcache");
 for(int il=0;il<2;il++)for(auto pair:{std::pair<ggml_tensor*,ggml_tensor*>{a.layers[il].raw_kv,completed->layers[il].raw_kv},{a.layers[il].comp_kv,completed->layers[il].comp_kv},{a.layers[il].attn_compressor.state_kv,completed->layers[il].attn_compressor.state_kv},{a.layers[il].attn_compressor.state_score,completed->layers[il].attn_compressor.state_score},{a.layers[il].index_comp_kv,completed->layers[il].index_comp_kv},{a.layers[il].indexer_compressor.state_kv,completed->layers[il].indexer_compressor.state_kv},{a.layers[il].indexer_compressor.state_score,completed->layers[il].indexer_compressor.state_score}}){if(!pair.first)continue;std::vector<uint8_t>x(ggml_nbytes(pair.first)),y(x.size());ggml_backend_tensor_get(pair.first,x.data(),0,x.size());ggml_backend_tensor_get(pair.second,y.data(),0,y.size());need(x==y,"actualexecutorstateexact");}
 for(int il=0;il<2;il++)need(a.layers[il].n_comp==completed->layers[il].n_comp&&a.layers[il].n_index_comp==completed->layers[il].n_index_comp,"executorcompressioncountersexact");
 DeepSeek4PagedCache paged;need(create_deepseek4_paged_cache(backend,w,2,128,2,paged),"pagedimporttarget");int32_t table=0;
 if(!import_deepseek4_paged_slot(*completed,N,paged,0,&table,1,error,true))throw std::runtime_error(error);
 executor->reset();need(bank->snapshot().stager_generation==0,"completeprivategenerationretired");
 int32_t reference_table=1;if(!import_deepseek4_paged_slot(a,N,paged,1,&reference_table,1,error,true))throw std::runtime_error(error);
 std::vector<float>last_inputs(embed.begin(),embed.begin()+5120);last_inputs.insert(last_inputs.end(),embed.begin(),embed.begin()+5120);
 int32_t last_ids[2]={0,0},last_slots[2]={0,1},last_tables[2]={0,1};int64_t last_positions[2]={N,N};uint8_t want_logits[2]={1,1};
 ds41_sample_row rows_control[2]={{772,N,1,1},{773,N,1,1}};std::vector<float>last_logits;std::vector<int32_t>last_argmax;
 auto output_ticket=ggml_backend_cuda_reserve_workspace(backend,4096,ggml_cuda_workspace_kind::HostGraphBuffer);
 auto pinned_output=PinnedGraphMetadata::create(meta,4096,std::move(output_ticket));
 auto*output_base=static_cast<float*>(pinned_output->data());std::fill_n(output_base,136,-12345.f);float*output=output_base+4;
 need(!deepseek4_paged_gathered_step(backend,0,w,paged,last_inputs.data(),last_ids,last_positions,last_slots,2,last_tables,1,false,want_logits,last_logits,last_argmax,nullptr,nullptr,nullptr,reinterpret_cast<const uint64_t*>(rows_control),output,127),"undersizedpinnedoutputrejected");
 for(int i=0;i<136;i++)need(output_base[i]==-12345.f,"undersizedoutputuntouched");
 need(deepseek4_paged_gathered_step(backend,0,w,paged,last_inputs.data(),last_ids,last_positions,last_slots,2,last_tables,1,false,want_logits,last_logits,last_argmax,nullptr,nullptr,nullptr,reinterpret_cast<const uint64_t*>(rows_control),output,128),"postimportfinalgatheredtoken");
 need(last_logits.empty()&&std::equal(output,output+64,output+64),"pinnedpostimportreferencecontinuationlogitsexact");
 double final_signal=0;for(int i=0;i<128;i++){float v=output[i];need(std::isfinite(v),"finalfinitelogits");final_signal+=v*v;}need(final_signal>1e-20,"finalnonzerologits");
 for(int i=0;i<4;i++)need(output_base[i]==-12345.f&&output_base[132+i]==-12345.f,"pinnedoutputcanaries");
 last_positions[0]++;last_slots[1]=-1;rows_control[0].position++;rows_control[1]={};
 need(deepseek4_paged_gathered_step(backend,0,w,paged,last_inputs.data(),last_ids,last_positions,last_slots,2,last_tables,1,false,want_logits,last_logits,last_argmax,nullptr,nullptr,nullptr,reinterpret_cast<const uint64_t*>(rows_control),output,128),"pinnedpaddedoutput");
 for(int i=64;i<128;i++)need(output[i]==0.f,"paddedoutputzero");
 for(int i=0;i<4;i++)need(output_base[i]==-12345.f&&output_base[132+i]==-12345.f,"paddedoutputcanaries");
 pinned_output.reset();printf("PASS pinned gathered output capacity/canaries/nolegacyvector/equalcontinuation/paddedzero\n");
 // An exact checkpoint yields with the SAME staging cache alive. Resume
 // bulk work rather than replaying the prefix or token-stepping a long tail.
 DeepSeek4PagedTargetCapturePlan capture{{0,1},64};
 std::vector<unsigned char> checkpoint_state(deepseek4_paged_prefix_state_bytes(paged));
 DeepSeek4PagedTargetFeatures checkpoint_features;
 need(executor->begin(774,tokens.data(),N,true,error,32,&capture),"checkpointbegin");
 DeepSeek4Cache*checkpoint_cache=nullptr;int checkpoint_count=0,imported=0;
 std::vector<uint8_t>retained_prefix;
 for(int steps=0;;++steps){
  need(steps<10,"checkpointboundedsteps");
  const auto progress=executor->step(true,error);
  if(progress==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);
  if(progress==AdaptivePrefillStager::Progress::Yielded)continue;
  auto*source=progress==AdaptivePrefillStager::Progress::Checkpoint?executor->checkpoint_cache():executor->completed_cache();
  need(source,"checkpointcompletedcache");
  const int completed_tokens=executor->completed_tokens();
  need(import_deepseek4_paged_slot_range(*source,imported,completed_tokens,paged,0,&table,1,error,true),"checkpointrangeimport");
  imported=completed_tokens;
  if(progress==AdaptivePrefillStager::Progress::Checkpoint){
   need(++checkpoint_count==1&&completed_tokens==32,"exactcheckpointreceipt");checkpoint_cache=source;
   deepseek4_paged_prefix_save(paged,0,checkpoint_state.data(),checkpoint_state.size());
   checkpoint_features=executor->target_features();need(bool(checkpoint_features.owner),"checkpointfeaturesready");
   const auto*compressed=paged.layers[0].comp_kv;
   retained_prefix.resize(size_t(32/ratio)*compressed->nb[1]);
   ggml_backend_tensor_get(compressed,retained_prefix.data(),0,retained_prefix.size());
  }else{
   need(checkpoint_count==1&&completed_tokens==N&&source==checkpoint_cache,"resumessamecachethroughsuffix");
   std::vector<uint8_t>after(retained_prefix.size());
   ggml_backend_tensor_get(paged.layers[0].comp_kv,after.data(),0,after.size());
   need(after==retained_prefix,"completedcompressedprefiximmutableacrossresume");break;
  }
 }

 // A NEW request must resume through bulk execution from a paged checkpoint.
 // Compare against the preceding uninterrupted 32+32 prefill, including MTP
 // overlap: cached prefix features supply half of the final 64-row window.
 auto *oracle_cache=executor->completed_cache();need(oracle_cache,"resumereferencecache");
 std::vector<std::vector<unsigned char>> oracle;
 auto capture_planes=[&](DeepSeek4Cache &state) {
   std::vector<ggml_tensor*> planes;
   for(auto &layer:state.layers)for(auto *t:{layer.raw_kv,layer.comp_kv,layer.index_comp_kv,
       layer.attn_compressor.state_kv,layer.attn_compressor.state_score,
       layer.indexer_compressor.state_kv,layer.indexer_compressor.state_score})if(t)planes.push_back(t);
   return planes;
 };
 for(auto *t:capture_planes(*oracle_cache)) {
   oracle.emplace_back(ggml_nbytes(t));ggml_backend_tensor_get(t,oracle.back().data(),0,oracle.back().size());
 }
 auto feature_ref=executor->target_features();need(bool(feature_ref.owner),"referencefeaturesready");
 std::vector<float> feature_expected(feature_ref.data,feature_ref.data+feature_ref.rows*feature_ref.columns);
 feature_ref={};
 executor->reset();need(bank->snapshot().stager_generation==0,"checkpointgenerationretired");
 deepseek4_paged_prefix_restore(paged,0,checkpoint_state.data(),checkpoint_state.size());
 need(executor->begin(775,tokens.data(),N,true,error,0,&capture,{},
     {&paged,0,&table,1,32,checkpoint_features}),error.c_str());
 need(executor->completed_tokens()==32,"resumedbulkstartsaftercachedprefix");
 int resume_steps=0;
 for(;;){auto progress=executor->step(true,error);
   if(progress==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);
   ++resume_steps;if(progress==AdaptivePrefillStager::Progress::Complete)break;
   need(resume_steps<4,"resumedbulkdoesnotreplayprefix");
 }
 need(resume_steps==2 && executor->completed_tokens()==N,"onlyonesuffixchunktwolayers");
 auto resumed_planes=capture_planes(*executor->completed_cache());need(resumed_planes.size()==oracle.size(),"resumelayout");
 for(size_t i=0;i<oracle.size();++i){std::vector<unsigned char> actual(oracle[i].size());
   ggml_backend_tensor_get(resumed_planes[i],actual.data(),0,actual.size());need(actual==oracle[i],"resumedstateequalsuninterruptedprefill");}
 auto feature_actual=executor->target_features();need(bool(feature_actual.owner),"resumedfeaturescomplete");
 need(std::equal(feature_expected.begin(),feature_expected.end(),feature_actual.data),"resumedMTPfeaturesincludingcachedoverlapexact");
 feature_actual={};checkpoint_features={};executor->reset();
 printf("PASS cachedpagedprefix/newbulkrequest: suffix-only execution, all KV/compressor states and MTP overlap exact ratio%d\n",ratio);

 printf("PASS exactcheckpoint/rangedimport/samecachebulkresume/immutableprefix ratio%d\n",ratio);
 // Real single-request fast prefill uses the same resident compact payloads
 // here. Its KV/compressor state must match full-policy compact execution,
 // while its journal and full-model sampling counter remain unchanged.
 uint64_t before_fast_steps=0;
 std::vector<std::vector<unsigned char>> fast_oracle;
 for(auto profile:{ServingProfile::full,ServingProfile::fast_1bit,ServingProfile::fast_2bit}) {
  need(executor->begin(880+int(profile),tokens.data(),N,false,error,0,nullptr,{}, {},profile),"fastsinglebegin");
  int rounds=0;
  for(;;) {
   const auto progress=executor->step(false,error);
   if(progress==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);
   need(++rounds<8,"fastsingleboundedsteps");
   if(progress==AdaptivePrefillStager::Progress::Complete)break;
  }
  auto planes=capture_planes(*executor->completed_cache());
  if(profile==ServingProfile::full) {
   for(auto *plane:planes) {
    fast_oracle.emplace_back(ggml_nbytes(plane));
    ggml_backend_tensor_get(plane,fast_oracle.back().data(),0,fast_oracle.back().size());
   }
   ggml_backend_tensor_get(global,journal_before.data(),0,journal_before.size());
   before_fast_steps=registry->stats().steps;executor->reset();continue;
  }
  need(planes.size()==fast_oracle.size(),"fastsinglelayout");
  for(size_t i=0;i<fast_oracle.size();++i) {
   std::vector<unsigned char>actual(fast_oracle[i].size());ggml_backend_tensor_get(planes[i],actual.data(),0,actual.size());
   need(actual==fast_oracle[i],"fastsinglecompactKVexact");
  }
  ggml_backend_tensor_get(global,journal_after.data(),0,journal_after.size());
  need(journal_before==journal_after,"fastsinglefulljournalunchanged");
  need(registry->stats().steps==before_fast_steps,"fastsinglefullcadenceunchanged");executor->reset();
 }
 printf("PASS actual Fast1/Fast2 single-request bulk prefill: compact fallback KV exact; full journal/cadence unchanged\n");
 free_deepseek4_paged_cache(paged);executor.reset();
 registry->shutdown_maintenance();w.adaptive_runtime.reset();registry.reset();ggml_backend_buffer_free(jbuf);ggml_free(jctx);
 printf("PASS actual executor ratio%d cancel/rebegin/layer-yield/state/import/retire; synthetic-domain coverage only\n",ratio);
 band.pinned_hc_owner.reset();pinned_hc.reset();permit.reset();
 if(pinned_bank){pinned_bank->retire_opaque_after_context_destroy(std::move(opaque));need(pinned_bank->snapshot().used==0,"pinnedCPUledgerrefund");}
 ds4_retire_borrowed_hc_graphs(b.layer_range_cache,buf);ggml_backend_buffer_free(buf);ggml_free(ctx);
 deepseek4_release_runtime_graphs(w);free_deepseek4_cache(a);free_deepseek4_cache(b);free_deepseek4_cache(c);w.shared_hc_mirrors.reset();ggml_backend_buffer_free(w.buf);ggml_free(w.ctx);
 ggml_backend_cuda_trim_pool(backend);need(ggml_backend_cuda_clear_workspace_provider(0,test_provider),"componentphysicalproviderclear");
 ggml_backend_free(backend);test_provider->context_destroyed();need(test_bank->snapshot().used==0,"allcomponentphysicalticketsrefunded");
}
int main(int argc,char**argv){setvbuf(stdout,nullptr,_IOLBF,0);setenv("LUCE_HIP_NO_AUTO_UMA","1",1);setenv("LUCE_DS41_DEVICE_ONLY_PREFILL","1",1);setenv("LUCE_DS41_DEVICE_ONLY_BOUNDARY","1",1);setenv("LUCE_DS41_MONOLITHIC_LAYER_MAJOR","1",1);setenv("LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL","1",1);setenv("LUCE_DS4_HYBRID_PREFILL_GPU_HC","1",1);setenv("LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC","1",1);try{check(argc>1?atoi(argv[1]):2,argc>2?atoi(argv[2]):0);}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}}
