#include "cone_error_budget.h"
// Component fixture: shared immutable random weights, real production stager,
// multiple chunks, skipped/cropped layers, real tentative journal publication.
static void check_stager_cone(DeepSeek4Weights &w, ggml_backend_t backend,
        const std::shared_ptr<MandatoryWorkspaceBank> &bank, const std::vector<uint64_t> &ptr) {
 const bool large = std::getenv("DS41_CONE_LARGE") != nullptr;
 if(large)setenv("LUCE_DS4_PREFILL_ARENA_CHUNK_MB","0",1);
 const bool thin = std::getenv("DS41_CONE_THIN") != nullptr;
 const int N = thin ? 640 : large ? 2048 : 1024;
 if (thin) w.admitted_prefill_max_rows=129;
 const int swa = large ? 256 : 128;
 constexpr int layers=4;
 const bool decoders = !large;
 w.n_swa=swa;
 auto dump=[&](const char*label,const std::vector<float>&values){
  const char*prefix=std::getenv("DS41_CONE_DUMP");if(!prefix)return;
  const std::string path=std::string(prefix)+"-"+label+".f32";
  auto*file=std::fopen(path.c_str(),"wb");need(file,"conediagnosticdumpopen");
  need(std::fwrite(values.data(),sizeof(float),values.size(),file)==values.size(),"conediagnosticdumpwrite");std::fclose(file);
 };
 auto error_stats=[&](const char*label,const std::vector<float>&gold,const std::vector<float>&actual){
  need(gold.size()==actual.size()&&!gold.empty(),"conediagnosticshape");
  const auto metric=cone_error_metrics(gold,actual);need(metric.valid,"conediagnosticfinite");
  printf("CONE error %s values%zu NMSE%.12g maxabs%.12g refmax%.12g exact%d\n",label,gold.size(),metric.nmse,metric.maxabs,metric.refmax,int(metric.exact));
  dump((std::string(label)+"-gold").c_str(),gold);dump((std::string(label)+"-actual").c_str(),actual);
  return metric;
 };
 setenv("LUCE_DS41_MONOLITHIC_PREFILL_FLASH","1",1);
 const auto shared_layer=w.layers[0];w.layers.assign(layers,shared_layer);w.n_layer=layers;
 w.compress_ratios={2,2,2,2};w.kv_src={0,1,1,1};w.idx_src={0,1,1,1};
 w.kv_source_flags={1,1,0,0};w.index_source_flags={1,1,0,0};
 w.kv_source_layer_ids={0,1};w.index_source_layer_ids={0,1};
 auto &L=w.layers[0];
 std::vector<int32_t>tokens(N);std::vector<float>embed(size_t(N)*5120);
 for(int t=0;t<N;t++){tokens[t]=t%64;for(int d=0;d<5120;d++)
   embed[size_t(t)*5120+d]=ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::sin(float((t%64)*5120+d)*.013f)*.1f));}
 w.embedder.n_embd=5120;w.embedder.n_vocab=64;w.embedder.tok_embd_type=GGML_TYPE_F16;w.embedder.row_bytes=5120*2;
 w.embedder.tok_embd_owned.resize(size_t(64)*5120*2);
 for(size_t i=0;i<size_t(64)*5120;i++){auto v=ggml_fp32_to_fp16(embed[i]);memcpy(w.embedder.tok_embd_owned.data()+i*2,&v,2);}
 w.embedder.tok_embd_bytes=w.embedder.tok_embd_owned.data();
 DeepSeek4Cache canonical;need(create_deepseek4_cache(backend,w,N+128,canonical),"conecanonicalcache");canonical.prefill_mode=PrefillAttentionMode::Dense;
 setenv("LUCE_DS41_CAUSAL_DECODER_TAIL","0",1);
 DeepSeek4LayerMajorTail feature_gold;feature_gold.rows=large?128:0;
 // A logits-only final band returns final HC in band_out; the diagnostic
 // tail would otherwise read the pre-final-layer device residual. Request
 // the HC boundary itself for this independent feature oracle.
 need(deepseek4_prefill_layer_major(backend,0,w,canonical,embed.data(),tokens.data(),0,thin?ds4_plan_prompt_bands(N,129,6,8192):std::vector<int>{N/2,N/2},nullptr,nullptr,nullptr,nullptr,0,large?&feature_gold:nullptr,nullptr),"conedensereference");
 if(large){
  // Both advertised outputs must describe the same final layer boundary.
  DeepSeek4Cache combined;need(create_deepseek4_cache(backend,w,N+128,combined),"conecombinedcache");combined.prefill_mode=PrefillAttentionMode::Dense;
  DeepSeek4LayerMajorTail combined_tail;combined_tail.rows=128;
  std::vector<float>combined_logits;
  need(deepseek4_prefill_layer_major(backend,0,w,combined,embed.data(),tokens.data(),0,{N/2,N/2},nullptr,nullptr,nullptr,nullptr,0,&combined_tail,&combined_logits),"conecombinedoutputs");
  need(!combined_logits.empty()&&combined_tail.residual==feature_gold.residual,"conecombinedHCmatchesHConlyexact");
  printf("PASS combinedoutputs: last_logits plus HCtail matches independent HConly boundary exact\n");
  free_deepseek4_cache(combined);
 }
 auto registry=luce::deepseek4::AdaptiveMixedRegistry::create_pinned(5120,2304,6,1u<<20,
   [](int,int,auto&)->std::shared_ptr<PinnedExpertStorage>{return {};},0,false,false);
 auto*jctx=ggml_init({ggml_tensor_overhead()+4096,nullptr,true});
 const size_t stride=12+sizeof(ds41_sample_tail)/8;
 auto*global=ggml_new_tensor_1d(jctx,GGML_TYPE_I64,layers*stride);
 auto*jbuf=ggml_backend_alloc_ctx_tensors(jctx,backend);need(jbuf,"coneglobaljournal");ggml_backend_buffer_clear(jbuf,0);
 std::array<const void*,3>bases={L.ffn_gate_exps->data,L.ffn_up_exps->data,L.ffn_down_exps->data};
 for(auto*t:{L.ffn_gate_exps,L.ffn_up_exps,L.ffn_down_exps})need(ggml_cuda_ds41_register_expert_pointers(t->data,t->nb[2],6),"coneregisterpreferred");
 for(int il=0;il<layers;il++){
  registry->bind_layer(il,L.adaptive_expert_pointers->data,L.adaptive_expert_formats->data,ptr);
  registry->bind_prefill_publication(il,[bases](void*device,uint64_t epoch,hipStream_t stream){const void*tables[3]={device,static_cast<uintptr_t*>(device)+6,static_cast<uintptr_t*>(device)+12};return ggml_cuda_ds41_publish_expert_triple(bases.data(),tables,6,epoch,stream);});
 }
 registry->bind_journal(global->data,layers,true);registry->initialize_paged_journal();registry->maintenance_state()->foreground=1;w.adaptive_runtime=registry;
 setenv("LUCE_DS41_CAUSAL_DECODER_TAIL","1",1);
 MandatoryWorkspaceBank::Ticket peer_admission;
 int peer_retirements=0;
 auto executor=AdaptivePrefillStager::create(registry->owner_metadata_pool(),bank,backend,0,w,N+128,[&]{
  ++peer_retirements;
  peer_admission={};
 });
 DeepSeek4PagedTargetCapturePlan feature_plan{{layers-1},128};
 std::string error;need(executor->begin(782,tokens.data(),N,decoders,error,0,large?&feature_plan:nullptr),error.c_str());
 need(peer_retirements==1,"conebeginpeerhandoffonce");
 if(large){
  // Admit the HC-pre phase before forcing the larger combined attention
  // working set: three HC row slabs leave480MiB for this2048x5120x4 fixture.
  // The previous256MiB bound failed before entering the attention retry.
  const auto state=bank->snapshot();
  const size_t runway=size_t(N)*size_t(w.n_embd)*size_t(w.n_hc)*sizeof(float)*3;
  need(state.capacity>state.used+runway,"conepeerreservationheadroom");
  peer_admission=bank->try_acquire(state.capacity-state.used-runway,MandatoryWorkspaceBank::Domain::Foreground);
  need(bool(peer_admission),"conepeerreservation");
 }

 const bool suspend = std::getenv("DS41_CONE_SUSPEND") != nullptr;
 int suspensions=0;
 int steps=0;for(;;){auto p=executor->step(decoders,error);if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);if(p==AdaptivePrefillStager::Progress::Complete)break;
  if(suspend){executor->suspend_graphs_for_decode();++suspensions;}
  need(++steps<32,"coneboundedsteps");}
 if(suspend){need(suspensions>layers,"conesuspendcrosseschunkboundary");printf("PASS suspended prefill graphs at %d layer boundaries; KV/selection/journals retained\n",suspensions);}
 auto*actual=executor->completed_cache();need(actual,"conecompletedcache");
  if(large)need(peer_retirements==2&&!peer_admission,"conebeginplusforcedretrypeerretirement");
 if(large){
  const auto features=executor->target_features();
  need(features.owner&&features.first_position==N-128&&features.rows==128&&features.columns==5120,"conefeaturetailshape");
  std::vector<float>gold_features(128*5120);
  write_paged_hc_features(gold_features.data(),5120,0,feature_gold.residual.data(),128,5120,4);
  need(std::equal(gold_features.begin(),gold_features.end(),features.data),"conefeaturetailmatchesdenseexact");
  const auto frozen=clone_paged_target_features(backend,registry->owner_metadata_pool(),features);
  need(frozen.owner&&frozen.data!=features.data&&std::equal(gold_features.begin(),gold_features.end(),frozen.data),"conefeatureimmutableclone");
  printf("PASS coldfeaturetail: pruned4-layerstager last128 x5120 matchesdenseexact; independentpinnedclone\n");
 }

 uint64_t expected_total=0;std::vector<uint64_t>journal(layers*stride);ggml_backend_tensor_get(global,journal.data(),0,journal.size()*8);
 for(int il=0;il<layers;il++){
  const auto cone=ds4_prefill_layer_rows(N,layers,il,1,swa,true);
  if(large)need(cone.count>=512,"conelargecroppedtasksstayF16dispatch");
  const auto *tail=reinterpret_cast<const ds41_sample_tail*>(journal.data()+il*stride+12);
  uint64_t executed=0;
  for(int pos=0;pos<N;){int rows=ds41_stager_chunk_rows(pos,N,0,decoders,w.admitted_prefill_max_rows);
    executed+=ds4_prefill_bulk_suffix_slice(pos,rows,cone.first).count;pos+=rows;}
  need(tail->counter==executed,"conehonestexecutedrows");expected_total+=executed;
 }
 need(expected_total < uint64_t(N*layers),"coneactuallyprunedwork");
 for(int il=0;il<2;il++)for(auto pair:{std::pair<ggml_tensor*,ggml_tensor*>{canonical.layers[il].raw_kv,actual->layers[il].raw_kv},{canonical.layers[il].comp_kv,actual->layers[il].comp_kv},{canonical.layers[il].index_comp_kv,actual->layers[il].index_comp_kv},{canonical.layers[il].attn_compressor.state_kv,actual->layers[il].attn_compressor.state_kv},{canonical.layers[il].attn_compressor.state_score,actual->layers[il].attn_compressor.state_score},{canonical.layers[il].indexer_compressor.state_kv,actual->layers[il].indexer_compressor.state_kv},{canonical.layers[il].indexer_compressor.state_score,actual->layers[il].indexer_compressor.state_score}}){
  if(!pair.first)continue;std::vector<uint8_t>a(ggml_nbytes(pair.first)),b(a.size());ggml_backend_tensor_get(pair.first,a.data(),0,a.size());ggml_backend_tensor_get(pair.second,b.data(),0,b.size());need(a==b,"coneretainedstateexact");
 }
 auto bounded_state=[&](DeepSeek4Cache &cache){
  std::vector<std::vector<uint8_t>> state;
  for(int il=0;il<layers;il++){
   auto &c=cache.layers[il];
   for(auto*t:{c.raw_kv,c.comp_kv,c.index_comp_kv,c.attn_compressor.state_kv,c.attn_compressor.state_score,c.indexer_compressor.state_kv,c.indexer_compressor.state_score}){
    state.emplace_back(t?ggml_nbytes(t):0);if(t)ggml_backend_tensor_get(t,state.back().data(),0,state.back().size());
   }
   std::vector<uint8_t> counters(sizeof(c.n_comp)+sizeof(c.n_index_comp));
   memcpy(counters.data(),&c.n_comp,sizeof(c.n_comp));memcpy(counters.data()+sizeof(c.n_comp),&c.n_index_comp,sizeof(c.n_index_comp));state.push_back(std::move(counters));
  }
  state.emplace_back(sizeof(cache.engram_tokens.token)+sizeof(cache.engram_tokens.pos));
  memcpy(state.back().data(),cache.engram_tokens.token,sizeof(cache.engram_tokens.token));
  memcpy(state.back().data()+sizeof(cache.engram_tokens.token),cache.engram_tokens.pos,sizeof(cache.engram_tokens.pos));
  return state;
 };
 const auto final_state=bounded_state(canonical);
 auto compare_bounded=[&](const auto&gold_state,const auto&actual_state,const char*phase){
  need(gold_state.size()==actual_state.size(),"coneboundedshapematch");
  for(size_t section=0;section<gold_state.size();section++){
   // ONLY the late raw rings cross the known activation-codec boundary.
   // Source rings, all compressed/indexer/compressor payloads, counters and
   // Engram history remain byte-exact, including every large-geometry field.
   const bool mixed_raw=!large && section/8>=2 && section/8<layers && section%8==0;
   if(!mixed_raw){need(gold_state[section]==actual_state[section],"coneexactboundedstate");continue;}
   const auto&a=gold_state[section],&b=actual_state[section];
   need(a.size()==b.size()&&a.size()%2==0,"conerawdiagnosticshape");
   std::vector<float>x(a.size()/2),y(x.size());
   for(size_t i=0;i<x.size();i++){ggml_fp16_t u,v;memcpy(&u,a.data()+2*i,2);memcpy(&v,b.data()+2*i,2);x[i]=ggml_fp16_to_fp32(u);y[i]=ggml_fp16_to_fp32(v);}
   const auto metric=error_stats((std::string(phase)+"-raw-layer"+std::to_string(section/8)).c_str(),x,y);
   need(metric.within_q8_budget(),"conemixedactivationrawerrorbudget");
  }
 };
 compare_bounded(final_state,bounded_state(*actual),"final");
 // Continued q1 reads the retained KV/compressor state after the cold prefix.
 std::vector<float>hc,gold_next,actual_next;
 need(deepseek4_step_layer_range(backend,0,w,canonical,hc,embed.data(),1,N,0,layers,&gold_next,tokens.data()),"conegoldcontinuedq1");
 need(deepseek4_step_layer_range(backend,0,w,*actual,hc,embed.data(),1,N,0,layers,&actual_next,tokens.data()),"coneactualcontinuedq1");
 const auto logit_error=error_stats("continued-logits",gold_next,actual_next);
 need(large ? logit_error.exact : logit_error.within_q8_budget(),"conecontinuedlogitsacceptance");
 printf("PASS realstagercone: %llu FFNrows versus%d; %s/4layers; retainedstate+continuedlogits %s\n",(unsigned long long)expected_total,N*layers,large?"large-cropped-tasks>=512":"2chunks",large?"exact":"Q8-budget-late-raw/logits; otherstate exact");
 // Checkpoint/restart is covered by the aligned fixture. The odd-grid
 // variant keeps the same numerical bands as its independent dense oracle.
 if(!thin) {
 // Stop at a real interior checkpoint, retain its exact bounded state, then
 // resume the SAME executor/cache to the final prompt boundary.
 executor->reset();
 DeepSeek4Cache checkpoint_gold;need(create_deepseek4_cache(backend,w,N+128,checkpoint_gold),"conecheckpointgoldcache");checkpoint_gold.prefill_mode=PrefillAttentionMode::Dense;
 setenv("LUCE_DS41_CAUSAL_DECODER_TAIL","0",1);
 std::vector<float>checkpoint_logits;
 need(deepseek4_prefill_layer_major(backend,0,w,checkpoint_gold,embed.data(),tokens.data(),0,thin?ds4_plan_prompt_bands(N/2,129,6,8192):std::vector<int>{N/2},nullptr,nullptr,nullptr,nullptr,0,nullptr,&checkpoint_logits),"conecheckpointreference");
 const auto checkpoint_state=bounded_state(checkpoint_gold);
 registry->initialize_paged_journal();setenv("LUCE_DS41_CAUSAL_DECODER_TAIL","1",1);
 need(executor->begin(783,tokens.data(),N,decoders,error,N/2),error.c_str());
 bool checkpoint_seen=false;steps=0;
 for(;;){auto p=executor->step(decoders,error);if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);need(++steps<32,"conecheckpointboundedsteps");
  if(p==AdaptivePrefillStager::Progress::Checkpoint){need(!checkpoint_seen&&executor->completed_tokens()==N/2,"coneexactcheckpointboundary");checkpoint_seen=true;compare_bounded(checkpoint_state,bounded_state(*executor->checkpoint_cache()),"checkpoint");}
  if(p==AdaptivePrefillStager::Progress::Complete)break;
 }
 need(checkpoint_seen,"conecheckpointseen");
 compare_bounded(final_state,bounded_state(*executor->completed_cache()),"resumed");
 printf("PASS realstagercone checkpoint%d resume%d: raw/comp/index/compressor counters + Engramhistory exact; late-raw %s at both boundaries\n",N/2,N,large?"exact":"Q8-budget");
 free_deepseek4_cache(checkpoint_gold);
 } else {
  printf("PASS thin-cone capture: 129-row chunks, finite retained state, exact source KV and bounded continuation error\n");
 }

 executor->reset();executor.reset();w.adaptive_runtime.reset();registry.reset();
 free_deepseek4_cache(canonical);ggml_backend_buffer_free(jbuf);ggml_free(jctx);
}
