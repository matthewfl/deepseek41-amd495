// Component fixture: shared immutable random weights, real production stager,
// multiple chunks, skipped/cropped layers, real tentative journal publication.
static void check_stager_cone(DeepSeek4Weights &w, ggml_backend_t backend,
        const std::shared_ptr<MandatoryWorkspaceBank> &bank, const std::vector<uint64_t> &ptr) {
 constexpr int N=1024, layers=4;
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
 std::vector<float>gold_logits;
 need(deepseek4_prefill_layer_major(backend,0,w,canonical,embed.data(),tokens.data(),0,{512,512},nullptr,nullptr,nullptr,nullptr,0,nullptr,&gold_logits),"conedensereference");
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
 auto executor=AdaptivePrefillStager::create(registry->owner_metadata_pool(),bank,backend,0,w,N+128);
 std::string error;need(executor->begin(782,tokens.data(),N,true,error),error.c_str());
 int steps=0;for(;;){auto p=executor->step(true,error);if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);if(p==AdaptivePrefillStager::Progress::Complete)break;need(++steps<32,"coneboundedsteps");}
 auto*actual=executor->completed_cache();need(actual,"conecompletedcache");
 uint64_t expected_total=0;std::vector<uint64_t>journal(layers*stride);ggml_backend_tensor_get(global,journal.data(),0,journal.size()*8);
 for(int il=0;il<layers;il++){
  const auto cone=ds4_prefill_layer_rows(N,layers,il,1,128,true);
  const auto *tail=reinterpret_cast<const ds41_sample_tail*>(journal.data()+il*stride+12);
  need(tail->counter==uint64_t(cone.count),"conehonestexecutedrows");expected_total+=cone.count;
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
 need(final_state==bounded_state(*actual),"coneallboundedstatesandEngramhistoryexact");
 // Continued q1 reads the retained KV/compressor state after the cold prefix.
 std::vector<float>hc,gold_next,actual_next;
 need(deepseek4_step_layer_range(backend,0,w,canonical,hc,embed.data(),1,N,0,layers,&gold_next,tokens.data()),"conegoldcontinuedq1");
 need(deepseek4_step_layer_range(backend,0,w,*actual,hc,embed.data(),1,N,0,layers,&actual_next,tokens.data()),"coneactualcontinuedq1");
 need(gold_next==actual_next&&!gold_next.empty(),"conecontinuedlogitsexact");
 printf("PASS realstagercone: %llu FFNrows versus%d; 2chunks/4layers; retainedKV/compressor bytes + continuedlogits exact\n",(unsigned long long)expected_total,N*layers);
 // Stop at a real interior checkpoint, retain its exact bounded state, then
 // resume the SAME executor/cache to the final prompt boundary.
 executor->reset();
 DeepSeek4Cache checkpoint_gold;need(create_deepseek4_cache(backend,w,N+128,checkpoint_gold),"conecheckpointgoldcache");checkpoint_gold.prefill_mode=PrefillAttentionMode::Dense;
 setenv("LUCE_DS41_CAUSAL_DECODER_TAIL","0",1);
 std::vector<float>checkpoint_logits;
 need(deepseek4_prefill_layer_major(backend,0,w,checkpoint_gold,embed.data(),tokens.data(),0,{512},nullptr,nullptr,nullptr,nullptr,0,nullptr,&checkpoint_logits),"conecheckpointreference");
 const auto checkpoint_state=bounded_state(checkpoint_gold);
 registry->initialize_paged_journal();setenv("LUCE_DS41_CAUSAL_DECODER_TAIL","1",1);
 need(executor->begin(783,tokens.data(),N,true,error,512),error.c_str());
 bool checkpoint_seen=false;steps=0;
 for(;;){auto p=executor->step(true,error);if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);need(++steps<32,"conecheckpointboundedsteps");
  if(p==AdaptivePrefillStager::Progress::Checkpoint){need(!checkpoint_seen&&executor->completed_tokens()==512,"coneexactcheckpointboundary");checkpoint_seen=true;need(bounded_state(*executor->checkpoint_cache())==checkpoint_state,"conecheckpointboundedstateexact");}
  if(p==AdaptivePrefillStager::Progress::Complete)break;
 }
 need(checkpoint_seen&&bounded_state(*executor->completed_cache())==final_state,"coneresumedfinalstateexact");
 printf("PASS realstagercone checkpoint512 resume1024: raw/comp/index/compressor counters + Engramhistory exact at both boundaries\n");
 free_deepseek4_cache(checkpoint_gold);
 executor->reset();executor.reset();w.adaptive_runtime.reset();registry.reset();
 free_deepseek4_cache(canonical);ggml_backend_buffer_free(jbuf);ggml_free(jctx);
}
