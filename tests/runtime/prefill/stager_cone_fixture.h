// Component fixture: shared immutable random weights, real production stager,
// multiple chunks, skipped/cropped layers, real tentative journal publication.
static void check_stager_cone(DeepSeek4Weights &w, ggml_backend_t backend,
        const std::shared_ptr<MandatoryWorkspaceBank> &bank, const std::vector<uint64_t> &ptr) {
 const bool large = std::getenv("DS41_CONE_LARGE") != nullptr;
 const int N = large ? 2048 : 1024;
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
  double signal=0,error=0,maxabs=0,maxgold=0;
  for(size_t i=0;i<gold.size();i++){need(std::isfinite(gold[i])&&std::isfinite(actual[i]),"conediagnosticfinite");
   const double delta=double(actual[i])-gold[i];error+=delta*delta;signal+=double(gold[i])*gold[i];maxabs=std::max(maxabs,std::abs(delta));maxgold=std::max(maxgold,std::abs(double(gold[i])));}
  printf("CONE error %s values%zu NMSE%.12g maxabs%.12g refmax%.12g exact%d\n",label,gold.size(),signal?error/signal:error,maxabs,maxgold,int(gold==actual));
  dump((std::string(label)+"-gold").c_str(),gold);dump((std::string(label)+"-actual").c_str(),actual);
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
 std::vector<float>gold_logits;
 need(deepseek4_prefill_layer_major(backend,0,w,canonical,embed.data(),tokens.data(),0,{N/2,N/2},nullptr,nullptr,nullptr,nullptr,0,nullptr,&gold_logits),"conedensereference");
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
 std::string error;need(executor->begin(782,tokens.data(),N,decoders,error),error.c_str());
 int steps=0;for(;;){auto p=executor->step(decoders,error);if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);if(p==AdaptivePrefillStager::Progress::Complete)break;need(++steps<32,"coneboundedsteps");}
 auto*actual=executor->completed_cache();need(actual,"conecompletedcache");
 uint64_t expected_total=0;std::vector<uint64_t>journal(layers*stride);ggml_backend_tensor_get(global,journal.data(),0,journal.size()*8);
 for(int il=0;il<layers;il++){
  const auto cone=ds4_prefill_layer_rows(N,layers,il,1,swa,true);
  if(large)need(cone.count>=512,"conelargecroppedtasksstayF16dispatch");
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
 const auto actual_state=bounded_state(*actual);
 for(size_t i=0;i<final_state.size();++i)if(final_state[i]!=actual_state[i]) {
  size_t first=0;while(first<std::min(final_state[i].size(),actual_state[i].size())&&final_state[i][first]==actual_state[i][first])++first;
  fprintf(stderr,"CONE bounded mismatch section%zu layer%zu field%zu bytes%zu/%zu first%zu\n",i,i/8,i%8,final_state[i].size(),actual_state[i].size(),first);
 }
 for(int il=0;il<layers;il++){
  const auto &gold=final_state[size_t(il)*8],&value=actual_state[size_t(il)*8];
  need(gold.size()==value.size()&&gold.size()%2==0,"conerawdiagnosticshape");
  std::vector<float>a(gold.size()/2),b(a.size());
  for(size_t i=0;i<a.size();i++){ggml_fp16_t x,y;memcpy(&x,gold.data()+2*i,2);memcpy(&y,value.data()+2*i,2);a[i]=ggml_fp16_to_fp32(x);b[i]=ggml_fp16_to_fp32(y);}
  error_stats(("raw-layer"+std::to_string(il)).c_str(),a,b);
 }
 // Keep strict acceptance, but first report continued-logit error as well.
 const bool bounded_exact=final_state==actual_state;
 // Continued q1 reads the retained KV/compressor state after the cold prefix.
 std::vector<float>hc,gold_next,actual_next;
 need(deepseek4_step_layer_range(backend,0,w,canonical,hc,embed.data(),1,N,0,layers,&gold_next,tokens.data()),"conegoldcontinuedq1");
 need(deepseek4_step_layer_range(backend,0,w,*actual,hc,embed.data(),1,N,0,layers,&actual_next,tokens.data()),"coneactualcontinuedq1");
 error_stats("continued-logits",gold_next,actual_next);
 need(bounded_exact,"coneallboundedstatesandEngramhistoryexact");
 need(gold_next==actual_next&&!gold_next.empty(),"conecontinuedlogitsexact");
 printf("PASS realstagercone: %llu FFNrows versus%d; %s/4layers; retainedKV/compressor bytes + continuedlogits exact\n",(unsigned long long)expected_total,N*layers,large?"large-cropped-tasks>=512":"2chunks");
 // Stop at a real interior checkpoint, retain its exact bounded state, then
 // resume the SAME executor/cache to the final prompt boundary.
 executor->reset();
 DeepSeek4Cache checkpoint_gold;need(create_deepseek4_cache(backend,w,N+128,checkpoint_gold),"conecheckpointgoldcache");checkpoint_gold.prefill_mode=PrefillAttentionMode::Dense;
 setenv("LUCE_DS41_CAUSAL_DECODER_TAIL","0",1);
 std::vector<float>checkpoint_logits;
 need(deepseek4_prefill_layer_major(backend,0,w,checkpoint_gold,embed.data(),tokens.data(),0,{N/2},nullptr,nullptr,nullptr,nullptr,0,nullptr,&checkpoint_logits),"conecheckpointreference");
 const auto checkpoint_state=bounded_state(checkpoint_gold);
 registry->initialize_paged_journal();setenv("LUCE_DS41_CAUSAL_DECODER_TAIL","1",1);
 need(executor->begin(783,tokens.data(),N,decoders,error,N/2),error.c_str());
 bool checkpoint_seen=false;steps=0;
 for(;;){auto p=executor->step(decoders,error);if(p==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);need(++steps<32,"conecheckpointboundedsteps");
  if(p==AdaptivePrefillStager::Progress::Checkpoint){need(!checkpoint_seen&&executor->completed_tokens()==N/2,"coneexactcheckpointboundary");checkpoint_seen=true;need(bounded_state(*executor->checkpoint_cache())==checkpoint_state,"conecheckpointboundedstateexact");}
  if(p==AdaptivePrefillStager::Progress::Complete)break;
 }
 need(checkpoint_seen&&bounded_state(*executor->completed_cache())==final_state,"coneresumedfinalstateexact");
 printf("PASS realstagercone checkpoint%d resume%d: raw/comp/index/compressor counters + Engramhistory exact at both boundaries\n",N/2,N);
 free_deepseek4_cache(checkpoint_gold);
 executor->reset();executor.reset();w.adaptive_runtime.reset();registry.reset();
 free_deepseek4_cache(canonical);ggml_backend_buffer_free(jbuf);ggml_free(jctx);
}
