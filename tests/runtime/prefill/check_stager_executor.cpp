// Actual DS4 graph implementation, bounded synthetic one-layer weights, no model/NVMe.
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/deepseek4_snapshot.h"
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
static void check(int ratio,int hot){
 AdaptivePrefillProfile profile{true,true,ds4_env_flag("LUCE_DS41_MONOLITHIC_LAYER_MAJOR"),ds4_env_flag("LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC"),ds4_env_flag("LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL")};
 if(const char*error=ds41_stager_profile_error(profile))throw std::runtime_error(error);
 printf("PROFILE staggered1 dense1 monolithic1 GPUHC1 deviceResidual1 ratio%d hot%d\n",ratio,hot);
 auto backend=ggml_backend_cuda_init(0);need(backend,"backend");
 auto test_metadata=PinnedOwnerPool::create();auto test_bank=MandatoryWorkspaceBank::create_pinned(test_metadata,4ull<<30);
 auto test_provider=std::make_shared<MandatoryWorkspaceCudaProvider>(test_bank,256u<<20);
 need(ggml_backend_cuda_set_workspace_provider(backend,test_provider),"componentphysicalproviderattach");
 test_bank->set_coverage(MandatoryWorkspaceBank::Required); // Isolated test domain, never production attestation.
 DeepSeek4Weights w;w.backend=backend;w.arch="deepseek41";w.n_layer=2;w.n_embd=5120;w.n_vocab=64;w.n_head=64;w.n_head_kv=1;w.head_dim=512;w.n_rot=64;w.n_out_group=8;w.n_lora_q=1280;w.n_lora_o=1024;w.n_expert=6;w.n_expert_used=6;w.n_ff_exp=2304;w.n_hash_layer=0;w.n_swa=128;w.n_indexer_head=32;w.n_indexer_head_dim=128;w.n_indexer_top_k=(std::getenv("DS41_METADATA_LONG")||std::getenv("DS41_POPULATED_64K"))?512:2; // bounded fixture forces real top-k selection after the seed
w.n_hc=4;w.n_hc_sinkhorn_iter=20;w.compress_ratios={uint32_t(ratio),uint32_t(ratio)};w.kv_src={0,1};w.idx_src={0,1};w.kv_source_flags={1,1};w.index_source_flags={1,1};w.kv_source_layer_ids={0,1};w.index_source_layer_ids={0,1};w.shared_index_topk=true;w.indexer_rotate=false;w.hc_staggered_pre=true;w.attn_q_head_norm=false;w.ctx=ggml_init({16<<20,nullptr,true});w.layers.resize(2);auto&L=w.layers[0];
 auto tensor=[&](ggml_type t,int a,int b=1,int c=1){return ggml_new_tensor_3d(w.ctx,t,a,b,c);};auto mat=[&](int a,int b){return tensor(GGML_TYPE_Q8_0,a,b);};auto norm=[&](int a){return tensor(GGML_TYPE_F32,a);};
 L.attn_norm=norm(5120);L.attn_q_a=mat(5120,1280);L.attn_q_a_norm=norm(1280);L.attn_q_b=mat(1280,32768);L.attn_kv=mat(5120,512);L.attn_kv_a_norm=norm(512);L.attn_sinks=norm(64);L.attn_output_a=mat(4096,8192);L.attn_output_b=mat(8192,5120);L.attn_compressor_ape=tensor(GGML_TYPE_F32,512,ratio);L.attn_compressor_kv=mat(5120,512);L.attn_compressor_gate=mat(5120,512);L.attn_compressor_norm=norm(512);L.indexer_attn_q_b=mat(1280,4096);L.indexer_proj=mat(5120,32);L.indexer_k=mat(512,128);L.indexer_k_norm=norm(128);
 L.ffn_norm=norm(5120);L.ffn_gate_inp=mat(5120,6);L.ffn_gate_exps=tensor(GGML_TYPE_IQ2_XXS,5120,2304,6);L.ffn_up_exps=tensor(GGML_TYPE_IQ2_XXS,5120,2304,6);L.ffn_down_exps=tensor(GGML_TYPE_Q2_K,2304,5120,6);L.ffn_gate_shexp=mat(5120,2304);L.ffn_up_shexp=mat(5120,2304);L.ffn_down_shexp=mat(2304,5120);
 L.hc_attn_fn=tensor(GGML_TYPE_F16,20480,24);L.hc_attn_scale=norm(3);L.hc_attn_base=norm(24);L.hc_ffn_fn=tensor(GGML_TYPE_F16,20480,24);L.hc_ffn_scale=norm(3);L.hc_ffn_base=norm(24);w.output_hc_fn=tensor(GGML_TYPE_F16,20480,24);w.output_hc_scale=norm(3);w.output_hc_base=norm(24);w.out_norm=norm(5120);w.output=mat(5120,64);L.adaptive_expert_pointers=tensor(GGML_TYPE_I64,6,6);L.adaptive_expert_formats=tensor(GGML_TYPE_I8,6);L.adaptive_expert_usage=ggml_new_tensor_1d(w.ctx,GGML_TYPE_I64,12+sizeof(ds41_sample_tail)/8);
 std::vector<ggml_tensor*>native,scales;for(int j=0;j<3;j++){int k=j==2?2304:5120,n=j==2?5120:2304;native.push_back(tensor(GGML_TYPE_I8,k/2,n*6));scales.push_back(tensor(GGML_TYPE_I8,k/32,n*6));}
 w.buf=ggml_backend_alloc_ctx_tensors(w.ctx,backend);need(w.buf,"weights");std::mt19937 rng(495);for(auto*t=ggml_get_first_tensor(w.ctx);t;t=ggml_get_next_tensor(w.ctx,t)){std::vector<uint8_t>data(ggml_nbytes(t),0);if(t->type==GGML_TYPE_Q8_0||t->type==GGML_TYPE_IQ2_XXS||t->type==GGML_TYPE_Q2_K){for(auto&v:data)v=rng();auto d=ggml_fp32_to_fp16(.0002f);size_t bs=ggml_type_size(t->type);for(size_t off=0;off<data.size();off+=bs){if(t->type==GGML_TYPE_Q2_K){memcpy(data.data()+off+bs-4,&d,2);memcpy(data.data()+off+bs-2,&d,2);}else memcpy(data.data()+off,&d,2);}}else if(t->type==GGML_TYPE_F16){auto*d=reinterpret_cast<ggml_fp16_t*>(data.data());for(size_t i=0;i<data.size()/2;i++)d[i]=ggml_fp32_to_fp16(float(int(rng()%101)-50)*.00001f);}else if(t->type==GGML_TYPE_F32){auto*d=reinterpret_cast<float*>(data.data());for(size_t i=0;i<data.size()/4;i++)d[i]=t->ne[0]==24?0.f:1.f;}ggml_backend_tensor_set(t,data.data(),0,data.size());}
 for(auto*t:native){std::vector<uint8_t>data(ggml_nbytes(t));for(auto&v:data)v=rng();ggml_backend_tensor_set(t,data.data(),0,data.size());}for(auto*t:scales){std::vector<uint8_t>data(ggml_nbytes(t),116);ggml_backend_tensor_set(t,data.data(),0,data.size());}
 std::vector<uint64_t>ptr(36);for(int j=0;j<3;j++)for(int e=0;e<6;e++){auto*t=j==0?L.ffn_gate_exps:j==1?L.ffn_up_exps:L.ffn_down_exps;ptr[j*6+e]=reinterpret_cast<uintptr_t>(e<hot?native[j]->data:t->data)+size_t(e)*(e<hot?ggml_nbytes(native[j])/6:t->nb[2]);ptr[(j+3)*6+e]=e<hot?reinterpret_cast<uintptr_t>(scales[j]->data)+size_t(e)*ggml_nbytes(scales[j])/6:0;}ggml_backend_tensor_set(L.adaptive_expert_pointers,ptr.data(),0,ptr.size()*8);std::vector<uint8_t>formats(6,16);for(int e=0;e<hot;e++)formats[e]=4;ggml_backend_tensor_set(L.adaptive_expert_formats,formats.data(),0,6);


 if(std::getenv("DS41_CONE_FIXTURE")) {
  check_stager_cone(w,backend,test_bank,ptr);
  deepseek4_release_runtime_graphs(w);w.shared_hc_mirrors.reset();ggml_backend_buffer_free(w.buf);ggml_free(w.ctx);
  ggml_backend_cuda_trim_pool(backend);need(ggml_backend_cuda_clear_workspace_provider(0,test_provider),"coneproviderclear");
  ggml_backend_free(backend);test_provider->context_destroyed();need(test_bank->snapshot().used==0,"coneticketsrefunded");return;
 }
 w.layers[1]=w.layers[0]; // bounded two-layer fixture; immutable weight sharing is explicit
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
 auto*jctx=ggml_init({ggml_tensor_overhead()+4096,nullptr,true});
 auto*global=ggml_new_tensor_1d(jctx,GGML_TYPE_I64,2*(12+sizeof(ds41_sample_tail)/8));
 auto*jbuf=ggml_backend_alloc_ctx_tensors(jctx,backend);need(jbuf,"globaljournal");ggml_backend_buffer_clear(jbuf,0);
 std::array<const void*,3>bases={L.ffn_gate_exps->data,L.ffn_up_exps->data,L.ffn_down_exps->data};
 for(auto*t:{L.ffn_gate_exps,L.ffn_up_exps,L.ffn_down_exps})need(ggml_cuda_ds41_register_expert_pointers(t->data,t->nb[2],6),"registerpreferred");
 for(int il=0;il<2;il++){
  registry->bind_layer(il,L.adaptive_expert_pointers->data,L.adaptive_expert_formats->data,ptr);
  registry->bind_prefill_publication(il,[bases](void*device,uint64_t epoch,hipStream_t stream){const void*tables[3]={device,static_cast<uintptr_t*>(device)+6,static_cast<uintptr_t*>(device)+12};return ggml_cuda_ds41_publish_expert_triple(bases.data(),tables,6,epoch,stream);});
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
 if(!(executor->begin(772,tokens.data(),N,true,error)))throw std::runtime_error(error);
 int yields=0;for(;;){auto result=executor->step(true,error);if(result==AdaptivePrefillStager::Progress::Failed)throw std::runtime_error(error);if(result==AdaptivePrefillStager::Progress::Complete)break;++yields;need(yields<8,"boundedsteps");}
 ggml_backend_tensor_get(global,journal_after.data(),0,journal_after.size());
 for(int il=0;il<2;il++){
  const auto*layer=reinterpret_cast<const uint64_t*>(journal_after.data())+il*(12+sizeof(ds41_sample_tail)/8);
  uint64_t routes=0;for(int e=0;e<6;e++)routes+=layer[e];need(routes==N*6,"committedroutecountsexact");
  const auto*tail=reinterpret_cast<const ds41_sample_tail*>(layer+12);need(tail->counter==N,"committedrowcountsexact");
  for(const auto&record:tail->records)need(record.request_hash==772&&record.position<N&&record.precision_epoch==0,"sampleactualrequestpositionepoch");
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
 need(executor->begin(774,tokens.data(),N,true,error,32),"checkpointbegin");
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
 executor->reset();need(bank->snapshot().stager_generation==0,"checkpointgenerationretired");
 printf("PASS exactcheckpoint/rangedimport/samecachebulkresume/immutableprefix ratio%d\n",ratio);
 free_deepseek4_paged_cache(paged);executor.reset();
 registry->shutdown_maintenance();w.adaptive_runtime.reset();registry.reset();ggml_backend_buffer_free(jbuf);ggml_free(jctx);
 for(auto base:bases)ggml_cuda_ds41_unregister_expert_pointers(base);
 printf("PASS actual executor ratio%d cancel/rebegin/layer-yield/state/import/retire; synthetic-domain coverage only\n",ratio);
 band.pinned_hc_owner.reset();pinned_hc.reset();permit.reset();
 if(pinned_bank){pinned_bank->retire_opaque_after_context_destroy(std::move(opaque));need(pinned_bank->snapshot().used==0,"pinnedCPUledgerrefund");}
 ds4_retire_borrowed_hc_graphs(b.layer_range_cache,buf);ggml_backend_buffer_free(buf);ggml_free(ctx);
 deepseek4_release_runtime_graphs(w);free_deepseek4_cache(a);free_deepseek4_cache(b);free_deepseek4_cache(c);w.shared_hc_mirrors.reset();ggml_backend_buffer_free(w.buf);ggml_free(w.ctx);
 ggml_backend_cuda_trim_pool(backend);need(ggml_backend_cuda_clear_workspace_provider(0,test_provider),"componentphysicalproviderclear");
 ggml_backend_free(backend);test_provider->context_destroyed();need(test_bank->snapshot().used==0,"allcomponentphysicalticketsrefunded");
}
int main(int argc,char**argv){setvbuf(stdout,nullptr,_IOLBF,0);setenv("LUCE_HIP_NO_AUTO_UMA","1",1);setenv("LUCE_DS41_DEVICE_ONLY_PREFILL","1",1);setenv("LUCE_DS41_DEVICE_ONLY_BOUNDARY","1",1);setenv("LUCE_DS41_MONOLITHIC_LAYER_MAJOR","1",1);setenv("LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL","1",1);setenv("LUCE_DS4_HYBRID_PREFILL_GPU_HC","1",1);setenv("LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC","1",1);try{check(argc>1?atoi(argv[1]):2,argc>2?atoi(argv[2]):0);}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}}
