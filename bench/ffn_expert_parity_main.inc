#include "ggml-ds41-bulk.h"
struct ParityDriver {
 using Configure=bool(*)(int,hipStream_t,hipEvent_t,hipEvent_t);
 Configure configure=nullptr;hipStream_t child=nullptr;hipEvent_t ready=nullptr,done=nullptr,start=nullptr,stop=nullptr;
 ParityDriver(){configure=(Configure)dlsym(RTLD_DEFAULT,"ds41_parity_configure");need(configure,"private parity DSO");HC(hipStreamCreateWithFlags(&child,hipStreamNonBlocking));for(auto*p:{&ready,&done,&start,&stop})HC(hipEventCreateWithFlags(p,hipEventBlockingSync));}
 void mode(int m){need(configure(m,child,ready,done),"mode configuration");}
 ~ParityDriver(){if(child)hipStreamSynchronize(child);if(configure)configure(0,nullptr,nullptr,nullptr);for(auto e:{ready,done,start,stop})if(e)hipEventDestroy(e);if(child)hipStreamDestroy(child);}
};
int main(int argc,char**argv)try{
 setvbuf(stdout,nullptr,_IONBF,0);
 if(argc!=3||std::string(argv[1])!="--run"){puts("usage --run native_payload_dir");return 2;}
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);unsetenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");setenv("GGML_CUDA_EAGER_REPLAY","0",1);unsetenv("LUCE_DS41_HC_F32_LT_CONTROL");configure_private_hip_wait_policy(true,false,0);ggml_backend_cuda_set_graphs_disabled_override(true);
 auto ba=ggml_backend_cuda_init(0);need(ba,"one FFN backend");auto pool=PinnedOwnerPool::create(16u<<20);auto bank=Bank::create_pinned(pool,size_t(16)<<30);auto provider=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,size_t(1)<<30,pool);need(ggml_backend_cuda_set_workspace_provider(ba,provider),"one device provider");auto sa=(hipStream_t)ggml_backend_cuda_get_stream(ba);
 {
  Weights weights(bank);weights.initialize(argv[2]);Ffn ffn(ba,weights);ParityDriver driver;Host scratch(pool,provider,8u<<20);
  auto resources=(void(*)())dlsym(RTLD_DEFAULT,"ds41_parity_resources");need(resources,"resource API");resources();
  printf("SCOPE FFNonly1 rows8192 members4 memberrows2048 attention0 generic_capture0 owned_replay0 child_stream%p\n",(void*)driver.child);
  auto execute=[&](int mode,bool poison){driver.mode(mode);ffn.reset();if(poison){auto w=ggml_ds41_bulk_layout(D,I,R,N,E);auto*p=(uint8_t*)ffn.packed.producer->src[5]->data;HC(hipMemsetAsync(p+w.hidden,0xa5,size_t(N)*R*I*2,sa));HC(hipMemsetAsync(p+w.routed,0xa5,size_t(N)*R*D*4,sa));}
   HC(hipEventRecord(driver.start,sa));auto wall0=std::chrono::steady_clock::now();need(ggml_backend_graph_compute_async(ba,ffn.g)==GGML_STATUS_SUCCESS,"full FFN async");HC(hipEventRecord(driver.stop,sa));HC(hipEventSynchronize(driver.stop));float ms;HC(hipEventElapsedTime(&ms,driver.start,driver.stop));return std::pair<double,double>{ms,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wall0).count()};};
  execute(0,true);std::vector<std::pair<ggml_tensor*,std::unique_ptr<Host>>>refs;
  auto save=[&](ggml_tensor*t){refs.emplace_back(t,snapshot(t,pool,provider));};save(ffn.packed.producer);save(ffn.packed.producer->src[6]);
  for(int s=0;s<S;s++){for(auto*t:{ffn.packed.normalized[s],ffn.packed.ids[s],ffn.packed.routing[s],ffn.segments[s].journal,ffn.packed.outputs[s],ffn.packed.completions[s]})save(t);}
  auto layout=ggml_ds41_bulk_layout(D,I,R,N,E);auto*workspace=(uint8_t*)ffn.packed.producer->src[5]->data;
  struct ScratchRef {size_t offset;std::vector<uint8_t> bytes;};std::vector<ScratchRef> scratchrefs;
  auto save_scratch=[&](size_t offset,size_t bytes){ScratchRef r{offset,std::vector<uint8_t>(bytes)};HC(hipMemcpy(r.bytes.data(),workspace+offset,bytes,hipMemcpyDeviceToHost));scratchrefs.emplace_back(std::move(r));};
  save_scratch(layout.ids_src,size_t(N)*R*4);save_scratch(layout.ids_dst,size_t(N)*R*4);save_scratch(layout.bounds,size_t(E+1)*4);save_scratch(layout.desc_big,size_t(layout.big_tiles)*4);save_scratch(layout.desc_small,size_t(layout.small_tiles)*4);save_scratch(layout.hidden,size_t(N)*R*I*2);save_scratch(layout.routed,size_t(N)*R*D*4);
  auto validate=[&]{for(auto&r:scratchrefs){std::vector<uint8_t> actual(r.bytes.size());HC(hipMemcpy(actual.data(),workspace+r.offset,actual.size(),hipMemcpyDeviceToHost));need(actual==r.bytes,"canonical scratch descriptors_hidden_routed");}for(auto&r:refs)exact(r.first,*r.second,scratch,"canonical_vs_partition_output_routes_journals_completion");};
  for(int mode:{1,2,0}){execute(mode,true);validate();printf("NUMERIC mode%d full_exact1 poisoned_hidden_routed1\n",mode);}
  uint64_t total=0,native=0;for(int s=0;s<S;s++){std::vector<uint64_t>j(ffn.journal.size());ggml_backend_tensor_get(ffn.segments[s].journal,j.data(),0,j.size()*8);auto*tail=(ds41_sample_tail*)(j.data()+2*E);need(tail->counter==T&&tail->request_hash==101u+s&&tail->base_position==START,"journal authority");for(int e=0;e<E;e++){total+=j[e];native+=j[E+e];}}
  need(native>0&&native<total,"mixed adaptive formats");printf("ROUTES native%llu total%llu\n",(unsigned long long)native,(unsigned long long)total);
  for(int mode:{0,1,2})execute(mode,false);
  for(int mode:{0,1,2,2,1,0}){double gpu=0,wall=0;int count=0;while(count<3||gpu<1000){auto t=execute(mode,false);gpu+=t.first;wall+=t.second;count++;}printf("WINDOW mode%d count%d GPU_ms%.9g wall_ms%.9g elapsed_GPU_ms%.9g whole_FFN1\n",mode,count,gpu/count,wall/count,gpu);fflush(stdout);}
  validate();
  for(int s=0;s<S;s++){std::vector<float>row(D);for(int t=0;t<T;t++){ggml_backend_tensor_get(ffn.segments[s].input,scratch.data(),size_t(t)*D*4,D*4);for(int k=0;k<D;k++)row[k]=value(size_t(t)*D+k,100+s);need(!memcmp(scratch.data(),row.data(),D*4),"FFN source immutable");}}
  weights.verify(scratch);auto snap=bank->snapshot();printf("PHYSICAL used%zu physical%zu peak%zu opaque%zu same_workspace1 no_new_tensor_owner1\n",snap.used,snap.physical,snap.peak,snap.opaque);ggml_backend_synchronize(ba);HC(hipStreamSynchronize(driver.child));
 }
 ggml_backend_synchronize(ba);ggml_backend_cuda_trim_pool(ba);need(ggml_backend_cuda_set_workspace_provider(ba,{}),"detach quiescent owners");ggml_backend_free(ba);provider->context_destroyed();provider.reset();need(bank->snapshot().used==0,"all physical refunds");puts("PASS full_FFN_expert_parity_modes012_outputs_journals_immutable_refund");return 0;
}catch(const std::exception&e){fprintf(stderr,"FAIL %s\n",e.what());return 1;}
