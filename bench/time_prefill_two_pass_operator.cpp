#define main qualification_main_unused
#include "check_prefill_two_pass_operator.cpp"
#undef main
#include <fstream>
int main(int argc,char**argv){
 assert(argc==3&&std::string(argv[1])=="--run");std::setvbuf(stdout,nullptr,_IONBF,0);
 setenv("LUCE_HIP_NO_AUTO_UMA","1",1);unsetenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);setenv("GGML_CUDA_MLA_STREAM_WMMA","1",1);setenv("GGML_CUDA_EAGER_REPLAY","1",1);
 auto backend=ggml_backend_cuda_init(0);assert(backend);ggml_backend_cuda_set_graphs_disabled_override(true);
 auto metadata=PinnedOwnerPool::create();auto bank=MandatoryWorkspaceBank::create_pinned(metadata,size_t(2)<<30);
 auto provider=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,64u<<20,metadata,256u<<20);assert(ggml_backend_cuda_set_workspace_provider(backend,provider));bank->set_coverage(MandatoryWorkspaceBank::Required);
 auto owner=std::make_shared<Owner>(backend,true,128);ggml_cuda_graph_pool_estimate estimate;assert(ggml_backend_cuda_size_graph_pool(ggml_backend_cuda_buffer_type(0),owner->graph,&estimate));
 auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(provider,(estimate.total_charge+4095)/4096*4096);assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));
 std::vector<float>x(size_t(T)*H*D);for(size_t i=0;i<x.size();i++)x[i]=random_value(i,1);
 std::vector<half>kv(size_t(owner->raw+COMP)*D);for(size_t i=0;i<kv.size();i++)kv[i]=__float2half_rn(random_value(i,2));
 std::vector<int>top(size_t(T)*KEEP);for(int t=0;t<T;t++)for(int j=0;j<KEEP;j++)top[t*KEEP+j]=(j*64+t*7)%COMP;
 std::vector<float>sink(H);for(int h=0;h<H;h++)sink[h]=h%8?random_value(h,3)*2:8.f;
 ggml_backend_tensor_set(owner->input,x.data(),0,x.size()*4);ggml_backend_tensor_set(owner->kv,kv.data(),0,kv.size()*2);ggml_backend_tensor_set(owner->top,top.data(),0,top.size()*4);ggml_backend_tensor_set(owner->sinks,sink.data(),0,sink.size()*4);
 auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));hipEvent_t a,b;assert(hipEventCreate(&a)==hipSuccess&&hipEventCreate(&b)==hipSuccess);std::vector<float>times;
 for(int i=0;i<11;i++){assert(ggml_backend_cuda_eager_replay_begin(backend,owner->graph,std::static_pointer_cast<const void>(owner)));assert(hipEventRecord(a,stream)==hipSuccess);assert(ggml_backend_graph_compute(backend,owner->graph)==GGML_STATUS_SUCCESS);assert(hipEventRecord(b,stream)==hipSuccess&&hipEventSynchronize(b)==hipSuccess);ggml_backend_cuda_eager_replay_end(backend);float ms;assert(hipEventElapsedTime(&ms,a,b)==hipSuccess);if(i>=4)times.push_back(ms);}
 std::sort(times.begin(),times.end());ggml_cuda_eager_replay_stats stats{};assert(ggml_backend_cuda_eager_replay_get_stats(backend,&stats));assert(stats.captures>=1&&stats.replays>=8&&!stats.fallbacks);
 ggml_backend_tensor_get(owner->out,x.data(),0,x.size()*4);for(float v:x)assert(std::isfinite(v));std::ofstream dump(argv[2],std::ios::binary);dump.write(reinterpret_cast<const char*>(x.data()),x.size()*4);dump.close();
 printf("ACTUAL_OPERATOR median_ms=%.6f min_ms=%.6f max_ms=%.6f pool=%zu largest=%zu captures=%llu replays=%llu fallbacks=%llu\n",times[3],times.front(),times.back(),estimate.total_charge,estimate.largest_request,(unsigned long long)stats.captures,(unsigned long long)stats.replays,(unsigned long long)stats.fallbacks);
 hipEventDestroy(a);hipEventDestroy(b);ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(owner->ctx),ggml_get_mem_size(owner->ctx));owner.reset();assert(ggml_backend_cuda_set_eager_pool_budget(backend,nullptr));ggml_backend_free(backend);assert(ggml_backend_cuda_clear_workspace_provider(0,provider));
}
