#include "deepseek4/adaptive_mixed_registry.h"
#include "deps/llama.cpp/ggml/src/ggml-cuda/ds41-mixed-kernels/native/ds41_mixed_ffn.cuh"
#include <fstream>
#include <iostream>
#include <unistd.h>
using Registry=luce::deepseek4::AdaptiveMixedRegistry;
using Storage=luce::common::PinnedExpertStorage;
using Budget=luce::common::PinnedExpertBudget;
using Timing=luce::common::PinnedExpertTiming;
static void ok(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<class T>T* alloc(size_t n){T*p=nullptr;ok(hipMalloc((void**)&p,n*sizeof(T)));return p;}
int main(int argc,char**argv){
 alarm(120);const bool churn=argc>1&&std::string(argv[1])=="churn";
 constexpr int dim=5120,inter=2304,experts=3,routes=6,layers=40,steps=96;
 const std::array<size_t,6> sizes{size_t(dim)*inter/2,size_t(dim)*inter/2,size_t(dim)*inter/2,size_t(dim)*inter/32,size_t(dim)*inter/32,size_t(dim)*inter/32};
 std::array<size_t,6>offset{};size_t extent=0;for(int j=0;j<6;++j){offset[j]=extent;extent+=sizes[j];}
 char file[]="/tmp/ds41-pin-contention-XXXXXX";int fd=mkstemp(file);if(fd<0)throw std::runtime_error("mkstemp");unlink(file);
 std::vector<unsigned char>bytes(extent,0);if(write(fd,bytes.data(),bytes.size())!=ssize_t(bytes.size()))throw std::runtime_error("write");bytes.clear();bytes.shrink_to_fit();
 auto loader=[&](int,int,Budget&budget){return Storage::allocate_and_fill(budget,sizes,[&](size_t j,void*p,size_t n){size_t done=0;while(done<n){auto got=pread(fd,(char*)p+done,n-done,offset[j]+done);if(got<=0)throw std::runtime_error("pread");done+=got;}});};
 hipStream_t stream=nullptr;ok(hipStreamCreate(&stream));
 auto* ptrs=alloc<uint64_t>(6*experts);auto* formats=alloc<uint8_t>(experts);
 std::vector<void*>cold;std::vector<uintptr_t>baseline(6*experts,0);
 for(int j=0;j<3;++j){void*p=nullptr;ok(hipMalloc(&p,16<<20));ok(hipMemset(p,0,16<<20));cold.push_back(p);for(int e=0;e<experts;++e)baseline[j*experts+e]=(uintptr_t)p;}
 std::vector<uint8_t>fmts(experts,16);ok(hipMemcpy(ptrs,baseline.data(),baseline.size()*8,hipMemcpyHostToDevice));ok(hipMemcpy(formats,fmts.data(),fmts.size(),hipMemcpyHostToDevice));
 auto*x=alloc<float>(dim);auto*weights=alloc<float>(routes);auto*ids=alloc<int32_t>(routes);auto*out=alloc<float>(routes*dim);
 std::vector<float>hx(dim,1),hw(routes,1.f/routes);std::vector<int32_t>hi(routes,2);
 ok(hipMemcpy(x,hx.data(),dim*4,hipMemcpyHostToDevice));ok(hipMemcpy(weights,hw.data(),routes*4,hipMemcpyHostToDevice));ok(hipMemcpy(ids,hi.data(),routes*4,hipMemcpyHostToDevice));
 void*workspace=nullptr;ok(hipMalloc(&workspace,ds41_mixed::workspace_bytes(dim,inter,routes)));auto scratch=ds41_mixed::workspace_from_buffer(workspace,dim,inter,routes);
 auto layer=[&]{ok(ds41_mixed::launch(ptrs,formats,ids,x,weights,out,scratch,dim,inter,routes,experts,dim,10,stream));};
 layer();ok(hipStreamSynchronize(stream));hipGraph_t graph=nullptr;hipGraphExec_t exec=nullptr;
 ok(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));for(int i=0;i<layers;++i)layer();ok(hipStreamEndCapture(stream,&graph));ok(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
 hipEvent_t begin=nullptr,end=nullptr;ok(hipEventCreate(&begin));ok(hipEventCreate(&end));
 double gpu_ms=0,before_ms=0,after_ms=0,launch_ms=0;Registry::Stats stats;Registry::PhaseTimings phases;
 const auto wall_begin=std::chrono::steady_clock::now();
 {
  Registry registry(dim,inter,experts,extent,loader,0,false);
  registry.bind_layer(0,ptrs,formats,baseline);
  for(int step=0;step<steps;++step){
   auto a=std::chrono::steady_clock::now();registry.before_graph(stream);auto b=std::chrono::steady_clock::now();
   if(churn){auto s=registry.stats();int target=int(s.published%2);registry.request_upgrade(0,target);}
   ok(hipEventRecord(begin,stream));auto c=std::chrono::steady_clock::now();ok(hipGraphLaunch(exec,stream));auto d=std::chrono::steady_clock::now();registry.after_graph(stream);auto e=std::chrono::steady_clock::now();
   ok(hipEventRecord(end,stream));ok(hipEventSynchronize(end));float elapsed=0;ok(hipEventElapsedTime(&elapsed,begin,end));gpu_ms+=elapsed;
   before_ms+=std::chrono::duration<double,std::milli>(b-a).count();launch_ms+=std::chrono::duration<double,std::milli>(d-c).count();after_ms+=std::chrono::duration<double,std::milli>(e-d).count();
  }
  stats=registry.stats();phases=registry.phase_timings();
  const double wall_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-wall_begin).count();
  std::cout<<"{\"churn\":"<<churn<<",\"steps\":"<<steps<<",\"layers\":"<<layers<<",\"wall_ms\":"<<wall_ms<<",\"graph_event_ms\":"<<gpu_ms<<",\"before_ms\":"<<before_ms<<",\"after_ms\":"<<after_ms<<",\"launch_ms\":"<<launch_ms<<",\"collect_ms\":"<<phases.collect_ns/1e6<<",\"pressure_ms\":"<<phases.pressure_ns/1e6<<",\"journal_ms\":"<<phases.journal_ns/1e6<<",\"policy_ms\":"<<phases.policy_ns/1e6<<",\"publication_ms\":"<<phases.publish_ns/1e6<<",\"published\":"<<stats.published<<",\"demoted\":"<<stats.demoted<<",\"load_failures\":"<<stats.load_failures<<",\"allocations\":"<<Timing::allocations.load()<<",\"frees\":"<<Timing::frees.load()<<",\"allocation_ms\":"<<Timing::allocation_ns.load()/1e6<<",\"lock_ms\":"<<Timing::lock_ns.load()/1e6<<",\"fill_ms\":"<<Timing::fill_ns.load()/1e6<<",\"unlock_ms\":"<<Timing::unlock_ns.load()/1e6<<",\"free_ms\":"<<Timing::free_ns.load()/1e6<<"}\n";
 }
 close(fd);ok(hipGraphExecDestroy(exec));ok(hipGraphDestroy(graph));for(void*p:cold)ok(hipFree(p));ok(hipFree(ptrs));ok(hipFree(formats));ok(hipFree(x));ok(hipFree(weights));ok(hipFree(ids));ok(hipFree(out));ok(hipFree(workspace));ok(hipEventDestroy(begin));ok(hipEventDestroy(end));ok(hipStreamDestroy(stream));
}
