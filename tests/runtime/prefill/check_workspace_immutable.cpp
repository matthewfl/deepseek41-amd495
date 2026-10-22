#include "common/mandatory_workspace_cuda_provider.h"
#include "deepseek4/shared_immutable_array.h"
#include "workspace-provider.h"
#include <cassert>
#include <iostream>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
using namespace luce::common;
int main(){
 auto pool=PinnedOwnerPool::create();auto bank=MandatoryWorkspaceBank::create_pinned(pool,1u<<20);
 auto provider=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,bank,4096,pool);ggml_cuda_workspace_binding binding;assert(binding.set(provider));
 // Diagnostics must follow shared ownership and refund failed reservations.
 { auto graph=binding.reserve(8192,ggml_cuda_workspace_kind::HostGraphBuffer);
   auto host=binding.reserve(4096,ggml_cuda_workspace_kind::HostPhysical);
   auto live=binding.live_reservations();
   assert(live.counts[3]==1&&live.bytes[3]==8192&&live.counts[2]==1&&live.bytes[2]==4096);
   assert(!binding.clear_if(provider));
   graph.reset();live=binding.live_reservations();assert(live.counts[3]==0&&live.bytes[3]==0);
   bool denied=false;try{binding.reserve(2u<<20,ggml_cuda_workspace_kind::GraphBuffer);}catch(const std::bad_alloc&){denied=true;}
   live=binding.live_reservations();assert(denied&&live.counts[1]==0&&live.bytes[1]==0&&live.counts[2]==1);
 }
 assert(binding.outstanding()==0);
 float values[1024];for(int i=0;i<1024;++i)values[i]=float(i);
 auto ticket=binding.reserve(4096,ggml_cuda_workspace_kind::HostPhysical);assert(bank->snapshot().pending==4096);
 luce::deepseek4::SharedImmutableArray<float>first(values,1024,std::move(ticket),pool);assert(first.admitted()&&first.charged_bytes()==4096&&bank->snapshot().physical==4096);
 auto copy=first;first.clear();assert(bank->snapshot().physical==4096&&copy[1023]==1023);copy.clear();assert(bank->snapshot().physical==0);
 auto filled=luce::deepseek4::SharedImmutableArray<float>::allocate_and_fill(1024,binding.reserve(4096,ggml_cuda_workspace_kind::HostPhysical),pool,[&](float*dst,size_t n){assert(bank->snapshot().physical==4096);for(size_t i=0;i<n;++i)dst[i]=values[i];});assert(filled[777]==777);filled.clear();assert(bank->snapshot().physical==0);
 bool fill_failed=false;try{auto bad=luce::deepseek4::SharedImmutableArray<float>::allocate_and_fill(1024,binding.reserve(4096,ggml_cuda_workspace_kind::HostPhysical),pool,[](float*,size_t){throw std::runtime_error("injected read failure");});}catch(const std::runtime_error&){fill_failed=true;}assert(fill_failed&&bank->snapshot().pending==0&&bank->snapshot().physical==0&&!bank->snapshot().poisoned);
 pid_t child=fork();assert(child>=0);if(!child){struct rlimit lim{0,0};assert(setrlimit(RLIMIT_MEMLOCK,&lim)==0);bool denied=false;try{auto t=binding.reserve(4096,ggml_cuda_workspace_kind::HostPhysical);luce::deepseek4::SharedImmutableArray<float>bad(values,1024,std::move(t),pool);}catch(const std::runtime_error&){denied=true;}assert(denied&&bank->snapshot().pending==0&&bank->snapshot().physical==0);_exit(0);}int status;assert(waitpid(child,&status,0)==child&&WIFEXITED(status)&&WEXITSTATUS(status)==0);
 assert(binding.set(nullptr));provider->context_destroyed();assert(bank->snapshot().used==0);
 std::cout<<"PASS actual immutable mmap/mlock/mprotect shared lifetime, one physical charge, last-owner actualfree, RLIMIT0 failclosed/refund\n";
}
