// Actual HIP storage aliases over physically prefunded cold-only backing.
#include "pinned_expert_storage.h"
#include <cassert>
#include <chrono>
#include <cstring>
#include <thread>
using namespace luce::common;
int main(){
    if(hipSetDevice(0)!=hipSuccess)return 1;
    using S=PinnedExpertStorage;
    const std::array<size_t,6> source_sizes{1024,1024,1024,1024,1024,1024};
    const std::array<size_t,1> scratch_sizes{4096};
    const std::array<size_t,3> output_sizes{512,512,512};
    const auto src=S::charged_size(source_sizes),scratch=S::charged_size(scratch_sizes),out=S::charged_size(output_sizes);
    auto pool=PinnedTransitionPool::create({src,scratch,out,16},0);
    const auto initial=pool->physical_bytes();assert(initial==src+scratch+2*out);
    PinnedExpertBudget ordinary(0);
    auto prepare=[&]{
        auto cold=ordinary.with_transition_pool(pool);
        auto source=S::allocate_and_fill(cold,source_sizes,[](size_t,void*p,size_t n){std::memset(p,0x21,n);});
        auto temp=S::allocate_and_fill(cold,scratch_sizes,[](size_t,void*p,size_t n){std::memset(p,0x31,n);});
        auto output=S::allocate_and_fill(cold,output_sizes,[](size_t,void*p,size_t n){std::memset(p,0x41,n);});
        assert(source->transition_pool_backed()&&temp->transition_pool_backed()&&output->transition_pool_backed());
        unsigned char value=0;assert(hipMemcpy(&value,output->projection(0),1,hipMemcpyDeviceToHost)==hipSuccess&&value==0x41);
        assert(ordinary.stats()[0]==0&&ordinary.physical_bytes()==0);
        return output;
    };
    auto first=prepare();auto proof=first;auto second=prepare();
    assert(pool->free_outputs()==0&&!pool->replenish_consumed_outputs());
    first.reset();assert(pool->free_outputs()==0); // invocation proof still owns the slot
    pool->credit_reclaimed(2*out);assert(pool->replenish_consumed_outputs());
    assert(pool->physical_bytes()==initial+2*out);
    proof.reset();second.reset();
    auto end=std::chrono::steady_clock::now()+std::chrono::seconds(5);
    while(pool->physical_bytes()!=initial&&std::chrono::steady_clock::now()<end)std::this_thread::sleep_for(std::chrono::milliseconds(1));
    assert(pool->physical_bytes()==initial&&pool->free_outputs()==2);
    auto held=prepare();std::weak_ptr<PinnedTransitionPool> weak=pool;pool.reset();assert(!weak.expired());
    held.reset();assert(weak.expired());
}
