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
    // Exercise the production ordinary-allocation observer, not a simulated
    // accounting callback. An external proof delays the actual-free watermark.
    {
        PinnedExpertBudget budget(1u<<20);
        bool guarded=false,expect_failure_cleanup=false;
        budget.set_before_allocation([&] {
            assert(!guarded);guarded=true;
            auto guard=std::shared_ptr<void>(new int(0),[&](void *p) {
                if(expect_failure_cleanup)assert(budget.physical_bytes()==0);
                guarded=false;delete static_cast<int*>(p);
            });
            return PinnedExpertBudget::AllocationAdmission{std::move(guard),1u<<20};
        });
        auto value=S::allocate_and_fill(budget,output_sizes,[&](size_t,void*p,size_t n){
            assert(guarded);std::memset(p,0x51,n);
        });
        assert(!guarded&&budget.successfully_freed_bytes()==0);
        auto old_proof=value;value.reset();
        assert(budget.successfully_freed_bytes()==0&&budget.physical_bytes()==out);
        old_proof.reset();
        assert(budget.successfully_freed_bytes()==out&&budget.physical_bytes()==0);
        expect_failure_cleanup=true;bool failed=false;
        try {
            S::allocate_and_fill(budget,output_sizes,[&](size_t,void*,size_t){
                assert(guarded);throw std::runtime_error("intentional fill failure");
            });
        } catch(const std::runtime_error&) {failed=true;}
        assert(failed&&!guarded&&budget.physical_bytes()==0&&budget.successfully_freed_bytes()==2*out);
        expect_failure_cleanup=false;
        const auto allocations=PinnedExpertTiming::allocations.load();
        budget.set_before_allocation([&] {
            // A monitor raising the mutable limit cannot override the immutable
            // cap carried by this particular serialized admission.
            budget.set_limit(1u<<20);
            return PinnedExpertBudget::AllocationAdmission{{},0};
        });
        bool denied=false,filled=false;
        try {S::allocate_and_fill(budget,output_sizes,[&](size_t,void*,size_t){filled=true;});}
        catch(const PinnedExpertBudget::CapacityDeferred&) {denied=true;}
        assert(denied&&!filled&&budget.stats()[0]==0&&budget.physical_bytes()==0);
        assert(PinnedExpertTiming::allocations.load()==allocations&&budget.successfully_freed_bytes()==2*out);
    }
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
