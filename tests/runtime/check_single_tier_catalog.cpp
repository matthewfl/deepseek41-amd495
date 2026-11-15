// Actual registry/device descriptor publication and catalog physical ownership.
// No model, checkpoint, synthetic numerical graph, or text generation.
#include "deepseek4/adaptive_mixed_registry.h"
#include "deepseek4/expert_foreground_activity.h"
#include "deepseek4/expert_quantizer_policy.h"
#include "ggml-quants.h"
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
using namespace luce::common;
using Registry=luce::deepseek4::AdaptiveMixedRegistry;
using Storage=PinnedExpertStorage;
static void ok(hipError_t result){if(result!=hipSuccess)throw std::runtime_error(hipGetErrorString(result));}
template<class F>static void await(F ready){
    const auto end=std::chrono::steady_clock::now()+std::chrono::seconds(30);
    while(!ready()){
        if(std::chrono::steady_clock::now()>=end)throw std::runtime_error("single-tier catalog fixture timed out");
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
}
int main(){
    constexpr int D=256,H=256,E=2;
    ok(hipSetDevice(0));
    hipStream_t stream=nullptr;uint64_t *table=nullptr;uint8_t *formats=nullptr;
    ok(hipStreamCreate(&stream));ok(hipMalloc(&table,6*E*sizeof(uint64_t)));ok(hipMalloc(&formats,E));
    const std::array<size_t,6> native_sizes{D*H/2,D*H/2,D*H/2,D*H/32,D*H/32,D*H/32};
    const size_t iq1_part=D*H/256*sizeof(block_iq1_s);
    const size_t iq1_bytes=Storage::charged_size(std::array<size_t,3>{iq1_part,iq1_part,iq1_part});
    const size_t native_bytes=Storage::charged_size(native_sizes);
    const auto foreground_thread=std::this_thread::get_id();
    std::atomic<int> source_loads{0},canonical_reloads{0};std::mutex source_mutex;
    std::array<std::weak_ptr<Storage>,E> last_source;
    auto registry=std::make_shared<Registry>(D,H,E,0,
        [&](int,int expert,PinnedExpertBudget &budget){
            assert(std::this_thread::get_id()!=foreground_thread);++source_loads;
            auto result=Storage::allocate_and_fill(budget,native_sizes,
                [](size_t part,void *out,size_t bytes){std::memset(out,part<3?0x21:121,bytes);});
            {std::lock_guard<std::mutex> lock(source_mutex);last_source.at(size_t(expert))=result;}
            return result;
        },0,false,true);
    auto pool=registry->owner_metadata_pool();
    hipMemAllocationProp properties{};properties.type=hipMemAllocationTypePinned;
    properties.location.type=hipMemLocationTypeDevice;properties.location.id=0;
    size_t granule=0;ok(hipMemGetAllocationGranularity(&granule,&properties,hipMemAllocationGranularityMinimum));assert(granule);
    std::array<size_t,3> strides{D*H*66/256,D*H*66/256,D*H*84/256};
    for(auto &bytes:strides)bytes=((bytes+granule-1)/granule)*granule;
    auto arena=std::make_shared<VmmExpertArena>(0,E,E,strides,true,pool);
    auto original_budget=std::make_shared<PinnedExpertBudget>(arena->group_bytes());
    auto original_load=[arena,original_budget](int,size_t group){
        ok(hipSetDevice(0));return arena->load(*original_budget,group,
            [](size_t part,void *out,size_t bytes){ok(hipMemset(out,int(0x31+part),bytes));});
    };
    auto catalog=VmmBaselineCatalog::create_pinned(pool,[&](int layer,size_t group){
        ++canonical_reloads;return original_load(layer,group);
    });
    auto original=original_load(0,0);std::weak_ptr<VmmExpertArena::Group> original_weak=original;
    catalog->adopt(0,0,std::move(original));catalog->start();
    std::vector<uintptr_t> baseline(6*E);
    for(size_t part=0;part<3;++part)for(size_t expert=0;expert<E;++expert)
        baseline[part*E+expert]=reinterpret_cast<uintptr_t>(arena->projection_base(part))+expert*strides[part];
    ok(hipMemcpy(table,baseline.data(),baseline.size()*sizeof(uintptr_t),hipMemcpyHostToDevice));ok(hipMemset(formats,16,E));
    registry->bind_layer(0,table,formats,baseline);registry->bind_baseline_catalog(catalog,E);
    const auto transition=cold_pair_transition_reserve(native_bytes,iq1_bytes,
        Storage::charged_size(std::array<size_t,1>{iq1_part+
            luce::deepseek4::quantization::iq1_row_scratch_bytes(std::max(D,H))}));
    registry->configure_cold_transition_reservation(transition);
    // Zero ordinary payload headroom: only the startup-admitted overlap quota
    // can bootstrap the original pair. Host telemetry is always a real sample.
    LinuxPressureDecision decision;decision.pause_promotions=true;
    decision.reserve_only=true;decision.reason=PressureReason::moderate;
    decision.optional_headroom=0;
    auto notify=[&]{auto sample=LinuxPressureProbe{}.sample();registry->notify_pressure(decision,&sample);};
    notify();
    {
        luce::deepseek4::maintenance::ForegroundActivity foreground(registry->maintenance_state(),[]{});
        auto tick=[&]{notify();registry->before_graph(stream);registry->after_graph(stream);ok(hipStreamSynchronize(stream));};
        tick();
        auto readable=[&](uint8_t first,uint8_t second){
            auto lease=registry->active_prefill_layer_snapshot(0,stream);
            std::array<uint64_t,6*E> pointers{};std::array<uint8_t,E> codec{};
            ok(hipMemcpyAsync(pointers.data(),table,sizeof(pointers),hipMemcpyDeviceToHost,stream));
            ok(hipMemcpyAsync(codec.data(),formats,sizeof(codec),hipMemcpyDeviceToHost,stream));ok(hipStreamSynchronize(stream));
            assert(codec[0]==first&&codec[1]==second);
            for(size_t expert=0;expert<E;++expert)for(size_t part=0;part<(codec[expert]==4?6u:3u);++part){
                uint8_t value=0;assert(pointers[part*E+expert]);
                ok(hipMemcpyAsync(&value,reinterpret_cast<const void*>(pointers[part*E+expert]),1,hipMemcpyDeviceToHost,stream));
                ok(hipStreamSynchronize(stream));
            }
        };
        readable(16,16);
        std::shared_ptr<const Registry::ResidentGraphLease> old_invocation;
        await([&]{old_invocation=registry->try_resident_graph_lease(stream);return bool(old_invocation);});
        assert(old_invocation->baseline->groups.size()==1);
        registry->request_demotion(0,0);
        await([&]{tick();uint8_t codec=0;ok(hipMemcpy(&codec,formats,1,hipMemcpyDeviceToHost));return codec==1;});
        readable(1,16);assert(catalog->poll_status().covered_groups==0&&!original_weak.expired());
        registry->request_demotion(0,1);
        await([&]{tick();return catalog->poll_status().covered_groups==1;});
        readable(1,1);assert(!original_weak.expired()&&original_budget->stats()[0]==arena->group_bytes());
        std::shared_ptr<const Registry::ResidentGraphLease> low_invocation;
        await([&]{low_invocation=registry->try_resident_graph_lease(stream);return bool(low_invocation);});
        assert(low_invocation->baseline->groups.empty()&&low_invocation->baseline->replacements.size()==1);
        old_invocation.reset();
        await([&]{tick();return original_weak.expired()&&catalog->poll_status().resident_bytes==0;});
        assert(original_budget->stats()[0]==0&&canonical_reloads==0&&!catalog->has_missing_groups());
        bool original_reload_denied=false;
        try{(void)original_load(0,0);}catch(const std::runtime_error &){original_reload_denied=true;}
        assert(original_reload_denied && original_budget->stats()[0]==0 && arena->healthy());
        await([&]{tick();return registry->candidate_budget().physical_bytes()==0;});
        const auto low_stats=registry->stats();
        assert(low_stats.resident_owned_bytes==2*iq1_bytes&&low_stats.native_resident_bytes==0);
        assert(low_stats.transition_pool.physical_bytes==transition);
        assert(low_stats.transition_pool.leased_output_bytes==2*iq1_bytes);
        // Ordinary native upgrades resume only after an explicit quiet sample.
        decision.pause_promotions=false;decision.reserve_only=false;
        decision.reason=PressureReason::quiet;decision.optional_headroom=8u<<20;
        notify();tick();
        auto low_coverage=catalog->acquire_coverage_groups({{0,0}});
        std::weak_ptr<const void> low_weak=low_coverage[0];
        registry->request_upgrade(0,0);
        await([&]{tick();uint8_t codec=0;ok(hipMemcpy(&codec,formats,1,hipMemcpyDeviceToHost));return codec==4;});
        readable(4,1);
        std::weak_ptr<Storage> native;
        {std::lock_guard<std::mutex> lock(source_mutex);native=last_source[0];}
        assert(!native.expired());
        low_invocation.reset();low_coverage.clear();
        await([&]{tick();return low_weak.expired()&&registry->candidate_budget().physical_bytes()==native_bytes;});
        const auto native_stats=registry->stats();
        assert(native_stats.resident_owned_bytes==native_bytes+iq1_bytes);
        assert(native_stats.native_resident_bytes==native_bytes);
        // A second async cold transition creates the current IQ1, then both
        // the old native and its replaced low-tier token leave steady residency.
        registry->request_demotion(0,0);
        await([&]{tick();uint8_t codec=0;ok(hipMemcpy(&codec,formats,1,hipMemcpyDeviceToHost));return codec==1;});
        readable(1,1);
        await([&]{tick();return native.expired()&&registry->candidate_budget().physical_bytes()==0;});
        assert(canonical_reloads==0&&catalog->ready()&&catalog->poll_status().resident_bytes==0);
        assert(source_loads>=4);
    }
    registry.reset();catalog->shutdown();
    ok(hipFree(table));ok(hipFree(formats));ok(hipStreamDestroy(stream));
    std::puts("PASS zero-headroom reserved bootstrap, single resident IQ2->IQ1->FP4->IQ1, whole-group coverage, invocation-safe physical retirement, readable device descriptors and zero canonical reloads");
}
