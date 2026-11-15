#include "deepseek4/adaptive_mixed_registry.h"
#include "deepseek4/expert_quantizer.h"
#include "ggml-quants.h"
#include <atomic>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <thread>
#include <source_location>
using Registry=luce::deepseek4::AdaptiveMixedRegistry;
using Storage=luce::common::PinnedExpertStorage;
using Budget=luce::common::PinnedExpertBudget;
static void ok(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
template<class F>void await(F f,const std::source_location where=std::source_location::current()){auto end=std::chrono::steady_clock::now()+std::chrono::seconds(30);while(!f()){if(std::chrono::steady_clock::now()>=end){std::fprintf(stderr,"timed out at %s:%u\n",where.file_name(),where.line());std::abort();}std::this_thread::sleep_for(std::chrono::milliseconds(2));}}
// Opt-in one-expert geometry probe: real source ownership, IQ1 encoding,
// publication and scratch retirement; no inference graph or model file.
static int full_geometry_preparation() {
    constexpr int D=5120,H=2304,E=1;
    const std::array<size_t,6> sizes{D*H/2,D*H/2,D*H/2,D*H/32,D*H/32,D*H/32};
    const size_t part=size_t(D)*H/256*sizeof(block_iq1_s);
    const auto payload=Storage::charged_size(std::array<size_t,3>{part,part,part});
    const auto peak=Storage::charged_size(sizes)+payload+Storage::charged_size(std::array<size_t,1>{part+luce::deepseek4::quantization::iq1_row_scratch_bytes(std::max(D,H))});
    hipStream_t stream;ok(hipStreamCreate(&stream));
    void *table=nullptr,*formats=nullptr,*baseline=nullptr;
    ok(hipMalloc(&table,6*E*8));ok(hipMalloc(&formats,E));ok(hipMalloc(&baseline,1));
    std::vector<uintptr_t> pointers(6*E);
    for(int p=0;p<3;++p)pointers[p]=uintptr_t(baseline);
    ok(hipMemcpy(table,pointers.data(),pointers.size()*8,hipMemcpyHostToDevice));
    ok(hipMemset(formats,16,E));
    std::atomic<int> loads=0;
    auto registry=Registry::create_pinned(D,H,E,peak,[&](int,int,Budget &budget) {
        ++loads;
        return Storage::allocate_and_fill(budget,sizes,[](size_t projection,void *out,size_t bytes) {
            auto *data=static_cast<uint8_t*>(out);
            for(size_t i=0;i<bytes;++i)data[i]=projection>=3?121:uint8_t(i*13+31*projection);
        });
    },0,false,false);
    registry->bind_layer(0,table,formats,pointers);
    auto tick=[&] {registry->before_graph(stream);registry->after_graph(stream);ok(hipStreamSynchronize(stream));};
    tick();
    const auto original=registry->incumbent_snapshot(0,0).version;
    const auto started=std::chrono::steady_clock::now();
    registry->request_demotion(0,0);
    const auto deadline=started+std::chrono::minutes(5);
    for(;;) {
        tick();
        uint8_t format=0;ok(hipMemcpy(&format,formats,1,hipMemcpyDeviceToHost));
        if(format==1)break;
        assert(std::chrono::steady_clock::now()<deadline);
        std::this_thread::sleep_for(std::chrono::milliseconds(2));
    }
    const auto state=registry->expert_rollback_info(0,0);
    assert(state.version!=original && loads==1);
    assert(registry->fast_stats().cached==0);
    assert(registry->candidate_budget().physical_bytes()==payload);
    std::printf("PASS full geometry IQ1 resident demotion dim=%d inter=%d loads=%d total_ms=%.3f resident_bytes=%zu transient_peak=%zu hidden_cache=0\n",
        D,H,loads.load(),std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count(),payload,peak);
    registry.reset();
    ok(hipFree(table));ok(hipFree(formats));ok(hipFree(baseline));ok(hipStreamDestroy(stream));
    return 0;
}

// Actual owner/worker routing for repeated pressure, recovery provenance and
// physical retirement. One encoded expert; no numerical GPU graph/model file.
static void pressure_backlog_regression() {
    constexpr int D=5120,H=2304,E=8;
    const std::array<size_t,6> sizes{D*H/2,D*H/2,D*H/2,D*H/32,D*H/32,D*H/32};
    const auto native=Storage::charged_size(sizes);
    const auto part=size_t(D)*H/256*sizeof(block_iq1_s);
    const auto low=Storage::charged_size(std::array<size_t,3>{part,part,part});
    const auto net=native-low;
    const auto peak=native+low+Storage::charged_size(std::array<size_t,1>{part+
        luce::deepseek4::quantization::iq1_row_scratch_bytes(D)});
    hipStream_t stream;ok(hipStreamCreate(&stream));
    void *table=nullptr,*formats=nullptr,*baseline=nullptr;
    ok(hipMalloc(&table,6*E*8));ok(hipMalloc(&formats,E));ok(hipMalloc(&baseline,1));
    std::vector<uintptr_t> pointers(6*E);
    for(int p=0;p<3;++p)for(int e=0;e<E;++e)pointers[p*E+e]=uintptr_t(baseline);
    ok(hipMemcpy(table,pointers.data(),pointers.size()*8,hipMemcpyHostToDevice));ok(hipMemset(formats,16,E));
    std::array<std::weak_ptr<Storage>,E> initial;std::atomic<bool> record_initial=true;
    auto owner=std::make_shared<Registry>(D,H,E,E*native+3*peak,[&](int,int expert,Budget &budget) {
        auto value=Storage::allocate_and_fill(budget,sizes,[](size_t p,void *out,size_t bytes) {
            std::memset(out,p<3?0x21:121,bytes);
        });
        if(record_initial.load())initial[expert]=value;
        return value;
    },0,false,true);
    owner->bind_layer(0,table,formats,pointers);
    auto tick=[&]{owner->before_graph(stream);owner->after_graph(stream);ok(hipStreamSynchronize(stream));};
    auto codec=[&](int expert){uint8_t value;ok(hipMemcpy(&value,static_cast<uint8_t*>(formats)+expert,1,hipMemcpyDeviceToHost));return value;};
    tick();
    for(int expert=0;expert<E;++expert) {owner->request_upgrade(0,expert);await([&]{tick();return codec(expert)==4;});}
    record_initial=false;
    auto old_proof=initial[0].lock();assert(old_proof);
    luce::common::LinuxPressureDecision pressure;pressure.reason=luce::common::PressureReason::moderate;
    pressure.pause_promotions=true;pressure.reserve_only=false;
    pressure.optional_headroom=0; // PSI-only pressure prescribes the policy's64MiB target.
    auto sample=luce::common::LinuxPressureProbe{}.sample();
    owner->notify_pressure(pressure,&sample);tick();
    const size_t target=64u<<20,first=(target+net-1)/net;
    assert(first<E && owner->stats().pressure_demotions==first);
    for(int poll=0;poll<100;++poll) {owner->notify_pressure(pressure,&sample);tick();assert(owner->stats().pressure_demotions==first);}
    owner->request_demotion(0,0); // Overlapping explicit work survives recovery.
    auto recovery=luce::common::LinuxPressureDecision{};recovery.pause_promotions=false;
    recovery.reason=luce::common::PressureReason::quiet;recovery.optional_headroom=3*peak;
    owner->notify_pressure(recovery,&sample);tick();
    assert(owner->stats().pressure_demotions==0);
    await([&]{tick();return codec(0)==1;});
    for(int expert=1;expert<E;++expert)assert(codec(expert)==4);
    assert(owner->candidate_budget().physical_bytes()>=E*native+low); // old proof still owns native0
    // Once publication removes the logical pending key, its not-yet-freed
    // physical receipt still pays part of the next identical pressure target.
    owner->notify_pressure(pressure,&sample);tick();
    const size_t with_receipt=(target-net+net-1)/net;
    assert(owner->stats().pressure_demotions==with_receipt && with_receipt<first);
    for(int poll=0;poll<100;++poll) {owner->notify_pressure(pressure,&sample);tick();assert(owner->stats().pressure_demotions==with_receipt);}
    owner->notify_pressure(recovery,&sample);tick();
    for(int expert=1;expert<E;++expert)assert(codec(expert)==4);
    old_proof.reset();
    await([&]{tick();return owner->candidate_budget().physical_bytes()==(E-1)*native+low;});
    assert(owner->fast_stats().queued==0 && owner->fast_stats().ready==0);
    owner.reset();ok(hipFree(table));ok(hipFree(formats));ok(hipFree(baseline));ok(hipStreamDestroy(stream));
}

// Freeze ordinary maintenance, then prepare the sole replacement needed by
// workspace control. A separate tiny catalog group supplies catalog health;
// this component exercises owned native retirement, without a numerical graph.
static void owner_control_reclaim_regression() {
    constexpr int D=256,H=256,E=36;
    const std::array<size_t,6> sizes{D*H/2,D*H/2,D*H/2,D*H/32,D*H/32,D*H/32};
    const auto native=Storage::charged_size(sizes);
    const auto part=size_t(D)*H/256*sizeof(block_iq1_s);
    const auto low=Storage::charged_size(std::array<size_t,3>{part,part,part});
    const auto scratch=Storage::charged_size(std::array<size_t,1>{part+
        luce::deepseek4::quantization::iq1_row_scratch_bytes(D)});
    hipStream_t stream;ok(hipStreamCreate(&stream));
    void *table=nullptr,*formats=nullptr,*baseline=nullptr;
    ok(hipMalloc(&table,6*E*8));ok(hipMalloc(&formats,E));ok(hipMalloc(&baseline,1));
    std::vector<uintptr_t> pointers(6*E);
    for(int p=0;p<3;++p)for(int e=0;e<E;++e)pointers[p*E+e]=uintptr_t(baseline);
    ok(hipMemcpy(table,pointers.data(),pointers.size()*8,hipMemcpyHostToDevice));ok(hipMemset(formats,16,E));
    std::weak_ptr<Storage> original;std::atomic<int> loads=0;
    auto owner=std::make_shared<Registry>(D,H,E,8*native,[&](int,int expert,Budget &budget) {
        ++loads;
        auto value=Storage::allocate_and_fill(budget,sizes,[](size_t p,void *out,size_t bytes){std::memset(out,p<3?0x21:121,bytes);});
        if(expert==0 && original.expired())original=value;
        return value;
    },0,false,true);
    owner->bind_layer(0,table,formats,pointers);
    auto catalog=luce::common::VmmBaselineCatalog::create_pinned(owner->owner_metadata_pool(),
        [](int,size_t)->std::shared_ptr<luce::common::VmmExpertArena::Group>{throw std::runtime_error("unexpected canonical load");});
    hipMemAllocationProp prop{};prop.type=hipMemAllocationTypePinned;
    prop.location.type=hipMemLocationTypeDevice;prop.location.id=0;
    size_t granule=0;ok(hipMemGetAllocationGranularity(&granule,&prop,hipMemAllocationGranularityMinimum));
    auto arena=std::make_shared<luce::common::VmmExpertArena>(0,1,1,std::array<size_t,3>{granule,granule,granule},true,owner->owner_metadata_pool());
    Budget baseline_budget(arena->group_bytes());
    catalog->adopt(99,0,arena->load(baseline_budget,0,[](size_t,void *out,size_t bytes){ok(hipMemset(out,0,bytes));}));
    catalog->start();owner->bind_baseline_catalog(catalog,E);
    owner->configure_cold_transition_reservation(native+2*low+scratch);
    auto quiet=luce::common::LinuxPressureDecision{};quiet.pause_promotions=false;
    quiet.reason=luce::common::PressureReason::quiet;quiet.optional_headroom=8*native;
    auto quiet_sample=luce::common::LinuxPressureProbe{}.sample();owner->notify_pressure(quiet,&quiet_sample);
    auto tick=[&]{owner->before_graph(stream);owner->after_graph(stream);ok(hipStreamSynchronize(stream));};
    auto codec=[&](int e){uint8_t v;ok(hipMemcpy(&v,static_cast<uint8_t*>(formats)+e,1,hipMemcpyDeviceToHost));return v;};
    tick();
    for(int e=0;e<2;++e){owner->request_upgrade(0,e);await([&]{tick();return codec(e)==4;});}
    auto proof=original.lock();assert(proof);
    // Fill both prepaid outputs with unrelated unpublished cold work, then
    // saturate the hint FIFO. Neither resource may block the control key.
    for(int e=2;e<34;++e)owner->request_demotion(0,e);
    tick(); //32 real cold intents;2 READY leave30 queued.
    await([&]{return owner->fast_stats().ready==2;});
    for(int e=34;e<E;++e)assert(owner->request_fast_expert(0,e));
    assert(owner->fast_stats().queued==32);
    // An unallocated bank creates real admission demand without allocating RAM.
    const auto sample=luce::common::LinuxPressureProbe{}.sample();
    owner->bind_mandatory_workspace(luce::common::MandatoryWorkspaceBank::create_pinned(owner->owner_metadata_pool(),std::min(sample.available,sample.cgroup_headroom)));
    owner->begin_optional_owner_control_transition(0);
    assert(owner->mtp_transition_quiescent());
    assert(!owner->request_fast_expert(0,1)); // No unrelated profile/cache work.
    assert(owner->prepare_workspace_materialization()==Registry::WorkspaceMaterialization::owner_draining);
    await([&]{
        if(owner->mtp_transition_quiescent())(void)owner->prepare_workspace_materialization();
        ok(hipStreamSynchronize(stream));return codec(0)==1;
    });
    assert(codec(1)==4 && loads==5 && owner->fast_stats().cached==0);
    assert(owner->candidate_budget().physical_bytes()==2*native); // retained reader
    proof.reset();
    await([&]{if(owner->mtp_transition_quiescent())(void)owner->prepare_workspace_materialization();
        return owner->candidate_budget().physical_bytes()<=native;});
    await([&]{return owner->mtp_transition_quiescent();});
    owner->finish_optional_owner_control_transition();
    owner.reset();catalog.reset();ok(hipFree(table));ok(hipFree(formats));ok(hipFree(baseline));ok(hipStreamDestroy(stream));
}

int main() {
    if(std::getenv("DS41_FAST_WORKER_OWNER_CONTROL_ONLY")){owner_control_reclaim_regression();return 0;}
    if(std::getenv("DS41_FAST_WORKER_FULL_GEOMETRY"))return full_geometry_preparation();
    constexpr int D=256,H=256,E=4;
    const std::array<size_t,6> source_sizes{D*H/2,D*H/2,D*H/2,D*H/32,D*H/32,D*H/32};
    const size_t part=D*H/256*sizeof(block_iq1_s);
    const size_t packed_charge=Storage::charged_size(std::array<size_t,3>{part,part,part});
    hipStream_t stream;ok(hipStreamCreate(&stream));
    void *table=nullptr,*formats=nullptr,*baseline=nullptr,*commit_journal=nullptr;
    ok(hipMalloc(&table,6*E*8));ok(hipMalloc(&formats,E));ok(hipMalloc(&baseline,1));
    std::vector<uintptr_t> pointers(6*E);
    for(int p=0;p<3;++p)for(int e=0;e<E;++e)pointers[p*E+e]=uintptr_t(baseline);
    ok(hipMemcpy(table,pointers.data(),pointers.size()*8,hipMemcpyHostToDevice));ok(hipMemset(formats,16,E));
    std::atomic<bool>entered{false},allow{false};std::atomic<int>loads{0};std::thread::id source_thread;
    {
        auto registry_owner=std::make_shared<Registry>(D,H,E,Storage::charged_size(source_sizes)+packed_charge+
            Storage::charged_size(std::array<size_t,1>{part+luce::deepseek4::quantization::iq1_row_scratch_bytes(std::max(D,H))}),[&](int,int,Budget &budget) {
            source_thread=std::this_thread::get_id();++loads;entered=true;
            while(!allow.load())std::this_thread::sleep_for(std::chrono::milliseconds(1));
            return Storage::allocate_and_fill(budget,source_sizes,[](size_t p,void *out,size_t bytes) {
                std::memset(out,p<3?0x21:121,bytes);
            });
        },0,false,true);
        auto &registry=*registry_owner;
        registry.bind_layer(0,table,formats,pointers);
        const size_t journal_words=2*E+sizeof(ds41_sample_tail)/8;
        ok(hipMalloc(&commit_journal,journal_words*8));
        ok(hipMemset(commit_journal,0,journal_words*8));
        registry.bind_journal(commit_journal,1,true);registry.initialize_paged_journal();

        const auto original_version=registry.incumbent_snapshot(0,0).version;
        auto tick=[&] {registry.before_graph(stream);registry.after_graph(stream);ok(hipStreamSynchronize(stream));};
        auto codec=[&](int bank,int e) {
            const auto view=registry.profile_descriptor_view(0);uint8_t value;
            ok(hipMemcpy(&value,static_cast<const uint8_t*>(view.formats)+bank*E+e,1,hipMemcpyDeviceToHost));return value;
        };
        const auto queued=std::chrono::steady_clock::now();assert(registry.request_fast_expert(0,0));
        assert(std::chrono::steady_clock::now()-queued<std::chrono::milliseconds(50));
        assert(!registry.request_fast_expert(0,0));
        assert(registry.maintenance_snapshot().owner.fast.hints==registry.fast_stats().hints);
        await([&]{return entered.load();});assert(source_thread!=std::this_thread::get_id());
        const auto inference=std::chrono::steady_clock::now();for(int i=0;i<10;++i)tick();
        assert(std::chrono::steady_clock::now()-inference<std::chrono::seconds(1));
        assert(codec(0,0)==16&&codec(1,0)==16&&codec(2,0)==16); // no source wait
        // Sampling/in-flight preparation alone must preserve warm graphs.
        assert(!registry.idle_graph_retirement_needed());
        allow=true;
        await([&]{return registry.fast_stats().ready==1;});
        assert(registry.idle_graph_retirement_needed());
        await([&]{tick();return registry.fast_stats().published==1;});
        assert(loads==1&&codec(1,0)==1&&codec(0,0)==16&&codec(2,0)==16);
        assert(registry.incumbent_snapshot(0,0).version==original_version);
        assert(registry.stats().published==0&&registry.stats().loaded_bytes==0);
        assert(registry.fast_stats().cached_bytes==packed_charge);
        // Packed output is exactly the existing ggml encoder of official FP4
        // decoded rows; no integer reinterpretation or conversion through IQ2.
        std::vector<uint8_t> weights(D*H/2,0x21),scales(D*H/32,121);
        luce::deepseek4::quantization::NativeProjection native{H,D,weights,scales};
        std::vector<float> dense(D*H),row(D),importance(D,1.f);
        for(int r=0;r<H;++r){native.decode_row(r,row);std::copy(row.begin(),row.end(),dense.begin()+r*D);}
        std::vector<uint8_t> expected(part),actual(part);
        assert(ggml_quantize_chunk(GGML_TYPE_IQ1_S,dense.data(),expected.data(),0,H,D,importance.data())==part);
        const auto view=registry.profile_descriptor_view(0);std::vector<uint64_t> banks(18*E);
        ok(hipMemcpy(banks.data(),view.pointers,banks.size()*8,hipMemcpyDeviceToHost));
        for(int p=0;p<3;++p){ok(hipMemcpy(actual.data(),reinterpret_cast<void*>(banks[p*3*E+E]),part,hipMemcpyDeviceToHost));assert(actual==expected);}
        // A new stream's expert displaces the cold IQ1 version, without
        // demanding extra memory or blocking inference on its preparation.
        assert(registry.request_fast_expert(0,1));
        await([&]{tick();return registry.fast_stats().published==2;});
        assert(loads==2&&codec(1,0)==16&&codec(1,1)==1);
        assert(registry.fast_stats().cached==1&&registry.stats().published==0);
        // Full-model upgrades keep their independent bank and statistics.
        registry.request_upgrade(0,1);
        await([&]{tick();return codec(0,1)==4;});
        assert(codec(1,1)==1&&codec(2,1)==4&&registry.fast_stats().published==2);
        registry.maintenance_state()->foreground=1;
        auto snapshot=registry.profiled_prefill_layer_snapshot(0,stream);
        auto lease=std::move(snapshot.lease);assert(lease);
        const auto retained_bytes=packed_charge+Storage::charged_size(source_sizes);
        assert(registry.candidate_budget().physical_bytes()==retained_bytes);
        registry.maintenance_state()->foreground=0;
        auto pressure=luce::common::LinuxPressureDecision{};
        pressure.pause_promotions=true;pressure.severe=true;pressure.reclaim_bytes=1u<<20;
        pressure.reason=luce::common::PressureReason::severe;pressure.optional_headroom=0;
        registry.notify_pressure(pressure);
        await([&]{tick();return codec(1,1)==1&&codec(0,1)==1&&codec(2,1)==1;});
        assert(registry.fast_stats().cached==0&&registry.ready_fast_expert_owner(0,1));
        await([&]{tick();return registry.candidate_budget().physical_bytes()==retained_bytes;});
        // The resident IQ1 adopts the existing allocation; the old snapshot still
        // retains native ownership until its lease drains.
        assert(lease);lease.reset();
        await([&]{tick();return registry.candidate_budget().physical_bytes()==packed_charge;});
        assert(registry.fast_stats().evicted==1&&registry.fast_stats().failures==0);
        assert(registry.request_fast_expert(0,1)); // The resident floor already satisfies this hint.
        // Pressure arriving during source I/O cancels publication. The owner
        // keeps using its resident fallback while the worker unwinds privately.
        auto recovery=luce::common::LinuxPressureDecision{};
        recovery.pause_promotions=false;
        recovery.reason=luce::common::PressureReason::quiet;
        recovery.optional_headroom=1u<<20;
        registry.notify_pressure(recovery);tick();
        entered=false;allow=false;
        const auto before_cancel=registry.fast_stats();
        await([&]{return registry.request_fast_expert(0,0);});
        await([&]{return entered.load();});
        registry.notify_pressure(pressure);tick();
        assert(codec(1,0)==16);
        allow=true;
        await([&]{tick();return registry.fast_stats().deferrals>before_cancel.deferrals &&
            registry.candidate_budget().physical_bytes()==packed_charge;});
        assert(registry.fast_stats().published==before_cancel.published && codec(1,0)==16);
        // Registry commit bookkeeping must also exclude fast chunks. The
        // separate journal fixture tests the real GPU validation/merge; this
        // callback isolates the registry's cadence and rejected-commit state.
        registry.maintenance_state()->foreground=1;
        const auto full_steps=registry.stats().steps;
        for(auto profile:{luce::common::ServingProfile::fast_1bit,luce::common::ServingProfile::fast_2bit}) {
            assert(!registry.commit_prefill_chunk(stream,6,[](auto...){return false;},profile));
            assert(registry.stats().steps==full_steps);
            assert(registry.commit_prefill_chunk(stream,6,[](auto...){return true;},profile));
            assert(registry.stats().steps==full_steps);
        }
        assert(registry.commit_prefill_chunk(stream,6,[](auto...){return true;}));
        assert(registry.stats().steps==full_steps+6);
        ok(hipStreamSynchronize(stream));registry.maintenance_state()->foreground=0;
        const auto metrics=registry.stats().fast;
        const auto fast=registry.fast_stats();
        assert(metrics.hints==fast.hints && metrics.published==fast.published &&
               metrics.cached==fast.cached && metrics.cached_bytes==fast.cached_bytes);
        registry.shutdown_maintenance();
    }
    // Resident native versions stay usable while IQ1 preparation is deferred;
    // only actual extra admission can start an asynchronous lower tier.
    {
        auto owner=std::make_shared<Registry>(D,H,E,
            E*Storage::charged_size(source_sizes),
            [&](int,int,Budget &budget) {
                return Storage::allocate_and_fill(budget,source_sizes,[](size_t p,void *out,size_t bytes) {
                    std::memset(out,p<3?0x21:121,bytes);
                });
            },0,false,true);
        auto &registry=*owner;
        ok(hipMemset(formats,16,E));
        ok(hipMemcpy(table,pointers.data(),pointers.size()*8,hipMemcpyHostToDevice));
        registry.bind_layer(0,table,formats,pointers);
        auto tick=[&]{registry.before_graph(stream);registry.after_graph(stream);ok(hipStreamSynchronize(stream));};
        auto codec=[&](int bank,int expert) {
            const auto view=registry.profile_descriptor_view(0);uint8_t value;
            ok(hipMemcpy(&value,static_cast<const uint8_t*>(view.formats)+bank*E+expert,1,hipMemcpyDeviceToHost));
            return value;
        };
        tick();
        for(int expert=0;expert<E;++expert) {
            registry.request_upgrade(0,expert);
            await([&]{tick();return codec(0,expert)==4;});
        }
        auto reserve_only=luce::common::LinuxPressureDecision{};
        reserve_only.pause_promotions=true;reserve_only.reserve_only=true;
        reserve_only.reason=luce::common::PressureReason::moderate;
        reserve_only.optional_headroom=0;
        auto sample=luce::common::LinuxPressureProbe{}.sample();
        registry.notify_pressure(reserve_only,&sample);tick();
        const auto footprint=registry.candidate_budget().physical_bytes();
        const auto published=registry.stats().published;
        const auto loaded=registry.stats().loaded_bytes;
        assert(registry.fast_stats().cached==0);
        assert(registry.request_fast_expert(0,1));
        // With no preparation room, an intent cannot restore a freed IQ2
        // fallback or treat its promised retirement as allocation credit.
        for(int i=0;i<32;++i) {
            sample=luce::common::LinuxPressureProbe{}.sample();
            registry.notify_pressure(reserve_only,&sample);tick();
            assert(registry.candidate_budget().physical_bytes()==footprint);
            for(int expert=0;expert<E;++expert)assert(codec(0,expert)==4);
        }
        auto recovery=luce::common::LinuxPressureDecision{};
        recovery.pause_promotions=false;
        recovery.reason=luce::common::PressureReason::quiet;
        recovery.optional_headroom=Storage::charged_size(source_sizes)+
            2*packed_charge+Storage::charged_size(std::array<size_t,1>{part+luce::deepseek4::quantization::iq1_row_scratch_bytes(std::max(D,H))});
        registry.notify_pressure(recovery);tick();
        // Pressure may cancel optional profile hints; renew demand after recovery.
        registry.request_demotion(0,0);
        await([&]{registry.request_fast_expert(0,1);tick();return codec(0,0)==1 && codec(1,1)==1;});
        for(int expert=0;expert<E;++expert)assert(codec(0,expert)==1 || codec(0,expert)==4);
        assert(codec(2,0)==1 && codec(2,1)==4);
        assert(registry.stats().published==published && registry.stats().loaded_bytes==loaded);
        assert(registry.fast_stats().failures==0);
        assert(registry.ready_fast_expert_owner(0,0));
        registry.shutdown_maintenance();
    }
    // A native decision can win while cold source preparation is in flight.
    // Cancelled cold work must not reappear later as a hidden fast cache.
    {
        std::atomic<int> loads=0;std::atomic<bool> entered=false,release=false;
        const auto peak=Storage::charged_size(source_sizes)+packed_charge+
            Storage::charged_size(std::array<size_t,1>{part+luce::deepseek4::quantization::iq1_row_scratch_bytes(D)});
        auto owner=std::make_shared<Registry>(D,H,E,peak,[&](int,int,Budget &budget) {
            const int load=++loads;
            if(load==1) {entered=true;while(!release.load())std::this_thread::sleep_for(std::chrono::milliseconds(1));}
            return Storage::allocate_and_fill(budget,source_sizes,[](size_t p,void *out,size_t bytes) {
                std::memset(out,p<3?0x21:121,bytes);
            });
        },0,false,true);
        ok(hipMemset(formats,16,E));ok(hipMemcpy(table,pointers.data(),pointers.size()*8,hipMemcpyHostToDevice));
        owner->bind_layer(0,table,formats,pointers);
        auto tick=[&]{owner->before_graph(stream);owner->after_graph(stream);ok(hipStreamSynchronize(stream));};
        tick();owner->request_demotion(0,0);tick();
        await([&]{return entered.load();});
        owner->request_upgrade(0,0);tick();release=true;
        await([&]{tick();uint8_t value=0;ok(hipMemcpy(&value,formats,1,hipMemcpyDeviceToHost));return value==4;});
        await([&]{tick();return owner->candidate_budget().physical_bytes()==Storage::charged_size(source_sizes);});
        for(int i=0;i<16;++i)tick();
        assert(loads==2 && owner->fast_stats().cached==0 && owner->fast_stats().cached_bytes==0);
        assert(owner->fast_stats().ready==0 && !owner->ready_fast_expert_owner(0,0));
    }
    ok(hipFree(commit_journal));ok(hipFree(table));ok(hipFree(formats));ok(hipFree(baseline));ok(hipStreamDestroy(stream));
    owner_control_reclaim_regression();
    pressure_backlog_regression();
    std::puts("PASS repeated-pressure/recovery/retirement and asynchronous IQ1 preparation, exact codec bytes, independent full bank, pressure demotion and lease-safe retirement");
}
