// The old overlay receipt assumed an unchanged permanent IQ2 fallback. A
// single-resident registry rejects that policy before loading or publication;
// asynchronous tier replacement is covered by compact/fast-worker fixtures.
// Standalone receipt accounting tests remain independent of this integration.
#include "deepseek4/adaptive_mixed_registry.h"
#include <cassert>
#include <cstdio>
#include <cstring>
using Registry=luce::deepseek4::AdaptiveMixedRegistry;
using Storage=luce::common::PinnedExpertStorage;
using Budget=luce::common::PinnedExpertBudget;
static void ok(hipError_t error) {
    if(error!=hipSuccess)throw std::runtime_error(hipGetErrorString(error));
}
int main() {
    setenv("LUCE_DS41_RESERVE_NATIVE_REPLACEMENT","1",1);
    hipStream_t stream=nullptr;ok(hipStreamCreate(&stream));
    void *table=nullptr,*formats=nullptr,*baseline=nullptr;
    ok(hipMalloc(&table,12*sizeof(uint64_t)));ok(hipMalloc(&formats,2));
    ok(hipMalloc(&baseline,1));
    std::vector<uintptr_t> pointers(12);
    for(int projection=0;projection<3;++projection)
        for(int expert=0;expert<2;++expert)pointers[projection*2+expert]=uintptr_t(baseline);
    ok(hipMemcpy(table,pointers.data(),pointers.size()*sizeof(uintptr_t),hipMemcpyHostToDevice));
    ok(hipMemset(formats,16,2));
    int loads=0;
    {
        auto registry=Registry::create_pinned(256,256,2,1u<<20,[&](int,int,Budget &)->std::shared_ptr<Storage> {
            ++loads;throw std::logic_error("obsolete policy must not load a payload");
        },0,false,true);
        registry->bind_layer(0,table,formats,pointers);
        const auto original=registry->incumbent_snapshot(0,0).version;
        luce::common::LinuxPressureDecision reserve;
        reserve.pause_promotions=true;reserve.reserve_only=true;
        reserve.reason=luce::common::PressureReason::moderate;
        registry->notify_pressure(reserve);
        bool rejected=false;
        try {registry->before_graph(stream);}
        catch(const std::logic_error &error) {
            rejected=std::strstr(error.what(),"incompatible with single-resident expert tiers")!=nullptr;
        }
        assert(rejected && loads==0 && registry->candidate_budget().physical_bytes()==0);
        assert(registry->incumbent_snapshot(0,0).version==original);
        uint8_t codecs[2]{};ok(hipMemcpy(codecs,formats,2,hipMemcpyDeviceToHost));
        assert(codecs[0]==16 && codecs[1]==16);
    }
    ok(hipFree(table));ok(hipFree(formats));ok(hipFree(baseline));ok(hipStreamDestroy(stream));
    unsetenv("LUCE_DS41_RESERVE_NATIVE_REPLACEMENT");
    std::puts("PASS obsolete native overlay replacement rejected before source loading or resident publication");
}
