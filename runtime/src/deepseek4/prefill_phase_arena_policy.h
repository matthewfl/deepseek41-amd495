#pragma once
#include <algorithm>
#include <cstddef>
#include <stdexcept>
#include <string>
#include <cstdlib>
#include <cstring>
namespace luce::common {
// Bounded cache key plus one transient key. Requests outside the cache bound
// are still preflighted, but never cached. Included explicitly in host floor.
inline constexpr size_t prefill_phase_key_limit = size_t(2)<<20;
inline constexpr size_t prefill_phase_preflight_host_bytes = 2*(prefill_phase_key_limit+4096);
inline bool prefill_canonical_phase_policy() {
    for(const char *key:{"LUCE_DS41_PREFILL_SHARED_ARENA","LUCE_DS41_HC_POST_INPLACE",
            "LUCE_DS41_HC_POST_BORROW_BOUNDARY","LUCE_DS41_HC_PRE_BORROW_INPUT",
            "LUCE_DS4_ENGRAM_DEVICE","LUCE_DS41_MONOLITHIC_PREFILL_FLASH",
            "LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC","LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL"}){
        const char *value=std::getenv(key);if(!value || std::strcmp(value,"1"))return false;
    }
    return true;
}
inline size_t prefill_canonical_phase_native_bytes(size_t native,size_t old_phase,size_t cap) {
    if(!cap || cap>old_phase || old_phase>native)
        throw std::invalid_argument("invalid conditional prefill arena receipt");
    return native-old_phase+cap;
}
struct PrefillPhaseSelection { int rows=0;size_t peak=0; };
inline bool prefill_phase_shape_fits(size_t requested,size_t cap) {
    return requested && cap && requested<=cap;
}
struct PrefillPhaseCache {
    std::string key;
    PrefillPhaseSelection selection;
    bool lookup(const std::string &candidate,bool cacheable,PrefillPhaseSelection &out)const {
        if(!cacheable || key.empty() || candidate!=key)return false;
        out=selection;return true;
    }
    void store(std::string candidate,bool cacheable,PrefillPhaseSelection result){
        if(cacheable){key=std::move(candidate);selection=result;}
    }
};
template<class Measure> PrefillPhaseSelection select_prefill_phase_rows(int maximum,size_t cap,Measure measure) {
    if(maximum!=2048 && maximum!=1024)throw std::invalid_argument("unsupported conditional prefill row policy");
    if(!cap)return {};
    for(int attempt=0;attempt<(maximum==2048?2:1);++attempt){
        const int rows=attempt?1024:maximum;const size_t peak=measure(rows);
        if(prefill_phase_shape_fits(peak,cap))return {rows,peak};
    }
    return {};
}
} // namespace luce::common
