#pragma once
#include <cstddef>
namespace luce::deepseek4 {
// Adaptive allocations have host-physical admission and may use a locked,
// GPU-addressable host mapping. Native-heap telemetry is not their capacity.
inline bool attempt_prefill_device_residual(bool adaptive,bool requested,int device,
                                            size_t bytes,size_t native_free) {
    if(device<0)return false;
    if(adaptive)return true;
    constexpr size_t runway=size_t(1536)<<20;
    return requested && native_free>runway && bytes<native_free-runway;
}
}
