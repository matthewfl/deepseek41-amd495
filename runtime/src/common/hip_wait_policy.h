#pragma once
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#if defined(GGML_USE_HIP)
#include <hip/hip_runtime.h>
#endif
namespace luce::common {
enum class PrivateHipWaitPolicy { unchanged, blocking };
inline PrivateHipWaitPolicy parse_private_hip_wait_policy(const char *value) {
    if (!value || !*value || std::strcmp(value,"0")==0) return PrivateHipWaitPolicy::unchanged;
    if (std::strcmp(value,"1")==0) return PrivateHipWaitPolicy::blocking;
    throw std::invalid_argument("LUCE_DS41_HIP_BLOCKING_WAIT must be 0 or 1");
}
inline void validate_private_hip_wait_placement(bool explicit_hip,bool multi_device,int device) {
    if (!explicit_hip || multi_device || device<0)
        throw std::invalid_argument("HIP blocking wait diagnostic requires explicit single --target-device hip:N");
}
inline unsigned private_hip_wait_flags(unsigned previous,unsigned mask,unsigned blocking) {
    return (previous&~mask)|blocking;
}
inline void verify_private_hip_wait_flags(unsigned previous,unsigned actual,unsigned mask,unsigned blocking) {
    if ((actual&mask)!=blocking || (actual&~mask)!=(previous&~mask))
        throw std::runtime_error("HIP blocking wait policy verification failed: schedule or preserved flags differ");
}
// Server-only startup hook, before prepare_backend/device discovery/model load.
// Unset/0 performs NO HIP call. This never changes SDK/HSA polling policy.
inline void configure_private_hip_wait_policy(bool explicit_hip,bool multi_device,int device) {
    if (parse_private_hip_wait_policy(std::getenv("LUCE_DS41_HIP_BLOCKING_WAIT"))==PrivateHipWaitPolicy::unchanged) return;
    validate_private_hip_wait_placement(explicit_hip,multi_device,device);
#if defined(GGML_USE_HIP)
    auto check=[](hipError_t error,const char *operation) {
        if(error!=hipSuccess)throw std::runtime_error(std::string("HIP blocking wait ")+operation+": "+hipGetErrorString(error));
    };
    int previous_device=-1;
    check(hipGetDevice(&previous_device),"get current device");
    const bool changed=previous_device!=device;
    if(changed)check(hipSetDevice(device),"select requested device");
    try {
        unsigned previous=0,actual=0;
        check(hipGetDeviceFlags(&previous),"get previous flags");
        const unsigned requested=private_hip_wait_flags(previous,hipDeviceScheduleMask,hipDeviceScheduleBlockingSync);
        check(hipSetDeviceFlags(requested),"set flags before active context");
        check(hipGetDeviceFlags(&actual),"read actual flags");
        verify_private_hip_wait_flags(previous,actual,hipDeviceScheduleMask,hipDeviceScheduleBlockingSync);
        std::fprintf(stderr,"[hip-wait-policy] device=%d previous=%u requested=%u actual=%u schedule=blocking verified=1\n",device,previous,requested,actual);
        if(changed)check(hipSetDevice(previous_device),"restore previous device");
    } catch (...) {
        if(changed)(void)hipSetDevice(previous_device);
        throw;
    }
#else
    throw std::runtime_error("HIP blocking wait requested but this server has no HIP backend");
#endif
}
}
