#pragma once
#include <stdint.h>
// Shared ready-only descriptor selection for decode and bulk prefill. Physical
// layout is [3*experts,6]; no publication, ownership changes or I/O occur here.
static __device__ __forceinline__ int ds41_profile_expert_id(
        const uint64_t *pointers,const uint8_t *formats,int expert,int experts,uint64_t profile) {
    if(profile>2||expert<0||expert>=experts)return -1;
    const int count=3*experts;
    int bank=int(profile);
    if(bank==1 && formats[experts+expert]!=1)bank=2;
    if(bank==0 && formats[expert]==16 && formats[2*experts+expert]==16) {
        bool same=true;
        for(int p=0;p<6;++p)
            same &= pointers[p*count+expert]==pointers[p*count+2*experts+expert];
        if(same)bank=2;
    }
    return bank*experts+expert;
}
