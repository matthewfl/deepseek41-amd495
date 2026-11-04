#include "common/ds41_hilo_policy.h"
#include <cassert>
int main() {
    using namespace luce::common;
    Ds41HiloPolicy policy=Ds41HiloPolicy::NativeOnly;
    assert(!ds41_hilo_experimental_admitted(policy,true,true,12,122,122));
    assert(parse_ds41_hilo_policy("experimental_q12_hilo",policy));
    assert(ds41_hilo_experimental_admitted(policy,true,true,12,122,122));
    assert(!ds41_hilo_experimental_admitted(policy,false,true,12,122,122));
    assert(!ds41_hilo_experimental_admitted(policy,true,false,12,122,122));
    assert(!ds41_hilo_experimental_admitted(policy,true,true,8,122,122));
    assert(!ds41_hilo_experimental_admitted(policy,true,true,12,122,121));
    assert(!ds41_hilo_experimental_admitted(policy,true,true,12,0,0));
    for (auto value : {"on","off","true","experimental",""}) assert(!parse_ds41_hilo_policy(value,policy));
    assert(parse_ds41_hilo_policy("native_only",policy));
    assert(policy==Ds41HiloPolicy::NativeOnly);
    assert(ds41_hilo_exact_gfx1151("gfx1151")&&ds41_hilo_exact_gfx1151("gfx1151:xnack-"));
    for(auto arch:{"gfx1150","gfx11510","gfx1201","GFX1151",""})assert(!ds41_hilo_exact_gfx1151(arch));
}
