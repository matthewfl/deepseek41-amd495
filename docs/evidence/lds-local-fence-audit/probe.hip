// Compile-only; no host launcher or production ring changes.
#define DEV __attribute__((device,noinline,used))
using LDSU=unsigned __attribute__((address_space(3)));
using GLOBU=unsigned __attribute__((address_space(1)));
constexpr int WG=3;
extern "C" DEV unsigned old_acquire(LDSU *counter) {
 return __hip_atomic_load(counter,__ATOMIC_ACQUIRE,WG);
}
extern "C" DEV void old_release(LDSU *counter,unsigned value) {
 __hip_atomic_store(counter,value,__ATOMIC_RELEASE,WG);
}
extern "C" DEV unsigned old_arrive(LDSU *counter) {
 return __hip_atomic_fetch_add(counter,1u,__ATOMIC_ACQ_REL,WG);
}
extern "C" DEV unsigned local_acquire(LDSU *counter) {
 unsigned result=__hip_atomic_load(counter,__ATOMIC_RELAXED,WG);
 __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup","local");
 return result;
}
extern "C" DEV void local_release(LDSU *counter,unsigned value) {
 __builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup","local");
 __hip_atomic_store(counter,value,__ATOMIC_RELAXED,WG);
}
extern "C" DEV unsigned local_arrive(LDSU *counter) {
 __builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup","local");
 unsigned old=__hip_atomic_fetch_add(counter,1u,__ATOMIC_RELAXED,WG);
 __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup","local");
 return old;
}
// Preserve actual payload LDS operations so emitted ordering is inspectable.
extern "C" DEV unsigned local_handoff(LDSU *counter,LDSU *payload,unsigned value) {
 *payload=value;
 __builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup","local");
 unsigned old=__hip_atomic_fetch_add(counter,1u,__ATOMIC_RELAXED,WG);
 __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup","local");
 return *payload+old;
}
// Kernel bodies avoid device-call ABI entry/exit waits in the isolated helpers.
// This is an instruction-lowering discriminator, NOT a runnable protocol test.
#define KERNEL __attribute__((global))
#define BODY(LOCAL) \
 __attribute__((shared)) unsigned counter; \
 __attribute__((shared)) unsigned payload[256]; \
 unsigned tid=__builtin_amdgcn_workitem_id_x(); \
 unsigned unrelated=in[tid]; \
 payload[tid]=tid; \
 if constexpr(LOCAL) __builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup","local"); \
 unsigned prior=__hip_atomic_fetch_add(&counter,1u,LOCAL?__ATOMIC_RELAXED:__ATOMIC_RELEASE,WG); \
 unsigned observed=__hip_atomic_load(&counter,LOCAL?__ATOMIC_RELAXED:__ATOMIC_ACQUIRE,WG); \
 if constexpr(LOCAL) __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup","local"); \
 unsigned result=payload[(tid+1)&255]; \
 if constexpr(LOCAL) __builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup","local"); \
 __hip_atomic_fetch_add(&counter,1u,LOCAL?__ATOMIC_RELAXED:__ATOMIC_ACQ_REL,WG); \
 out[tid]=result+prior+observed+unrelated;
extern "C" KERNEL void old_kernel(unsigned *out,const unsigned *in) { BODY(false) }
extern "C" KERNEL void local_kernel(unsigned *out,const unsigned *in) { BODY(true) }
