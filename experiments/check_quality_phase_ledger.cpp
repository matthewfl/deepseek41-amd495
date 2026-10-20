// CPU design proof, not a production phase controller. Uses real loan/pin code.
#include "common/optional_workspace_loans.h"
#include "common/pinned_snapshot_buffer.h"
#include <cassert>
#include <cstdio>
#include <fstream>
#include <sys/mman.h>
using namespace luce::common;
static constexpr size_t M=1u<<20, Q=512u<<10;
static size_t locked(){std::ifstream f("/proc/self/status");std::string l;size_t k=0;while(std::getline(f,l))if(l.rfind("VmLck:",0)==0)sscanf(l.c_str(),"VmLck: %zu",&k);return k*1024;}
// A receipt is issued only AFTER actual retirement/free of tagged workspace.
struct Receipt {size_t bytes=0;uint64_t epoch=0;bool workspace=false;};
struct PhaseProof {
 OptionalWorkspaceLoans &loans;bool open=false;size_t credit=0;uint64_t epoch=1;
 size_t mandatory=16*M;
 bool begin(Receipt &receipt){
  if(open||!receipt.workspace||receipt.epoch!=epoch||receipt.bytes<Q)return false;
  credit=Q;receipt={};loans.release_verified_workspace_reservation(credit);mandatory-=credit;open=true;return true;
 }
 bool finish(){if(!open)return true;if(!loans.acquire_workspace(credit))return false;mandatory+=credit;credit=0;open=false;++epoch;return true;}
 bool foreground_allowed()const{return !open&&mandatory==16*M;}
};
static bool verified_unused(size_t admitted,size_t device_upper,size_t host_upper,size_t extra_upper,size_t requested,bool complete){
 if(!complete||device_upper>admitted)return false;size_t left=admitted-device_upper;
 if(host_upper>left)return false;left-=host_upper;if(extra_upper>left)return false;left-=extra_upper;return requested<=left;
}
int main(){
 auto pool=PinnedOwnerPool::create();OptionalWorkspaceLoans quality(pool,Q,16*M,Q);
 OptionalWorkspaceLoans session(pool,40*M,16*M,40*M,OptionalWorkspaceLoans::Category::AdmittedPersistentSessions);
 session.set_shared_physical_ledger(quality.shared_physical_ledger());
 LinuxPressureSample sample;sample.available=50*M;sample.cgroup_headroom=50*M;
 LinuxPressureDecision quiet{false,false,0,PressureReason::quiet};quality.publish(sample,quiet);
 assert(!quality.try_borrow(Q)); // Committed subset starts with no credit.
 PhaseProof phase{quality};Receipt no_receipt{},wrong_owner{Q,1,false},short_receipt{Q-4096,1,true};
 assert(!phase.begin(no_receipt)&&!phase.begin(wrong_owner)&&!phase.begin(short_receipt));
 const auto before=locked();const size_t temp_bytes=768u<<10;
 void*temporary=mmap(nullptr,temp_bytes,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);assert(temporary!=MAP_FAILED);assert(mlock(temporary,temp_bytes)==0);assert(locked()==before+temp_bytes);
 // Represents a synchronized/retired tagged inference allocation, not idle.
 assert(munlock(temporary,temp_bytes)==0);assert(munmap(temporary,temp_bytes)==0);assert(locked()==before);
 Receipt actual{temp_bytes,phase.epoch,true};assert(phase.begin(actual));assert(!actual.bytes);
 assert(!phase.foreground_allowed());Receipt duplicate{temp_bytes,1,true};assert(!phase.begin(duplicate));
 quality.publish(sample,quiet);session.publish(sample,quiet);
 auto competing=session.try_borrow(33*M+768u*1024);assert(competing);assert(!quality.try_borrow(Q));competing.lease.reset();
 auto loan=quality.try_borrow(Q);assert(loan);assert(phase.mandatory+loan.bytes==16*M);
 auto*ctx=ggml_init({1u<<20,nullptr,true});assert(ctx);auto*t=ggml_new_tensor_1d(ctx,GGML_TYPE_F32,Q/4);
 auto*buffer=allocate_pinned_snapshot_context(ctx,{std::move(loan.lease),loan.bytes});assert(buffer);assert(locked()==before+Q);
 assert(!phase.finish()); // Live buffer blocks promise/foreground restoration.
 ggml_backend_buffer_free(buffer);ggml_free(ctx);assert(locked()==before);
 assert(phase.finish()&&phase.foreground_allowed());assert(!quality.try_borrow(Q)); // Reacquired promise invalidates old samples.
 assert(!phase.begin(duplicate)); // Stale receipt cannot be spent again.
 // A never-materialized certificate is conditional on COMPLETE bounds. Raw
 // HIP-free data or an untracked mapped-host domain is deliberately rejected.
 assert(verified_unused(16*M,3*M,2*M,M,Q,true));
 assert(!verified_unused(16*M,3*M,2*M,M,Q,false));
 assert(!verified_unused(16*M,15*M,M,0,Q,true));
 assert(!verified_unused(16*M,size_t(-1),0,0,Q,true));
 puts("QUALITY_PHASE_DESIGN_CPU_PASS starts_committed=1 actual_pinned_free_receipt=1 wrong_or_short_or_stale_receipt_rejected=1 shared_physical_gate=1 live_private_buffer_blocks_foreground=1 physical_free_before_refund=1 promise_restored=1 complete_bound_required_for_never_materialized=1");
}
