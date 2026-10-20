#include "deepseek4/adaptive_prefill_handoff.h"
#include <cassert>
#include <cstdio>
#include <sys/resource.h>
#include <sys/wait.h>
using namespace luce::common;
int main(){
 auto metadata=PinnedOwnerPool::create(1u<<20);
 auto bank=MandatoryWorkspaceBank::create_pinned(metadata,2u<<20);
 bool denied=false;try{MandatoryWorkspaceBank::Ticket no;auto x=AdaptivePrefillPinnedStorage::create(metadata,bank,no,4096);}catch(...){denied=true;}assert(denied&&bank->snapshot().used==0);
 // Fixture coverage is an explicit tiny CPU ledger, not production coverage.
 bank->set_coverage(MandatoryWorkspaceBank::Required);auto opaque=bank->try_reserve_opaque(4096);auto permit=bank->try_begin_stager();assert(permit);
 auto baseline=bank->snapshot().used;
 auto payload=AdaptivePrefillPinnedStorage::create(metadata,bank,permit,65537);
 assert(payload->charged_bytes()==69632&&bank->snapshot().physical==69632);
 auto*p=static_cast<unsigned char*>(payload->data());for(size_t i=0;i<payload->charged_bytes();i++)assert(p[i]==0);p[65536]=173;
 DeepSeek4LayerMajorBand band;bind_adaptive_prefill_hc(band,payload,64,4,true);
 for(int t=0;t<64;t++)for(int c=0;c<4;c++)assert(band.pinned_staggered_pre[t*4+c]==float(c==0));
 band.pinned_staggered_pre[1]=.375f;bind_adaptive_prefill_hc(band,payload,64,4,false);assert(band.pinned_staggered_pre[1]==.375f);
 band.pinned_hc_owner.reset();
 auto lease=payload;payload.reset();assert(bank->snapshot().used==baseline+69632&&p[65536]==173);
 bank->pause(true);denied=false;try{auto x=AdaptivePrefillPinnedStorage::create(metadata,bank,permit,4096);}catch(...){denied=true;}assert(denied);bank->pause(false);
 lease.reset();assert(bank->snapshot().used==baseline&&bank->snapshot().physical==0);
 // Failed mlock must return the pending admission without physical credit.
 const auto child=fork();assert(child>=0);if(!child){rlimit limit{0,0};assert(setrlimit(RLIMIT_MEMLOCK,&limit)==0);bool failed=false;try{auto x=AdaptivePrefillPinnedStorage::create(metadata,bank,permit,4096);}catch(...){failed=true;}_exit(failed&&bank->snapshot().used==baseline&&bank->snapshot().pending==0?0:1);}
 int status=0;assert(waitpid(child,&status,0)==child&&WIFEXITED(status)&&WEXITSTATUS(status)==0);
 permit.reset();bank->retire_opaque_after_context_destroy(std::move(opaque));assert(bank->snapshot().used==0);
 puts("PASS pinned prefill private payload: preallocation ticket, zeroed locked pages, retained owner, no pageable fallback, pressure denial, mlock failure unwind, actual unmap refund");
}
