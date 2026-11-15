#include "deepseek4/adaptive_mixed_registry.h"
#include <cassert>
#include <cstring>
#include <iostream>
using Registry=luce::deepseek4::AdaptiveMixedRegistry;
using Storage=luce::common::PinnedExpertStorage;
int main(){
 setenv("LUCE_DS41_SEQUENCE_QUALITY_TEACHER_DIR","fixture",1);
 assert(hipSetDevice(0)==hipSuccess);hipStream_t stream{};assert(hipStreamCreate(&stream)==hipSuccess);
 void *ptrs=nullptr,*formats=nullptr;assert(hipMalloc(&ptrs,48)==hipSuccess);assert(hipMalloc(&formats,1)==hipSuccess);
 auto r=Registry::create_pinned(256,256,1,8u<<20,[](int,int,auto&budget){return Storage::allocate_and_fill(budget,std::array<size_t,6>{32768,32768,32768,2048,2048,2048},[](size_t,void*p,size_t n){std::memset(p,44,n);});},0,false,true);
 auto initial=r->maintenance_snapshot();assert(initial.sequence_quality_enabled&&!initial.sequence_baseline_ready&&initial.sequence_pending_id==0);
 std::vector<uintptr_t> baseline(6);std::vector<void*> baseowners;
 for(int j=0;j<3;++j){void*p=nullptr;assert(hipMalloc(&p,65536)==hipSuccess);baseline[j]=uintptr_t(p);baseowners.push_back(p);}
 r->bind_layer(0,ptrs,formats,baseline);

 auto boundary=[&]{r->before_graph(stream);assert(hipStreamSynchronize(stream)==hipSuccess);};
 auto make=[&](int v){return Storage::allocate_and_fill(r->candidate_budget(),std::array<size_t,3>{16896,16896,21504},[&](size_t,void*p,size_t n){std::memset(p,v,n);});};
 auto a=make(10);assert(r->submit_compact_candidate(0,0,a,0));boundary();assert(!r->pending_global_quality());assert(r->stats().compact_published==0);
 r->mark_global_quality_baseline_ready();boundary();auto first=r->pending_global_quality();assert(first&&first.previous_version==0&&first.published_version==1);assert(r->stats().compact_published==1);
 auto pending=r->maintenance_snapshot();assert(pending.sequence_baseline_ready&&pending.sequence_pending_id==first.id);
 assert(r->rollback_global_quality(stream,first.id));assert(hipStreamSynchronize(stream)==hipSuccess);
 uintptr_t table[6]{};assert(hipMemcpy(table,ptrs,48,hipMemcpyDeviceToHost)==hipSuccess);for(int j=0;j<3;++j)assert(table[j]==baseline[j]);assert(!r->pending_global_quality());
 assert(r->submit_compact_candidate(0,0,a,2));boundary();auto second=r->pending_global_quality();assert(second);r->confirm_global_quality(second.id);
 const auto a_pointer=uintptr_t(a->projection(0));std::weak_ptr<Storage> weak_a=a;a.reset();
 auto b=make(20);assert(r->submit_compact_candidate(0,0,b,3));boundary();auto third=r->pending_global_quality();assert(third&&third.previous_version==3&&third.published_version==4);
 assert(!weak_a.expired());
 // Exposing an already active candidate is read-only: no new publication.
 assert(r->expose_global_quality_candidate(stream,third.id));
 assert(r->expert_rollback_info(0,0).version==third.published_version);
 auto c=make(30);assert(r->submit_compact_candidate(0,0,c,4));boundary();
 assert(r->stats().compact_published==3);
 assert(r->rollback_global_quality(stream,third.id));assert(hipStreamSynchronize(stream)==hipSuccess);
 uint8_t format=0;assert(hipMemcpy(&format,formats,1,hipMemcpyDeviceToHost)==hipSuccess);
 assert(format==16); // Restored learned version is the one active resident.
 assert(hipMemcpy(table,ptrs,48,hipMemcpyDeviceToHost)==hipSuccess);
 assert(table[0]==a_pointer);
 boundary();assert(!r->pending_global_quality());assert(r->incumbent_snapshot(0,0).version==5);
 // Native promotion replaces the learned resident; it does not hide it.
 r->request_upgrade(0,0);bool hot=false;
 for(int i=0;i<500&&!hot;++i){boundary();assert(hipMemcpy(&format,formats,1,hipMemcpyDeviceToHost)==hipSuccess);
     hot=format==4;if(!hot)std::this_thread::sleep_for(std::chrono::milliseconds(1));}
 assert(hot);
 const auto native_version=r->expert_rollback_info(0,0).version;
 bool deferred=false;try{(void)r->incumbent_snapshot(0,0);}catch(const Registry::CapacityDeferred&){deferred=true;}
 assert(deferred);
 bool expose_stale=false;try{r->expose_global_quality_candidate(stream,third.id);}catch(const std::logic_error&){expose_stale=true;}
 assert(expose_stale&&r->expert_rollback_info(0,0).version==native_version);
 bool stale=false;try{r->confirm_global_quality(third.id);}catch(const std::logic_error&){stale=true;}assert(stale);
 Registry::MaintenanceSnapshot finished;
 std::thread reader([&]{finished=r->maintenance_snapshot();});reader.join();
 assert(finished.sequence_pending_id==0&&finished.sequence_confirmed==1&&finished.sequence_rolled_back==2&&finished.sequence_retained_bytes==0);
 r->mark_global_quality_baseline_ready(false);assert(!r->maintenance_snapshot().sequence_baseline_ready);
 r->shutdown_maintenance();r.reset();b.reset();c.reset();for(void*p:baseowners)assert(hipFree(p)==hipSuccess);assert(hipFree(formats)==hipSuccess);assert(hipFree(ptrs)==hipSuccess);assert(hipStreamDestroy(stream)==hipSuccess);
 std::cout<<"PASS startup baseline gate, singleton publication, canonical rollback, retained learned rollback, single native resident, stale queue/id rejected\n";
}
