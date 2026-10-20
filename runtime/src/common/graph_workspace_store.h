#pragma once
#include "pinned_shared_owner.h"
#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
namespace luce::common {
// Model-owned ordinary graph workspaces. Execution holds an Operation; TLS
// may borrow its pointer but must never retain an owning workspace reference.
class GraphWorkspaceStore:public std::enable_shared_from_this<GraphWorkspaceStore>{
public:
 using Factory=std::shared_ptr<void>(*)(const std::shared_ptr<PinnedOwnerPool>&);
 using Retire=void(*)(void*);
 using Visit=void(*)(void*,void*);
 class Operation {
   friend class GraphWorkspaceStore;
   std::shared_ptr<GraphWorkspaceStore>store_;void*payload_=nullptr;
   Operation(std::shared_ptr<GraphWorkspaceStore>s,void*p):store_(std::move(s)),payload_(p){}
 public:
   Operation()=default;Operation(const Operation&)=delete;Operation&operator=(const Operation&)=delete;
   Operation(Operation&&o)noexcept:store_(std::move(o.store_)),payload_(o.payload_){o.payload_=nullptr;}
   ~Operation(){if(store_){std::lock_guard<std::mutex>lock(store_->mutex_);--store_->inflight_;}}
   void*get()const noexcept{return payload_;}
   explicit operator bool()const noexcept{return bool(store_);}
 };
private:
 struct Slot {std::thread::id thread;std::shared_ptr<void>payload;Retire retire=nullptr;};
 std::shared_ptr<PinnedOwnerPool>pool_;const void*model_;const void*context_;uint64_t generation_;
 std::mutex mutex_;std::array<Slot,8>slots_{};size_t inflight_=0;
 bool closing_=false,retiring_=false,retired_=false,maintenance_=false,failed_=false;
public:
 GraphWorkspaceStore(std::shared_ptr<PinnedOwnerPool>pool,const void*model,const void*context,uint64_t generation):pool_(std::move(pool)),model_(model),context_(context),generation_(generation){if(!pool_||!model_||!context_||!generation_)throw std::invalid_argument("graph workspace identity");}
 ~GraphWorkspaceStore(){try{retire();}catch(...){std::terminate();}}
 bool matches(const void*model,const void*context)const noexcept{return model_==model&&context_==context;}
 uint64_t generation()const noexcept{return generation_;}
 Operation acquire(const void*model,const void*context,Factory factory,Retire retire){
   if(!factory||!retire)throw std::invalid_argument("graph workspace factory/retirement contract");
   std::lock_guard<std::mutex>lock(mutex_);
   if(!matches(model,context)||closing_||maintenance_||failed_)throw std::runtime_error("model graph workspace admission closed");
   Slot*empty=nullptr;const auto thread=std::this_thread::get_id();
   for(auto&slot:slots_){if(slot.payload&&slot.thread==thread){++inflight_;return Operation(shared_from_this(),slot.payload.get());}if(!slot.payload&&!empty)empty=&slot;}
   if(!empty)throw std::runtime_error("model graph workspace thread cap8");
   auto payload=factory(pool_);if(!payload)throw std::bad_alloc();
   *empty={thread,std::move(payload),retire};++inflight_;return Operation(shared_from_this(),empty->payload.get());
 }
 Operation acquire_guard(const void*model,const void*context){
   std::lock_guard<std::mutex>lock(mutex_);
   if(!matches(model,context)||closing_||maintenance_||failed_)throw std::runtime_error("model graph workspace admission closed");
   ++inflight_;return Operation(shared_from_this(),nullptr);
 }
 // No mutex is held while callbacks fence streams or free physical storage.
 // An in-flight rejection closes future admission but preserves every owner.
 void retire(){
   std::array<Slot,8>owners;
   {std::lock_guard<std::mutex>lock(mutex_);closing_=true;if(retired_)return;if(inflight_||retiring_||maintenance_)throw std::runtime_error("model graph workspace still in flight");retiring_=true;owners=slots_;}
   try{for(auto&slot:owners)if(slot.payload&&slot.retire)slot.retire(slot.payload.get());}
   catch(...){std::lock_guard<std::mutex>lock(mutex_);retiring_=false;failed_=true;throw;}
   {std::lock_guard<std::mutex>lock(mutex_);slots_={};retiring_=false;retired_=true;}
 }
 void visit_quiescent(Visit visit,void*argument){
   std::array<Slot,8>owners;
   {std::lock_guard<std::mutex>lock(mutex_);if(retired_)return;if(inflight_||retiring_||maintenance_||failed_)throw std::runtime_error("graph workspace cache retirement while active");maintenance_=true;owners=slots_;}
   try{for(auto&slot:owners)if(slot.payload)visit(slot.payload.get(),argument);}
   catch(...){std::lock_guard<std::mutex>lock(mutex_);maintenance_=false;failed_=true;throw;}
   {std::lock_guard<std::mutex>lock(mutex_);maintenance_=false;}
 }
 size_t inflight(){std::lock_guard<std::mutex>lock(mutex_);return inflight_;}
 bool closed(){std::lock_guard<std::mutex>lock(mutex_);return closing_||failed_;}
};
}
