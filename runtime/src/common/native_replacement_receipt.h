#pragma once
#include <atomic>
#include <cstdint>
#include <memory>
#include "linux_memory_pressure.h"
namespace luce::common {
inline bool native_replacement_sample_allowed(const LinuxPressureSample &sample,
        const LinuxPressureSample &previous,uint64_t reserve) {
 return std::min(sample.available,sample.cgroup_headroom)>=reserve &&
     sample.process_swap==0 && sample.full_avg10<1 && sample.some_avg10<5 &&
     sample.cgroup_high_events<=previous.cgroup_high_events &&
     sample.cgroup_oom_events<=previous.cgroup_oom_events;
}
// Single victim-bound permission. The fence must be signaled by the physical
// storage destructor only AFTER successful free and budget refund.
class NativeReplacementReceipt {
public:
 enum class Stage { empty, waiting, reserved, ready };
 struct Stats {uint64_t intents=0,demotions=0,refunds=0,loads=0,publications=0,cancellations=0;};
private:
 uint64_t serial_=0,episode_=0,ceiling_=0,bytes_=0;
 Stage stage_=Stage::empty;
 bool demoted_=false;
 Stats stats_;
 std::shared_ptr<const std::atomic<bool>> retired_;
public:
 uint64_t id()const{return stage_==Stage::empty?0:serial_;}
 Stage stage()const{return stage_;}
 void cancel(){if(id())++stats_.cancellations;stage_=Stage::empty;retired_.reset();}
 Stats stats()const{return stats_;}
 bool demoted(uint64_t id,bool identity_matches,bool version_matches){
  if(id!=this->id()||stage_!=Stage::waiting||demoted_)return false;
  if(!identity_matches||!version_matches){cancel();return false;}
  demoted_=true;++stats_.demotions;return true;
 }
 bool published(uint64_t id){if(id!=this->id()||stage_!=Stage::ready)return false;
  ++stats_.publications;stage_=Stage::empty;retired_.reset();return true;}
 bool begin(uint64_t episode,uint64_t ceiling,uint64_t bytes,std::shared_ptr<const std::atomic<bool>> fence){
  if(id()||!episode||!bytes||bytes>ceiling||!fence||serial_==UINT64_MAX)return false;
  ++serial_;++stats_.intents;demoted_=false;episode_=episode;ceiling_=ceiling;bytes_=bytes;retired_=std::move(fence);stage_=Stage::waiting;return true;
 }
 bool valid(uint64_t id,uint64_t episode,uint64_t physical,bool healthy,bool target_current,bool compact_priority)const{
  return id&&id==this->id()&&episode==episode_&&physical<=ceiling_&&healthy&&target_current&&!compact_priority;
 }
 bool claim(uint64_t episode,uint64_t physical,uint64_t other_pending,uint64_t bytes,bool healthy,bool target_current,bool compact_priority){
  if(stage_!=Stage::waiting||!demoted_||!valid(id(),episode,physical,healthy,target_current,compact_priority)||
     !retired_->load(std::memory_order_acquire)||bytes>bytes_||physical>ceiling_-bytes||other_pending>ceiling_-bytes-physical)return false;
  stage_=Stage::reserved;++stats_.refunds;return true;
 }
 bool loaded(uint64_t id,uint64_t episode,uint64_t physical,bool healthy,bool target_current,bool compact_priority){
  if(stage_!=Stage::reserved||!valid(id,episode,physical,healthy,target_current,compact_priority))return false;
  stage_=Stage::ready;++stats_.loads;return true;
 }
 bool ready(uint64_t id,uint64_t episode,uint64_t physical,bool healthy,bool target_current,bool compact_priority)const{
  return stage_==Stage::ready&&valid(id,episode,physical,healthy,target_current,compact_priority);
 }
 uint64_t ceiling()const{return ceiling_;}
};
}
