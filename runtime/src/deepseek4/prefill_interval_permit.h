#pragma once
#include <cstdint>
namespace luce::deepseek4 {
// Exact serial-text quantum geometry. prompt_tokens is full request identity;
// end is a scheduling stop; dependency_tokens is its required cone endpoint.
struct PrefillIntervalKey {
    uint32_t start=0,end=0,prompt_tokens=0,rows=0,physical_blocks=0,slots=0;
    uint64_t allocator_policy=0;
    uint32_t execution_history=0,checkpoint=0;bool decoders_present=false;
    uint32_t dependency_tokens=0;
    bool valid()const noexcept {
        return start<end&&end<=prompt_tokens&&rows&&physical_blocks&&slots&&allocator_policy&&
            (!dependency_tokens || (end<=dependency_tokens&&dependency_tokens<=prompt_tokens));
    }
    bool operator==(const PrefillIntervalKey &o)const noexcept {
        return start==o.start&&end==o.end&&prompt_tokens==o.prompt_tokens&&rows==o.rows&&
            physical_blocks==o.physical_blocks&&slots==o.slots&&allocator_policy==o.allocator_policy&&
            execution_history==o.execution_history&&checkpoint==o.checkpoint&&decoders_present==o.decoders_present&&dependency_tokens==o.dependency_tokens;
    }
    bool operator!=(const PrefillIntervalKey&o)const noexcept{return !(*this==o);}
};
struct PrefillIntervalOwner {
    int slot=-1;uint64_t generation=0,request_hash=0;
    bool valid()const noexcept{return slot>=0&&generation&&request_hash;}
    bool operator==(const PrefillIntervalOwner&o)const noexcept {
        return slot==o.slot&&generation==o.generation&&request_hash==o.request_hash;
    }
};
// Only the execution owner mutates this state. Metadata results may be cached
// globally, but can become execution permits only for the still-selected owner.
class PrefillIntervalPermit {
    PrefillIntervalOwner owner_;PrefillIntervalKey key_;
    uint64_t capacity_=0;bool selected_=false;
public:
    bool select(PrefillIntervalOwner owner,PrefillIntervalKey key)noexcept {
        if(!owner.valid()||!key.valid()){reset();return false;}
        if(!selected_||!(owner_==owner)||key_!=key)capacity_=0;
        owner_=owner;key_=key;selected_=true;return true;
    }
    bool publish(PrefillIntervalOwner owner,PrefillIntervalKey key,uint64_t capacity)noexcept {
        if(!selected_||!(owner_==owner)||key_!=key||!capacity)return false;
        capacity_=capacity;return true;
    }
    bool matches(PrefillIntervalOwner owner,PrefillIntervalKey key)const noexcept {
        return capacity_&&selected_&&owner_==owner&&key_==key;
    }
    void cancel(PrefillIntervalOwner owner)noexcept {if(selected_&&owner_==owner)reset();}
    void reset()noexcept{selected_=false;capacity_=0;owner_={};key_={};}
    uint64_t capacity()const noexcept{return capacity_;}
};
}
