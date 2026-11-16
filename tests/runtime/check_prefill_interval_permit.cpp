#include "deepseek4/prefill_interval_permit.h"
#include <cassert>
using namespace luce::deepseek4;
int main(){
    PrefillIntervalKey key{32768,65536,131072,8192,1024,4,1};
    PrefillIntervalOwner owner{2,17,1234};PrefillIntervalPermit permit;
    auto tail=key;tail.end=tail.start+8191;assert(tail.valid()&&tail.rows==8192);
    assert(key.valid()&&permit.select(owner,key));
    assert(!permit.matches(owner,key)&&permit.publish(owner,key,14500000000ull));
    assert(permit.matches(owner,key));
    auto other=key;other.prompt_tokens=65536;assert(!permit.matches(owner,other));
    other=key;other.start+=128;assert(!permit.matches(owner,other));
    other=key;other.allocator_policy=2;assert(!permit.matches(owner,other));
    other=key;other.physical_blocks+=1;assert(!permit.matches(owner,other));
    other=key;other.checkpoint=128;assert(!permit.matches(owner,other));
    other=key;other.execution_history=140000;assert(!permit.matches(owner,other));
    other=key;other.dependency_tokens=key.prompt_tokens;assert(!permit.matches(owner,other));
    auto wrong_dependency=key;wrong_dependency.dependency_tokens=key.end-1;assert(!wrong_dependency.valid());
    other=key;other.decoders_present=true;assert(!permit.matches(owner,other));
    auto reused=owner;++reused.generation;
    permit.cancel(reused);assert(permit.matches(owner,key));
    assert(permit.select(reused,key)&&!permit.matches(reused,key));
    assert(!permit.publish(owner,key,14500000000ull)); // stale async result
    assert(permit.publish(reused,key,14500000000ull));
    permit.cancel(reused);assert(!permit.matches(reused,key));
    assert(!permit.publish(reused,key,14500000000ull));
    assert(permit.select(owner,key)&&permit.publish(owner,key,123));
    other=key;other.end=98304;assert(permit.select(owner,other));
    assert(!permit.matches(owner,key)&&!permit.publish(owner,key,123));
    auto invalid=key;invalid.end=invalid.prompt_tokens+1;
    assert(!permit.select(owner,invalid)&&!permit.matches(owner,other));
}
