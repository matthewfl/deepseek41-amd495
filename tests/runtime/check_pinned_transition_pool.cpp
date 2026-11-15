#include "pinned_transition_pool.h"
#include "cold_transition_admission.h"
#include "native_payload_admission.h"
#include <atomic>
#include <cassert>
#include <cstdlib>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <thread>
#include <unordered_map>
using luce::common::PinnedTransitionPool;
static void bounded_credit_interleavings() {
    using Pool=PinnedTransitionPool;
    auto make=[] {return Pool::create({180,30,70,16},{
        [](size_t n){return std::malloc(n);},[](void *p,size_t){std::free(p);}});};
    auto pool=make();
    // A partly owned group needs just one cold expert. Observe cumulative
    // releases at its OLD slot state before native growth spends the rest.
    pool->credit_reclaimed(0,0);
    auto partial=pool->borrow(Pool::Role::output,70);
    pool->credit_reclaimed(200,0);
    assert(pool->credit_bytes()==70); // Remaining130 is available to native.
    uint64_t native_growth=130,canonical=800;
    assert(canonical+pool->physical_bytes()+native_growth<=1350);
    // Next full group starts with only one free output. Raising its future
    // promise cannot resurrect the130 already spent by native growth.
    pool->credit_reclaimed(200,0);
    auto first=pool->borrow(Pool::Role::output,70);
    for(int i=0;i<20;++i)pool->credit_reclaimed(200,0); // Readers retain current C.
    assert(pool->credit_bytes()==70);
    assert(!pool->replenish_consumed_outputs()); // Exactly one funded allocation.
    assert(pool->free_outputs()==1&&pool->credit_bytes()==0&&pool->physical_bytes()==420);
    assert(canonical+pool->physical_bytes()+native_growth==1350);
    pool->credit_reclaimed(200,0);
    auto second=pool->borrow(Pool::Role::output,70);
    assert(second&&!pool->replenish_consumed_outputs());
    assert(pool->physical_bytes()==420); // READY/old original readers grant nothing.
    // Only successful physical original retirement funds the next positions.
    canonical-=200;pool->credit_reclaimed(400,0);
    assert(pool->credit_bytes()==140&&pool->replenish_consumed_outputs());
    assert(canonical+pool->physical_bytes()+native_growth<=1350);
    partial.reset();first.reset();second.reset();pool.reset();

    // Historical release observed with two free slots is entirely discarded.
    auto discarded=make();discarded->credit_reclaimed(5000,6000);
    assert(discarded->credit_bytes()==0);
    auto a=discarded->borrow(Pool::Role::output,70);
    auto b=discarded->borrow(Pool::Role::output,70);
    discarded->credit_reclaimed(5000,6000);
    assert(!discarded->replenish_consumed_outputs());
    // With no canonical owners remaining, native4->1 can fund the bank only
    // after the old GPU proof permits actual ordinary physical retirement.
    for(int i=0;i<20;++i)discarded->credit_reclaimed(5000,6000);
    assert(discarded->physical_bytes()==350&&discarded->credit_bytes()==0);
    discarded->credit_reclaimed(5000,6180);
    assert(discarded->credit_bytes()==140&&discarded->replenish_consumed_outputs());
    assert(discarded->physical_bytes()==490&&discarded->credit_bytes()==0);
    discarded->credit_reclaimed(5000,6180);
    assert(discarded->credit_bytes()==0);
    a.reset();b.reset();discarded.reset();
}
int main() {
    bounded_credit_interleavings();
    using Pool=PinnedTransitionPool;
    using luce::common::cold_output_refill_reserve;
    using luce::common::native_payload_limit;
    // Use the production future-reserve calculation: publish each missing
    // output before its eventual publication can physically release original C.
    assert(cold_output_refill_reserve(70,2)==0);
    assert(cold_output_refill_reserve(70,2,true)==70);
    assert(cold_output_refill_reserve(70,3,true)==70);
    assert(cold_output_refill_reserve(70,4,true)==70);
    assert(cold_output_refill_reserve(70,1,true)==140);
    const auto promised=cold_output_refill_reserve(70,0);
    assert(promised==140);
    // C releases200: ordinary native growth may spend only60 while140 remains
    // promised for actual refill. Repeated host samples cannot spend it twice.
    for(int sample=0;sample<20;++sample) {
        auto native=native_payload_limit(false,false,1000,0,200-promised);
        assert(native&&*native==60);
        assert(60+140==200);
    }
    assert(!native_payload_limit(true,false,1000,0,200-promised));
    // An allocation failure before borrowing returns the anticipated reserve
    // to its actual free-slot state; READY/retained outputs keep it protected.
    assert(cold_output_refill_reserve(70,2)==0);
    assert(cold_output_refill_reserve(70,1)==70);
    bool unavailable=false;try{(void)cold_output_refill_reserve(70,0,true);}
    catch(const std::logic_error&){unavailable=true;}assert(unavailable);
    bool extent=false;try{(void)cold_output_refill_reserve(UINT64_MAX,2);}
    catch(const std::invalid_argument&){extent=true;}assert(extent);
    struct Ledger {
        std::mutex mutex;
        std::unordered_map<void*,size_t> live;
        size_t allocations=0,frees=0,bytes=0;
        std::thread::id owner=std::this_thread::get_id();
    } ledger;
    Pool::Allocator allocator{
        [&](size_t n) { auto *p=std::malloc(n); assert(p); std::lock_guard<std::mutex> lock(ledger.mutex);
            assert(ledger.live.emplace(p,n).second);++ledger.allocations;ledger.bytes+=n;return p; },
        [&](void *p,size_t n) { assert(std::this_thread::get_id()!=ledger.owner);
            std::lock_guard<std::mutex> lock(ledger.mutex);assert(ledger.live.at(p)==n);
            ledger.live.erase(p);ledger.bytes-=n;++ledger.frees;std::free(p); }
    };
    auto pool=Pool::create({180,30,70,16},allocator);
    assert(pool->startup_bytes()==350&&pool->physical_bytes()==350);
    assert(ledger.allocations==4&&pool->free_outputs()==2);
    // Source/scratch are reusable backing, independent of resident outputs.
    auto source=pool->borrow(Pool::Role::source,180),scratch=pool->borrow(Pool::Role::scratch,30);
    auto *source_pointer=source->data(),*scratch_pointer=scratch->data();
    assert(!pool->borrow(Pool::Role::source,180));
    auto first=pool->borrow(Pool::Role::output,70),second=pool->borrow(Pool::Role::output,70);
    auto old_gpu_proof=first;
    first.reset();source.reset();scratch.reset();
    source=pool->borrow(Pool::Role::source,180);scratch=pool->borrow(Pool::Role::scratch,30);
    assert(source->data()==source_pointer&&scratch->data()==scratch_pointer);
    assert(!pool->borrow(Pool::Role::output,70));
    assert(!pool->replenish_consumed_outputs()); // Status/requested reclaim gives no physical credit.
    assert(ledger.allocations==4&&pool->physical_bytes()==350);
    // Successful physical canonical release is a cumulative watermark, never
    // a per-sample or episode delta. A severe pressure pass spends none.
    pool->credit_reclaimed(200,0);
    assert(!pool->replenish_consumed_outputs(false));
    assert(pool->credit_bytes()==140&&ledger.allocations==4);
    assert(pool->replenish_consumed_outputs());
    assert(pool->physical_bytes()==490&&pool->credit_bytes()==0);
    assert(pool->physical_bytes()+800<=350+1000); // C+pool never grows.
    for(int i=0;i<20;++i) {pool->credit_reclaimed(200,0);assert(pool->replenish_consumed_outputs());}
    assert(pool->physical_bytes()==490&&pool->credit_bytes()==0&&ledger.allocations==6);
    bool regression=false;try{pool->credit_reclaimed(199,0);}catch(const std::logic_error&){regression=true;}
    assert(regression&&pool->credit_bytes()==0);
    auto next_first=pool->borrow(Pool::Role::output,70);
    auto next_second=pool->borrow(Pool::Role::output,70);
    assert(next_first&&next_second&&!pool->borrow(Pool::Role::output,70));
    pool->credit_reclaimed(400,0);assert(pool->replenish_consumed_outputs());
    assert(pool->physical_bytes()==630&&pool->credit_bytes()==0);
    assert(pool->physical_bytes()+600<=350+1000);
    assert(pool->stats().leased_output_bytes==280&&pool->stats().reclaimed_bytes==400);
    bool geometry=false;try{(void)pool->borrow(Pool::Role::source,181);}catch(const std::logic_error&){geometry=true;}
    assert(geometry);
    // Keeping the old graph proof retains its backing even after the pool's
    // public handle disappears; the last proof destruction only queues free.
    source.reset();scratch.reset();second.reset();next_first.reset();next_second.reset();
    pool.reset();
    {std::lock_guard<std::mutex> lock(ledger.mutex);assert(!ledger.live.empty());}
    old_gpu_proof.reset();
    {std::lock_guard<std::mutex> lock(ledger.mutex);
    assert(ledger.live.empty()&&ledger.bytes==0&&ledger.allocations==ledger.frees);}

    // Releasing a retained old tier schedules surplus trim. Merely entering
    // free must not reduce the physical charge or restore spendable credit.
    struct Gate {
        std::mutex mutex;std::condition_variable wake;
        bool entered=false,finish=false,fail=false;
        size_t calls=0;
    } gate;
    auto trimming=Pool::create({180,30,70,16},{
        [](size_t n){return std::malloc(n);},
        [&](void *p,size_t){
            assert(std::this_thread::get_id()!=ledger.owner);
            std::unique_lock<std::mutex> lock(gate.mutex);
            if(gate.calls++==0) {
                gate.entered=true;gate.wake.notify_all();
                gate.wake.wait(lock,[&]{return gate.finish;});
                if(gate.fail)throw std::runtime_error("simulated physical free failure");
            }
            std::free(p);
        }});
    auto retained=trimming->borrow(Pool::Role::output,70);
    trimming->credit_reclaimed(70,0);assert(trimming->replenish_consumed_outputs());
    assert(trimming->stats().physical_bytes==420&&trimming->stats().spent_credit_bytes==70);
    retained.reset();
    {
        std::unique_lock<std::mutex> lock(gate.mutex);
        assert(gate.wake.wait_for(lock,std::chrono::seconds(2),[&]{return gate.entered;}));
    }
    assert(trimming->physical_bytes()==420&&trimming->credit_bytes()==0);
    {std::lock_guard<std::mutex> lock(gate.mutex);gate.finish=true;}gate.wake.notify_all();
    const auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
    while(trimming->physical_bytes()!=350&&std::chrono::steady_clock::now()<deadline)std::this_thread::yield();
    assert(trimming->physical_bytes()==350&&trimming->credit_bytes()==0);
    assert(trimming->free_outputs()==2&&trimming->stats().spent_credit_bytes==0);
    trimming->credit_reclaimed(70,0);assert(trimming->credit_bytes()==0);
    trimming.reset();

    // Partial refill failure preserves the one materialized output and only
    // spends its actual70; the remaining missing-position promise stays70.
    size_t attempts=0;
    auto partial=Pool::create({180,30,70,16},{
        [&](size_t n)->void*{if(++attempts==6)throw std::bad_alloc();return std::malloc(n);},
        [](void *p,size_t){std::free(p);}});
    auto held_one=partial->borrow(Pool::Role::output,70);
    auto held_two=partial->borrow(Pool::Role::output,70);
    partial->credit_reclaimed(140,0);
    assert(!partial->replenish_consumed_outputs());
    assert(partial->physical_bytes()==420&&partial->credit_bytes()==70&&partial->free_outputs()==1);
    assert(cold_output_refill_reserve(70,partial->free_outputs())==70);
    assert(partial->replenish_consumed_outputs());
    assert(partial->physical_bytes()==490&&partial->credit_bytes()==0);
    held_one.reset();held_two.reset();partial.reset();

    // A failed physical free remains charged and poisons future refill; it
    // cannot release physical capacity just because retirement was attempted.
    gate.entered=false;gate.finish=false;gate.fail=true;gate.calls=0;
    auto failed=Pool::create({180,30,70,16},{
        [](size_t n){return std::malloc(n);},
        [&](void *p,size_t){
            std::lock_guard<std::mutex> lock(gate.mutex);
            if(gate.calls++==0)throw std::runtime_error("simulated physical free failure");
            std::free(p);
        }});
    retained=failed->borrow(Pool::Role::output,70);
    failed->credit_reclaimed(70,0);assert(failed->replenish_consumed_outputs());retained.reset();
    const auto failed_deadline=std::chrono::steady_clock::now()+std::chrono::seconds(2);
    while(failed->stats().healthy&&std::chrono::steady_clock::now()<failed_deadline)std::this_thread::yield();
    assert(!failed->stats().healthy&&failed->physical_bytes()==420&&failed->credit_bytes()==0);
    assert(!failed->replenish_consumed_outputs());
    failed.reset();
}
