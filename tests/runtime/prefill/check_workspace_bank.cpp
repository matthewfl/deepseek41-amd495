#include "common/mandatory_workspace_bank.h"
#include "deepseek4/mtp_memory_admission.h"
#include <cassert>
#include <atomic>
#include <cstdio>
#include <thread>
#include <type_traits>
#include <vector>
#include <random>
using Bank=luce::common::MandatoryWorkspaceBank;
using D=Bank::Domain;
int main(){
 static_assert(!std::is_copy_constructible_v<Bank::Ticket>);
 static_assert(!std::is_copy_constructible_v<Bank::Receipt>);
 auto pool=luce::common::PinnedOwnerPool::create(1u<<20);
 auto b=Bank::create_pinned(pool,1024);
 assert(!b->ready_for_staging()&&!b->try_begin_stager());
 b->set_coverage(Bank::PoolPhysical|Bank::GraphPhysical);
 assert(!b->ready_for_staging()&&!b->try_begin_stager());
 b->set_coverage(Bank::Required);
 assert(!b->ready_for_staging()); // unbooked opaque platform memory is not coverage
 auto opaque=b->try_reserve_opaque(64);assert(opaque&&b->ready_for_staging());
 auto foreground=b->try_acquire(300,D::Foreground);assert(foreground);
 assert(b->snapshot().pending==300);foreground.mark_materialized();
 auto failed=b->try_acquire(128,D::Decode);assert(failed);failed.reset();assert(b->snapshot().used==364);
 auto permit=b->try_begin_stager();assert(permit);
 b->set_coverage(Bank::PoolPhysical);assert(!b->try_acquire_stager(permit,1));
 assert(b->staging_block_reason());b->set_coverage(Bank::Required);
 auto residual=b->try_acquire_stager(permit,400);assert(residual);residual.mark_materialized();
 auto decode=b->try_acquire(200,D::Decode);assert(decode);decode.mark_materialized();
 assert(b->snapshot().used==964&&!b->try_acquire(61,D::Foreground));
 assert(!b->try_begin_stager());permit.reset();assert(!b->try_begin_stager());
 assert(b->snapshot().stager_generation); // escaped private payload keeps its owner slot
 auto ignored=b->retire_after_physical_free(std::move(residual),false);assert(!ignored);
 assert(!b->snapshot().stager_generation&&b->snapshot().used==564);
 auto another=b->try_begin_stager();assert(another);another.reset();
 auto receipt=b->retire_after_physical_free(std::move(foreground));
 assert(receipt.remaining()==300&&b->snapshot().used==264);
 auto mtp=b->try_consume(receipt,200,D::Mtp);assert(mtp&&receipt.remaining()==100);
 const auto before=b->snapshot().used;assert(!b->try_consume(receipt,101,D::Quality));assert(b->snapshot().used==before);
 auto quality=b->try_consume(receipt,100,D::Quality);assert(quality&&receipt.remaining()==0);
 assert(!b->try_consume(receipt,1,D::Quality));
 b->set_coverage(Bank::PoolPhysical);assert(!b->try_suballocate(mtp,1,D::Mtp));
 b->set_coverage(Bank::Required);
 auto child=b->try_suballocate(mtp,128,D::Mtp);assert(child&&mtp.bytes()==72);
 assert(b->snapshot().used==564); // no second charge for physical child
 child.mark_materialized();mtp.reset();quality.reset();assert(b->snapshot().used==392);
 // The materialized child remains cached after its phase's unused budget
 // returns. It can refund/mint credit only on actual physical retirement.
 auto second=b->retire_after_physical_free(std::move(child));assert(second.remaining()==128&&b->snapshot().used==264);
 b->pause(true);assert(!b->try_consume(second,128,D::Quality)&&!b->try_acquire(1,D::Decode));
 b->pause(false);auto actual=b->try_consume(second,128,D::Quality);assert(actual);actual.reset();
 b->retire_after_physical_free(std::move(decode),false);assert(b->snapshot().used==64);
 b->retire_opaque_after_context_destroy(std::move(opaque));assert(!b->snapshot().used&&!b->ready_for_staging());
 puts("PASS single1024-byte admittedbank: scratch+decode+one-stager+opaque; failedalloc refunds; cachedblocks staycharged; oneuse receipts/suballocation no doublecharge");
 // One physical-free receipt cannot be spent by two competing phases.
 auto bank=Bank::create_pinned(pool,1024);auto op=bank->try_reserve_opaque(64);bank->set_coverage(Bank::Required);
 auto p=bank->try_acquire(512,D::Foreground);p.mark_materialized();auto credit=bank->retire_after_physical_free(std::move(p));
 std::atomic<int>wins{0};std::vector<std::thread>threads;
 for(int i=0;i<8;++i)threads.emplace_back([&,i]{auto loan=bank->try_consume(credit,512,i&1?D::Mtp:D::Quality);if(loan)++wins;});
 for(auto&t:threads){t.join();}
 assert(wins==1&&credit.remaining()==0&&bank->snapshot().used==64);
 threads.clear();for(int i=0;i<8;++i)threads.emplace_back([&]{for(int n=0;n<1000;++n){auto pending=bank->try_acquire(64,D::Decode);if(pending)assert(bank->snapshot().used<=1024);}});
 for(auto&t:threads){t.join();}
 assert(bank->snapshot().used==64&&bank->snapshot().peak<=1024);
 bank->shutdown();assert(!bank->try_acquire(1,D::Recovery)&&!bank->try_begin_stager());
 bank->retire_opaque_after_context_destroy(std::move(op));
 puts("PASS concurrentpreallocation andcompeting MTP/quality receipt: boundedaggregate andexactlyONE winner; shutdownallowsfreebutdeniesnew");
 auto bad=Bank::create_pinned(pool,1024);auto lost=bad->try_acquire(100,D::Foreground);lost.mark_materialized();lost.reset();
 assert(bad->snapshot().poisoned&&bad->snapshot().orphaned==100&&bad->snapshot().used==100);
 bad->pause(false);bad->set_coverage(Bank::Required);assert(!bad->try_acquire(1,D::Decode));
 auto lifetime_pool=luce::common::PinnedOwnerPool::create(1u<<20);std::weak_ptr<luce::common::PinnedOwnerPool>weak=lifetime_pool;
 auto lifetime=Bank::create_pinned(lifetime_pool,1024);auto held=lifetime->try_acquire(64,D::Decode);
 lifetime.reset();lifetime_pool.reset();assert(!weak.expired());held.reset();assert(weak.expired());
 // Growth requires fresh authority, and shrink cannot erase a pending or
 // physical ticket. Exercise randomized capacity/booking interleavings.
 auto dynamic=Bank::create_pinned(pool,1024);
 auto kept=dynamic->try_acquire(300,D::Decode);assert(kept);
 assert(!dynamic->resize_after_admission(299));
 assert(dynamic->resize_after_admission(512));
 assert(!dynamic->resize_after_admission(1100,587));
 assert(dynamic->resize_after_admission(1100,588));
 assert(dynamic->snapshot().pending==300&&dynamic->snapshot().used==300);
 kept.mark_materialized();
 assert(!dynamic->resize_after_admission(299));
 dynamic->retire_after_physical_free(std::move(kept),false);
 // Longer history with a smaller row class must release the old unused
 // promise BEFORE testing physical admission. No optional payload exists to
 // free, and preserving the old promise would otherwise wait forever.
 auto transition=Bank::create_pinned(pool,1024);
 auto resident=transition->try_acquire(300,D::Decode);assert(resident);
 resident.mark_materialized();
 auto deficit=[&] {const auto q=transition->snapshot();
   return luce::deepseek4::mtp_materialization_deficit(800,0,q.capacity-q.physical,100);};
 assert(deficit()>0);
 assert(transition->resize_after_admission(512));
 assert(deficit()==0 && transition->snapshot().physical==300);
 transition->retire_after_physical_free(std::move(resident),false);
 std::mt19937 rng(0xD541);
 for(int n=0;n<10000;++n) {
   auto ticket=dynamic->try_acquire(1+rng()%1024,D::Decode);
   const auto before=dynamic->snapshot();
   const size_t capacity=1+rng()%4096, grant=rng()%2048;
   const bool expected=capacity>=before.used &&
       (capacity<=before.capacity || capacity-before.capacity<=grant);
   assert(dynamic->resize_after_admission(capacity,grant)==expected);
   const auto after=dynamic->snapshot();
   assert(after.used==before.used&&after.physical==before.physical&&after.used<=after.capacity);
 }
 dynamic->shutdown();assert(!dynamic->resize_after_admission(8192,8192));
 puts("PASS prematurephysicalticketdrop FAILSCLOSED withoutcredit; pinnedmetadata outlivesbankfacade untilfinalticket");
}
