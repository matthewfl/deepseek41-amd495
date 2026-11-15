#include "deepseek4/adaptive_prefill_policy.h"
#include "deepseek4/prefill_residual_policy.h"
#include <cassert>
#include <cstdio>
#include <cstdint>
#include <initializer_list>
using namespace luce::common;
int main(){
 // A long-context optional shape must not abort startup or hide smaller
 // proofs. Unexpected sizing failures must still fail closed.
 int proved=0, unavailable=0;
 for (uint64_t bytes : {100,101,80}) {
   if (ds41_prewarm_workspace_profile([&] {
         ds41_require_workspace_kernel_pool(bytes,100); ++proved;
       })) continue;
   ++unavailable;
 }
 assert(proved==2 && unavailable==1);
 bool propagated=false;
 try { ds41_prewarm_workspace_profile([] { throw std::runtime_error("invalid graph"); }); }
 catch (const std::runtime_error &) { propagated=true; }
 assert(propagated);
 // Optional-memory credit cannot leave a preferred profile retrying forever.
 // New bulk passes still reconsider the preferred rows after this transition.
 // Wide preferences must retain the other proved GEMM batch classes.
 assert(ds41_workspace_retry_rows(8192,1999)==0);
 assert(ds41_workspace_retry_rows(8192,2000)==4096);
 assert(ds41_workspace_retry_rows(4096,2000)==3072);
 assert(ds41_workspace_retry_rows(3072,2000)==2048);
 assert(ds41_workspace_retry_rows(2048,2000)==512);
 assert((ds41_workspace_row_candidates(8192)==std::vector<int>{8192,4096,3072,2048,512,256,128}));
 assert((ds41_workspace_row_candidates(4096)==std::vector<int>{4096,3072,2048,512,256,128}));
 assert((ds41_workspace_row_candidates(1280)==std::vector<int>{1280,512,256,128}));
 assert((ds41_workspace_row_candidates(128)==std::vector<int>{128}));

 assert(ds41_workspace_retry_rows(1280,1999)==0);
 assert(ds41_workspace_retry_rows(1280,2000)==512);
 assert(ds41_workspace_retry_rows(512,2000)==256);
 assert(ds41_workspace_retry_rows(256,2000)==128);
 assert(ds41_workspace_retry_rows(128,600000)==0);
 assert(ds41_workspace_preferred_rows(1280,128,2048,true,false)==2048);

 // A cold startup can admit only 128 rows before compact experts are ready.
 // That initial admission must not cap later, independently proven profiles.
 assert(ds41_workspace_preferred_rows(128,128,2048,true,false)==2048);
 assert(ds41_workspace_preferred_rows(128,128,2048,false,false)==128);
 assert(ds41_workspace_preferred_rows(128,128,0,true,false)==128);

 // Keep the affordable portion of an existing bank, including across a
 // cached smaller-row fallback. Release only the measured deficit unless
 // actual pressure or deliberate history reduction requires the minimum.
 assert(ds41_workspace_fallback_capacity(14000,12000,16384,32768,false,0)==14000);
 assert(ds41_workspace_fallback_capacity(14000,12000,16384,32768,false,100)==13900);
 assert(ds41_workspace_fallback_capacity(14000,12000,16384,32768,false,3000)==12000);
 assert(ds41_workspace_fallback_capacity(14000,12000,16384,32768,false,UINT64_MAX)==12000);
 assert(ds41_workspace_fallback_capacity(14000,12000,16384,32768,true,100)==12000);
 assert(ds41_workspace_fallback_capacity(14000,12000,16384,8192,false,0)==12000);
 bool invalid_fallback=false;
 try {(void)ds41_workspace_fallback_capacity(12000,14000,16384,32768,false,0);}
 catch(const std::invalid_argument &){invalid_fallback=true;}
 assert(invalid_fallback);

 // Two simultaneous cold agent prompts: once A's bulk work finishes, its
 // final row must run while B remains in bulk, even before a decoder exists.
 assert(ds41_stager_yield_to_gathered(true,false,false,true,false));
 assert(!ds41_stager_yield_to_gathered(true,false,false,false,false));
 assert(ds41_stager_yield_to_gathered(true,true,true,false,false));
 assert(!ds41_stager_yield_to_gathered(true,false,true,false,false));
 assert(!ds41_stager_yield_to_gathered(true,true,true,true,true));
 assert(!ds41_stager_yield_to_gathered(false,true,true,true,false));

 // Real serving regression: idle pressure reduced 1280 -> 512 -> 128,
 // after which even 26k prompts permanently stayed at 128 rows.
 for (int admitted : {128, 256, 512, 1280}) {
   assert(ds41_workspace_preferred_rows(1280, admitted, 2048, true, false) == 2048);
   assert(ds41_workspace_preferred_rows(1280, admitted, 2048, false, false) == admitted);
   assert(ds41_workspace_preferred_rows(1280, admitted, 256, true, false) == 256);
   assert(ds41_workspace_preferred_rows(1280, admitted, 256, false, false) == std::min(admitted,256));
   assert(ds41_workspace_preferred_rows(1280, admitted, 256, true, true) == 1280);
 }

 using luce::deepseek4::attempt_prefill_device_residual;
 constexpr size_t GiB=size_t(1)<<30;
 // A warm64K request can retain prior arenas and expose almost no native
 // headroom. Its admitted residual must still reach the mapped allocator.
 assert(attempt_prefill_device_residual(true,true,0,5*GiB,0));
 assert(attempt_prefill_device_residual(true,false,0,5*GiB,GiB));
 assert(attempt_prefill_device_residual(true,true,0,SIZE_MAX,0));
 assert(!attempt_prefill_device_residual(true,true,-1,5*GiB,8*GiB));
 assert(!attempt_prefill_device_residual(false,true,0,5*GiB,6*GiB));
 assert(attempt_prefill_device_residual(false,true,0,5*GiB,8*GiB));
 assert(!attempt_prefill_device_residual(false,false,0,5*GiB,8*GiB));
 assert(!attempt_prefill_device_residual(false,true,0,SIZE_MAX,SIZE_MAX));
AdaptivePrefillProfile p{true,true,true,true,true};assert(!ds41_stager_profile_error(p));
 p.gpu_hc=false;assert(ds41_stager_profile_error(p));p.gpu_hc=true;p.device_residual=false;assert(ds41_stager_profile_error(p));
 p.device_residual=true;p.dense=false;assert(ds41_stager_profile_error(p));p.dense=true;p.hybrid=true;assert(ds41_stager_profile_error(p));
 p.hybrid=false;p.images=true;assert(!ds41_stager_profile_error(p));
 puts("PASS profileguard BEFOREallocation including local image handoff");
 for (int maximum : {2048, 4096, 6144, 8192}) {
   for (int prefix : {64, 2049, 4097, 6145, 8193, 65553, 73727}) {
     for (int cut : {0, 6, 13, 2048, 8193, 60000}) {
       if (cut && (cut < 6 || cut > prefix - 6)) continue;
       for (bool decoders : {false, true}) {
         int position = 0;
         bool reached = cut == 0;
         while (position < prefix) {
           const int rows = ds41_stager_chunk_rows(position, prefix, cut, decoders, maximum);
           assert(rows >= 6 && rows <= (decoders ? std::min(maximum, 512) : maximum));
           position += rows;
           assert(position <= prefix);
           if (position == cut) reached = true;
         }
         assert(position == prefix && reached);
       }
     }
   }
   // Each short remainder is repaired while retaining the exact endpoint.
   for (int tail = 1; tail < 6; ++tail) {
     assert(ds41_stager_chunk_rows(0, maximum + tail, 0, false, maximum) ==
            maximum - (6 - tail));
     assert(ds41_stager_chunk_rows(0, 512 + tail, 0, true, maximum) ==
            512 - (6 - tail));
   }
 }
 for (int invalid : {-1, 0, 5, 8193, 2147483647}) {
   bool rejected = false;
   try { (void)ds41_stager_chunk_rows(0, 64, 0, false, invalid); }
   catch (const std::invalid_argument &) { rejected = true; }
   assert(rejected);
 }
 assert(ds41_stager_chunk_rows(0, 12, 0, false, 6) == 6);
 assert(ds41_stager_chunk_rows(0, 1024, 0, true, 256) == 256);
 // Decoder arrivals/departures may change the next band, never its endpoint.
 for (int maximum : {2048, 4096, 6144, 8192}) {
   int position = 0, bands = 0;
   while (position < 65553) {
     const bool decoders = (++bands % 3) != 0;
     const int rows = ds41_stager_chunk_rows(position, 65553, 60000, decoders, maximum);
     assert(rows >= 6 && rows <= (decoders ? 512 : maximum));
     position += rows;
   }
   assert(position == 65553);
 }
 for (int prefix : {64, 8193, 65553})
   assert(ds41_stager_chunk_rows(0, prefix, 0, false) ==
          ds41_stager_chunk_rows(0, prefix, 0, false, 8192));
 puts("PASS admitted ceilings, concurrent decoder cap, checkpoints and repaired tails");
}
