#include "deepseek4/deepseek4_prefill_plan.h"
#include "deepseek4/adaptive_prefill_policy.h"
#include <cassert>
#include "prefill/cone_error_budget.h"
#include <cstdint>
using namespace luce::common;
int main() {
 // Fairness/ownership stops never restart the dependency cone. The concrete
 // chunk schedule and incremental cache horizon remain bounded by each stop.
 for(int prompt:{65535,131071})for(int rows:{4096,8192}){
   const auto work=[&](int quantum){uint64_t total=0;int position=0;
     while(position<prompt){const int stop=ds41_prefill_quantum_endpoint(position,prompt,quantum);
       while(position<stop){const int count=ds41_stager_chunk_rows(position,stop,0,false,rows);
         const int endpoint=ds4_prefill_dependency_endpoint(stop,prompt,0,position);
         assert(endpoint==prompt && count<=rows && position+count<=stop);
         for(int layer=0;layer<40;++layer){const auto cone=ds4_prefill_layer_rows(endpoint,40,layer,20,128,true);
           const auto slice=ds4_prefill_bulk_suffix_slice(position,count,cone.first);
           if(!ds4_prefill_kv_only_band(layer,20,position,count,cone))total+=slice.count;}
         position+=count;}}
     return total;};
   assert(work(8192)==work(prompt));
   assert(work(8192)==uint64_t(prompt==65535?(rows==4096?1341528:1345624):(rows==4096?2652248:2656344)));
 }
 for(auto example:{std::pair<int,int>{8190,8190},{8192,8192},{8194,8188},{8200,8192}}){
   const int checkpoint=example.first;
   const int stop=ds4_prefill_checkpoint_scheduling_stop(0,65535,8192,checkpoint);
   assert(stop==example.second && stop<=8192 && stop>=6);
   const int required=ds4_prefill_next_required_endpoint(stop,65535,checkpoint,0).tokens;
   assert(required==checkpoint);
   if(stop<checkpoint)assert(checkpoint-stop>=6);
 }
 // A completed/earlier checkpoint and a checkpoint adjacent to the final
 // bulk boundary do not rewrite the ordinary scheduler stop.
 assert(ds4_prefill_checkpoint_scheduling_stop(8192,65535,16384,8190)==16384);
 assert(ds4_prefill_checkpoint_scheduling_stop(0,65535,8192,65534)==8192);
 // A promised8200 checkpoint straddles the8192 scheduler boundary: the
 // preceding owner captures8072..8192, then the next adds its final8 rows.
 assert(ds4_prefill_next_required_endpoint(8192,65535,8200,0).tokens==8200);
 assert(ds4_prefill_next_required_endpoint(16384,65535,8200,8192).tokens==65535);
 assert(ds4_prefill_dependency_endpoint(16384,65535,8200,8192)==8200);
 assert(ds4_prefill_next_required_endpoint(16384,65535,8200,8200).tokens==65535);
 assert(ds4_prefill_next_required_endpoint(8192,65535,8192,0).tokens==8192);
 assert(ds4_prefill_next_required_endpoint(8192,65535,4096,0).tokens==65535);
 assert(ds4_prefill_next_required_endpoint(8192,65535,16384,0).tokens==16384);
 assert(ds4_prefill_next_required_endpoint(8192,65535,65536,0).tokens==65535);
 assert(ds4_prefill_dependency_endpoint(8192,65535,4096,0)==4096);
 assert(ds4_prefill_dependency_endpoint(8192,65535,4096,4096)==65535);
 assert(ds4_prefill_completion_scope(8192,65535)==AdaptivePrefillCompletionScope::InternalContinuation);
 assert(ds4_prefill_completion_scope(65535,65535)==AdaptivePrefillCompletionScope::ReusablePrefix);
 // A peer decoder still bounds chronological chunks independently of the cone.
 assert(ds41_stager_chunk_rows(8192,16384,0,true,8192)==512);

    // Sweep checkpoint residues across multiple fairness quantum sizes.
    // Every promised checkpoint must be reachable without a sub-six-row
    // segment, and service intervals must stay inside the fairness ceiling.
    for (int quantum : {12,64,1024,8192})
      for (int checkpoint=6;checkpoint<=16378;checkpoint+=7) {
        int position=0; bool reached=false;
        while(position<16384) {
          const int nominal=ds41_prefill_quantum_endpoint(position,16384,quantum);
          const int stop=ds4_prefill_checkpoint_scheduling_stop(position,16384,nominal,checkpoint);
          assert(stop-position>=6 && stop<=nominal);
          if(checkpoint>position && checkpoint<=stop) {
            assert(checkpoint-position>=6);
            assert(checkpoint==stop || stop-checkpoint>=6);
            reached=true;
          }
          position=stop;
        }
        assert(reached);
      }

    for (int n : {6, 1024, 65536, 65553}) {
        int64_t full = 0, reduced = 0;
        for (int il = 0; il < 40; ++il) {
            const auto rows = ds4_prefill_layer_rows(n,40,il,19,128,true);
            const int64_t needed = std::min<int64_t>(n,128+int64_t(40-il)*127);
            const int expected = il > 19 ? int((n-needed)/64)*64 : 0;
            assert(rows.first == expected && rows.count == n-expected);
            assert(rows.first % 64 == 0);
            const auto canonical = ds4_prefill_layer_rows(n,40,il,19,128,false);
            assert(canonical.first == 0 && canonical.count == n);
            int covered = 0;
            for (int start=0; start<n; start+=512) {
                const auto slice = ds4_prefill_suffix_slice(start,std::min(512,n-start),rows.first);
                covered += slice.count;
                if (slice.count) assert(slice.first >= rows.first);
            }
            assert(covered == rows.count);
            full += canonical.count; reduced += rows.count;
        }
        if (n >= 65536) assert(reduced < full * 55 / 100);
    }
    const auto cutoff = ds4_prefill_layer_rows(65536,40,19,19,128,true);
    assert(ds4_prefill_kv_only_band(19,19,0,512,cutoff));
    assert(!ds4_prefill_kv_only_band(20,19,0,512,cutoff));
    assert(!ds4_prefill_kv_only_band(19,19,65024,512,cutoff));
    // The second GPU geometry retains real cropped suffixes while every
    // executed task stays on the >=512-row dense-Q8/F16 activation path.
    for (const auto segment : {Ds4PrefillSlice{0,2048}, Ds4PrefillSlice{0,1024}, Ds4PrefillSlice{1024,1024}}) {
        const int endpoint=segment.first+segment.count;
        for (int il=0;il<4;il++) {
            const auto cone=ds4_prefill_layer_rows(endpoint,4,il,1,256,true);
            const auto task=ds4_prefill_suffix_slice(segment.first,segment.count,cone.first);
            assert(task.count>=512);
            if(il>1)assert(task.count<segment.count);
        }
    }

    // Exact production failure: restored prefix 34115, 128-row chunk,
    // endpoint 34531. A late-layer cone begins at 34240: three rows.
    auto failing_cone=ds4_prefill_layer_rows(34531,40,39,20,128,true);
    auto thin=ds4_prefill_suffix_slice(34115,128,failing_cone.first);
    assert(thin.first==34240 && thin.count==3);
    auto grouped=ds4_prefill_bulk_suffix_slice(34115,128,failing_cone.first);
    assert(grouped.first==34237 && grouped.count==6);
    // Sweep all restored-position residues and chunk sizes, including the
    // public six-row minimum. Expansion must stay within the chunk and
    // already computed parent HC; empty cones remain empty.
    for(int swa : {128,256}) for(int end : {419,1024,34531})
      for(int il=21;il<40;++il) for(int residue=0;residue<64;++residue)
       for(int rows : {6,7,32,64,128,129,512}) {
        const int start=std::max(0,end-1024)+residue;
        auto cone=ds4_prefill_layer_rows(end,40,il,20,swa,true);
        auto parent=ds4_prefill_layer_rows(end,40,il-1,20,swa,true);
        auto exact=ds4_prefill_suffix_slice(start,rows,cone.first);
        auto bulk=ds4_prefill_bulk_suffix_slice(start,rows,cone.first);
        auto previous=ds4_prefill_bulk_suffix_slice(start,rows,parent.first);
        if(!exact.count) {assert(!bulk.count);continue;}
        assert(bulk.count>=6 && bulk.first>=start);
        assert(bulk.first+bulk.count==start+rows);
        assert(bulk.first<=exact.first && bulk.count>=exact.count);
        assert(previous.count && previous.first<=bulk.first);
        assert(bulk.count-exact.count<=5);
       }

    assert(cone_error_metrics({1.f,-1.f},{1.001f,-1.001f}).within_q8_budget());
    assert(!cone_error_metrics({1.f,-1.f},{1.015f,-1.015f}).within_q8_budget()); // NMSE
    std::vector<float> reference(1000,1.f), changed=reference;
    changed[0]+=0.021f;
    assert(!cone_error_metrics(reference,changed).within_q8_budget()); // peak error
    assert(!cone_error_metrics({0.f},{0.0001f}).within_q8_budget());
    assert(cone_error_metrics({0.f},{0.f}).within_q8_budget());
    assert(!cone_error_metrics({1.f},{NAN}).within_q8_budget());
    assert(!cone_error_metrics({1.f},{1.f,2.f}).within_q8_budget());

}
