#include "deepseek4/deepseek4_prefill_plan.h"
#include <cassert>
#include "prefill/cone_error_budget.h"
#include <cstdint>
using namespace luce::common;
int main() {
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
