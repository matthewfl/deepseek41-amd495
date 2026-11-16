#include "deepseek4/paged_target_feature_layout.h"
#include "deepseek4/deepseek4_prefill_plan.h"
#include <cassert>
using namespace luce::common;
int main() {
    DeepSeek4PagedTargetCapturePlan p{{3, 1}, 128};
    auto layout = paged_target_feature_layout(p, 4, 8, 4, 128);
    assert(layout.columns == 16 && layout.window_bytes == 8192 && layout.hc_scratch_bytes == 16384);
    float hc[2 * 4 * 8], out[2 * 16]{};
    for (int t = 0; t < 2; ++t)
        for (int h = 0; h < 4; ++h)
            for (int d = 0; d < 8; ++d)
                hc[(t * 4 + h) * 8 + d] = float(100 * t + 10 * h + d);
    write_paged_hc_features(out, 16, 8, hc, 2, 8, 4);
    for (int t = 0; t < 2; ++t)
        for (int d = 0; d < 8; ++d) {
            assert(out[t * 16 + d] == 0);
            assert(out[t * 16 + 8 + d] == 100 * t + 15 + d);
        }
    for (int layer : {20, 36, 37, 38}) {
        auto cone = ds4_prefill_layer_rows(65536, 40, layer, 20, 128, true);
        assert(cone.first <= 65536 - 128);
        assert(!ds4_prefill_kv_only_band(layer, 20, 65536 - 8192, 8192, cone));
    }
    bool rejected = false;
    try {
        (void)paged_target_feature_layout({{1, 1}, 128}, 4, 8, 4, 128);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
    rejected = false;
    try {
        (void)paged_target_feature_layout({{1}, 129}, 4, 8, 4, 128);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    assert(rejected);
    auto owner = std::make_shared<int>(42);
    std::weak_ptr<int> weak = owner;
    DeepSeek4PagedTargetFeatures view{7, 2, 16, out, owner};
    owner.reset();
    assert(!weak.expired());
    assert(paged_target_feature_end(view) == 9);
    auto bad = view;
    bad.first_position = -1;
    bool invalid = false;
    try {
        (void)paged_target_feature_end(bad);
    } catch (const std::invalid_argument &) {
        invalid = true;
    }
    assert(invalid);
    bad = view;
    bad.first_position = INT64_MAX;
    invalid = false;
    try {
        (void)paged_target_feature_end(bad);
    } catch (const std::overflow_error &) {
        invalid = true;
    }
    assert(invalid);
    bad = {};
    assert(!paged_target_feature_end(bad));
    bad = view;
    bad.owner.reset();
    invalid = false;
    try {
        (void)paged_target_feature_end(bad);
    } catch (const std::invalid_argument &) {
        invalid = true;
    }
    assert(invalid);
    bad = {};
    view = {};
    assert(weak.expired());
    // Checkpoint512 -> endpoint518 retains old122 rows then appends six.
    std::vector<float> overlap(128 * 2);
    for (size_t t = 0; t < 128; ++t) {
        overlap[2 * t] = float(384 + t);
        overlap[2 * t + 1] = -float(384 + t);
    }
    assert(retain_paged_feature_overlap(overlap.data(), 2, 384, 128, 390) == 122);
    for (size_t t = 122; t < 128; ++t) {
        overlap[2 * t] = float(390 + t);
        overlap[2 * t + 1] = -float(390 + t);
    }
    for (size_t t = 0; t < 128; ++t) {
        assert(overlap[2 * t] == float(390 + t));
        assert(overlap[2 * t + 1] == -float(390 + t));
    }
    auto mutable_owner = std::make_shared<std::vector<float>>(8);
    DeepSeek4PagedTargetFeatureWindow window{4, 2, mutable_owner->data(), mutable_owner};
    DeepSeek4PagedTargetFeatures tail;
    for (int64_t t = 0; t < 7; ++t) {
        float row[2] = {float(t), -float(t)};
        tail = append_paged_target_feature(window, tail, t, row);
    }
    assert(tail.first_position == 3 && tail.rows == 4 && *paged_target_feature_end(tail) == 7);
    for (size_t t = 0; t < 4; ++t)
        assert(tail.data[2 * t] == float(3 + t));
    float discontinuous[2] = {12, -12};
    tail = append_paged_target_feature(window, tail, 12, discontinuous);
    assert(tail.first_position == 12 && tail.rows == 1 && *paged_target_feature_end(tail) == 13);
    // Final feature window straddles an ordinary scheduler boundary. Carry its
    // committed prefix internally, without claiming a complete reusable tail.
    std::vector<float> partial(128*2);
    for(int row=0;row<64;++row){partial[row*2]=float(8128+row);partial[row*2+1]=-partial[row*2];}
    std::vector<size_t> counts{64,64};
    assert(ds4_prefill_continuation_feature_rows(counts,128)==64);
    assert(ds4_prefill_continuation_feature_rows({64,63},128)==0);
    assert(ds4_prefill_continuation_feature_rows({},128)==0);
    assert(ds4_prefill_continuation_feature_rows({129,129},128)==0);
    std::vector<float> resumed=partial;
    // Same global endpoint/window: next begin restores exactly64 old rows.
    assert(retain_paged_feature_overlap(resumed.data(),2,8128,64,8128)==64);
    for(int row=64;row<128;++row){resumed[row*2]=float(8128+row);resumed[row*2+1]=-resumed[row*2];}
    assert(ds4_prefill_continuation_feature_rows({128,128},128)==128);
    for(int row=0;row<128;++row)assert(resumed[row*2]==float(8128+row));
    // Explicit checkpoint8200: window8072..8200 crosses an owner yield8192.
    assert(ds4_prefill_continuation_feature_rows({120,120},128)==120);
    std::vector<float> checkpoint_window(128);
    for(int row=0;row<120;++row)checkpoint_window[row]=float(8072+row);
    assert(retain_paged_feature_overlap(checkpoint_window.data(),1,8072,120,8072)==120);
    for(int row=120;row<128;++row)checkpoint_window[row]=float(8072+row);
    for(int row=0;row<128;++row)assert(checkpoint_window[row]==float(8072+row));
    // Cancellation/slot reuse discards internal evidence; mismatched partial
    // capture must never become a public complete window.
    partial.clear();counts.clear();assert(ds4_prefill_continuation_feature_rows(counts,128)==0);

}
