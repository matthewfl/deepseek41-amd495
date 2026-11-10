#include "common/feature_gate.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
int main() {
    BackendArgs args;
    args.paged_attention = true;
    args.max_concurrency = 2;
    args.device.max_ctx = 73728;
    args.ds4_prefill_mode = PrefillAttentionMode::Dense;
    BackendAdmissionContext admission;
    auto check = [&] {
        return check_feature_compatibility(args, admission, "deepseek41", PlacementBackend::Hip,
                                           PlacementBackend::Hip);
    };
    const auto error = check();
    if (!error.empty())
        std::fprintf(stderr, "normal adaptive paged preflight failed: %s\n", error.c_str());
    assert(error.empty()); // Normal launcher reaches adaptive backend capability checks.
    args.ds4_fused_decode = true;
    assert(!check().empty());
    args.ds4_fused_decode = false;
    args.draft_path = "/unused/draft.gguf";
    for (int slots : {2, 3, 4}) {
        args.max_concurrency = slots;
        assert(check().empty());
    }
    args.max_concurrency = 5;
    assert(!check().empty());
    args.max_concurrency = 2;
    args.draft_device.backend = PlacementBackend::Hip;
    args.draft_device.gpu = 1;
    assert(!check().empty());
    args.draft_device.gpu = 0;
    args.mmproj_path = "/unused/vision.gguf";
    assert(check().empty()); // Image-capable server retains MTP for text requests.
    args.draft_path.reset();
    assert(check().empty()); // Image requests themselves use AR.
    args.device.backend = PlacementBackend::Cuda;
    assert(!check_feature_compatibility(args, admission, "deepseek41", PlacementBackend::Cuda,
                                        PlacementBackend::Cuda).empty());
    args.device.backend = PlacementBackend::Hip;
    args.draft_path = "/unused/draft.gguf";
    args.mmproj_path.reset();
    args.cluster.size = 2;
    args.cluster.rank = 0;
    assert(!check().empty());
    args.cluster = {};
    args.expert_placement = "/unused/placement";
    assert(!check().empty());
    args.expert_placement.clear();
    admission.draft_residency = DraftResidencyPolicy::RequestScoped;
    assert(!check().empty());
    admission.draft_residency = DraftResidencyPolicy::Auto;
    args.ds4_fused_decode = true;
    assert(!check().empty());
    args.ds4_fused_decode = false;
    assert(check().empty());
    args.remote_draft.ipc_bin = "/unused/worker";
    assert(!check().empty());
    args.remote_draft = {};
    args.ddtree_mode = true;
    assert(!check().empty());
    args.ddtree_mode = false;
    assert(!check_feature_compatibility(args, admission, "deepseek4", PlacementBackend::Hip,
                                        PlacementBackend::Hip)
                .empty());
    assert(check().empty());
}
