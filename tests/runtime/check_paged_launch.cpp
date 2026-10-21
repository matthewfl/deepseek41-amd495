#include "common/feature_gate.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
int main(){
    BackendArgs args;
    args.paged_attention=true;args.max_concurrency=2;
    args.device.max_ctx=73728;args.ds4_prefill_mode=PrefillAttentionMode::Dense;
    BackendAdmissionContext admission;
    auto check=[&]{return check_feature_compatibility(args,admission,"deepseek41",PlacementBackend::Hip,PlacementBackend::Hip);};
    const auto error=check();
    if(!error.empty())std::fprintf(stderr,"normal adaptive paged preflight failed: %s\n",error.c_str());
    assert(error.empty()); // Normal launcher reaches adaptive backend capability checks.
    args.ds4_fused_decode=true;assert(!check().empty());args.ds4_fused_decode=false;
    args.draft_path="/unused/draft.gguf";assert(!check().empty());
}
