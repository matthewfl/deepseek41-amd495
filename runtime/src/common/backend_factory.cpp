// DS4.1-only native backend factory for the standalone AMD495 runtime.
#include "backend_factory.h"
#include "backend_plan_internal.h"
#include "model_capabilities.h"
#include "deepseek4_backend.h"
#include <cstdio>
#include <utility>

namespace luce::common {
namespace {
std::unique_ptr<ModelBackend> construct_backend(const BackendPlan &plan) {
    if (!arch_is_deepseek4_family(plan.arch())) {
        std::fprintf(stderr, "[backend_factory] DS4.1 architecture required: %s\n",
                     plan.arch().c_str());
        return nullptr;
    }
    const auto &model = plan.model();
    const auto &placement = plan.placement();
    const auto &cache = plan.cache();
    const auto &speculation = plan.speculation();
    const auto &execution = plan.execution();
    if (placement.target.is_multi_device() || placement.remote_target_shard.enabled()) {
        std::fprintf(stderr, "[backend_factory] this runtime uses one local AMD495 device\n");
        return nullptr;
    }
    DeepSeek4BackendConfig cfg;
    cfg.model_path = model.path;
    cfg.mmproj_path = model.mmproj_path.value_or("");
    cfg.mmproj_gpu = model.mmproj_device ? model.mmproj_device->gpu : -1;
    cfg.draft_path = speculation.draft_path.value_or("");
    cfg.device = placement.target;
    cfg.draft_device = placement.draft;
    cfg.stream_fd = execution.stream_fd;
    cfg.max_ctx = placement.target.max_ctx;
    cfg.chunk = execution.chunk;
    cfg.expert_top_k = execution.expert_top_k;
    cfg.ds41_hilo_policy = execution.ds41_hilo_policy;
    cfg.fused_decode = execution.fused_decode;
    cfg.fused_verify_f16_kv = execution.fused_verify_f16_kv;
    cfg.expert_placement_path = execution.expert_placement;
    cfg.router_bias_path = execution.router_bias;
    cfg.protected_experts_path = execution.protected_experts;
    cfg.cluster = execution.cluster;
    cfg.prefill_mode = execution.prefill_mode;
    cfg.paged_attention = cache.paged_attention;
    cfg.max_concurrency = execution.max_concurrency;
    cfg.kv_pool_tokens = cache.kv_pool_tokens;

    auto backend = std::make_unique<DeepSeek4Backend>(std::move(cfg));
    if (!backend->init()) {
        std::fprintf(stderr, "[backend_factory] DeepSeek4Backend init failed\n");
        return nullptr;
    }
    return backend;
}
} // namespace

BackendPreparation prepare_backend(BackendArgs args, BackendAdmissionContext admission) {
    if (args.model_path.empty()) {
        return BackendPreparationFailure{
            BackendPreparationError::InvalidRequest, "model_path is empty", {}};
    }

    GgufModelInfo model = inspect_gguf_model_info(args.model_path.c_str());
    return detail::BackendPlanBuilder::resolve(std::move(args), std::move(admission),
                                               std::move(model), compiled_placement_backend());
}

std::unique_ptr<ModelBackend> create_backend(const BackendPlan &plan) {
    std::fprintf(stderr, "[backend_factory] detected arch=%s\n", plan.arch().c_str());
    return construct_backend(plan);
}

} // namespace luce::common
