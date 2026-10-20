// luce_server — native C++ HTTP server for luce::common.
//
// Owns the target ModelBackend directly, while optional draft/PFlash IPC
// paths can be used for mixed-backend placement. Benefits:
//   - Immediate client-disconnect cancellation (via send() failure)
//   - Lower latency (no IPC overhead)
//   - Single binary deployment
//
// Usage:
//   luce_server <model.gguf> [--draft <draft.gguf>] [--port 8080]
//                              [--host 0.0.0.0] [--max-ctx 131072]
//                              [--max-tokens 4096] [--target-device auto:0]

#include "http_server.h"
#include "admission.h"
#include "chat_template.h"
#include "model_card.h"
#include "common/backend_factory.h"
#include "cluster/cluster_config.h"
#include "cluster/cluster_head_backend.h"
#include "cluster/cluster_worker_main.h"
#include "common/chain_rollback_policy.h"
#include "common/gguf_inspect.h"
#include "common/layer_split_utils.h"
#include "common/model_capabilities.h"
#include "common/moe_routing_collector.h"
#include "common/moe_hybrid_routing_stats.h"
#include "common/platform_env.h"
#include "common/peer_access.h"
#include "common/specla_mode.h"
#include "engine/luce_engine.h"
#include "placement/pflash_placement.h"
#include "pflash/pflash_selection.h"
#include "placement/draft_residency.h"
#include "placement/device_select.h"
#include "kvflash_pager.h"
#include "kv_quant.h"

#include <filesystem>
#include <algorithm>
#include <cerrno>
#include <charconv>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

using namespace luce::common;

// Global server pointer for signal handling.
static HttpServer *g_server = nullptr;

static void signal_handler(int sig) {
    (void)sig;
    if (g_server) {
        g_server->request_stop();
    }
}

static void print_usage(const char *prog) {
    std::fprintf(stderr,
                 "Usage: %s model.gguf [--host ADDRESS] [--port PORT]\n"
                 "  --max-ctx N        Context capacity\n"
                 "  --chunk N          Prefill chunk size (6..8192)\n"
                 "  --max-concurrency N  Active sequences (1..4; qualification pending)\n"
                 "Use scripts/serve.sh with config/local.toml for the supported launch.\n",
                 prog);
}

// Own everything borrowed by a model's HTTP/scheduler context. Shutdown must
// join the worker and client users before releasing backend or tokenizer state.
struct LoadedModel {
    Tokenizer tokenizer;
    Tokenizer drafter_tokenizer;
    std::unique_ptr<luce::engine::LuceEngine> engine;
    MoeRoutingCollector routing_collector;
    std::unique_ptr<HttpServer> server;
    bool freq_tracking = false;

    ~LoadedModel() {
        server.reset();
        if (!engine)
            return;
        ModelBackend &backend = engine->backend();
        if (freq_tracking) {
            if (const auto *stats = backend.get_routing_stats()) {
                stats->print_freq_analysis();
            } else {
                std::fprintf(
                    stderr, "[server] --freq: no routing stats available (model may not be MoE)\n");
            }
        }
        if (routing_collector.is_open()) {
            backend.set_routing_collector(nullptr);
            routing_collector.close();
        }
        // engine destruction owns backend shutdown: ~LuceEngine joins the
        // serving thread (already stopped by server.reset() above), then the
        // concrete backend destructor performs shutdown().
    }
};

struct ModelOptions {
    BackendArgs bargs;
    ServerConfig sconfig;
    std::string cache_type_k; // explicit --cache-type-k override
    std::string cache_type_v; // explicit --cache-type-v override
    bool fast_rollback_forced_off = false;
    bool target_split_fast_rollback_cli = false;
    bool target_device_auto = false;     // --target-device auto
    bool target_device_from_env = false; // the device came from LUCE_TARGET_DEVICE
    bool draft_device_set = false;       // --draft-device given explicitly
    bool pflash_threshold_set = false;   // --prefill-threshold given explicitly
    bool pflash_ratio_set = false;       // --prefill-keep-ratio or --prefill-curve given explicitly
    std::optional<DevicePlacement> expert_device; // --expert-device

    // Track which thinking-budget tunables the operator set via CLI.
    // Those values win over the model card (spec §3.1: "Explicit CLI
    // flag" is the first source in the resolution order). Anything not
    // overridden is taken from the resolved ModelCard after backend load.
    struct CliOverrides {
        bool think_max_tokens = false;
        bool default_max_tokens = false;
        bool hard_limit_reply_budget = false;
        bool effort_low = false;
        bool effort_medium = false;
        bool effort_high = false;
        bool effort_x_high = false;
        bool effort_max = false;
    } cli_set;

    // Keep process-wide options inert until the selected model is loaded.
    std::string adaptive_experts_tau;
    std::string kvflash_pool, kvflash_policy, kvflash_tau;

    // Track whether the operator passed the legacy --max-tokens alias.
    // When set and --default-max-tokens is NOT also passed, --max-tokens
    // wins over the model card for default_max_tokens (it was a documented
    // CLI flag before the thinking-budget v2 work, and shipped deployments
    // rely on it actually capping output).
    bool legacy_max_tokens_set = false;
    int legacy_max_tokens_val = 0;
};

// Native arguments are the narrow transport for the validated project config.
// Model arithmetic and backend selection are fixed by the AMD495 implementation.
static int parse_model_options(int argc, char **argv, ModelOptions &model) {
    if (argc < 2 || argv[1][0] == '-') {
        print_usage(argv[0]);
        return 2;
    }
    auto &backend = model.bargs;
    auto &server = model.sconfig;
    backend.model_path = argv[1];
    parse_placement_device("hip:0", backend.device);
    backend.ds4_prefill_mode = PrefillAttentionMode::Dense;
    backend.ds4_prefill_mode_set = true;
    server.model_name = "ds41";
    server.disk_cache_dir.clear();
    server.disk_cache_policy = DiskPrefixCachePolicy{};
    server.prefix_cache_cap = 0;
    auto integer = [](const std::string &value, int &out, int low, int high) {
        const auto result = std::from_chars(value.data(), value.data() + value.size(), out);
        return result.ec == std::errc{} && result.ptr == value.data() + value.size() &&
               out >= low && out <= high;
    };
    for (int i = 2; i < argc; ++i) {
        const std::string key = argv[i];
        if (i + 1 >= argc) {
            std::fprintf(stderr, "[server] missing value for %s\n", key.c_str());
            return 2;
        }
        const std::string value = argv[++i];
        bool valid = false;
        if (key == "--host") {
            server.host = value;
            valid = !value.empty();
        } else if (key == "--port") {
            valid = integer(value, server.port, 1, 65535);
        } else if (key == "--max-ctx") {
            valid = integer(value, backend.device.max_ctx, 128, 1048576);
            server.max_ctx = backend.device.max_ctx;
        } else if (key == "--chunk") {
            valid = integer(value, backend.chunk, 6, 8192);
            backend.chunk_set = true;
        } else if (key == "--max-concurrency") {
            valid = integer(value, backend.max_concurrency, 1, 4);
        } else if (key == "--target-device") {
            valid = value == "hip:0";
        } else if (key == "--ds4-prefill") {
            valid = value == "dense";
        } else if (key == "--prefix-cache-slots") {
            // New paged reuse is not integrated. Do not expose an unqualified mode.
            valid = value == "0";
        } else if (key == "--disk-prefix-cache") {
            valid = value == "off";
            parse_disk_prefix_cache_policy("off", server.disk_cache_policy);
        }
        if (!valid) {
            std::fprintf(stderr, "[server] unsupported option/value: %s %s\n", key.c_str(),
                         value.c_str());
            return 2;
        }
    }
    if (backend.chunk > backend.device.max_ctx) {
        std::fprintf(stderr, "[server] chunk must not exceed context\n");
        return 2;
    }
    backend.paged_attention = backend.max_concurrency > 1;
    return 0;
}

static double bytes_to_gib(uint64_t bytes) { return (double)bytes / (1024.0 * 1024.0 * 1024.0); }

// The KV cache a model block's context needs on its GPU, with its cache-type
// flags (already validated) as overrides; 0 when the family is not estimated.
static uint64_t model_kv_cache_bytes(const ModelOptions &model) {
    auto override_type = [](const std::string &name) {
        return name.empty() ? GGML_TYPE_COUNT : luce::parse_kv_type(name.c_str());
    };
    return gguf_kv_cache_bytes(model.bargs.model_path, model.bargs.device.max_ctx,
                               override_type(model.cache_type_k),
                               override_type(model.cache_type_v));
}

// The placement `--target-device auto` picks for a model: availability over
// live device state, and the architecture's multi-GPU technique. A launch
// profile is a recipe qualified for one topology, so with one auto only picks
// the device.
static AutoPlacement plan_auto_placement(const std::vector<GpuDeviceInfo> &devices,
                                         const BackendArgs &args, uint64_t model_bytes,
                                         uint64_t kv_bytes, bool allow_multi_gpu) {
    const std::string arch = inspect_gguf_model_info(args.model_path.c_str()).arch;
    AutoPlacementRequest request;
    request.model_bytes = model_bytes;
    request.kv_bytes = kv_bytes;
    request.technique =
        allow_multi_gpu ? auto_multi_gpu_technique(arch, args) : MultiGpuTechnique::None;
    request.can_offload = arch_has_expert_offload(arch);
    request.paged_expert_parallel = args.paged_attention;
    return choose_auto_placement(devices, request);
}

static std::string auto_placement_devices(const AutoPlacement &placement) {
    const char *backend = placement_backend_name(compiled_placement_backend());
    std::string out;
    for (int gpu : placement.gpus) {
        out += std::string(out.empty() ? "" : ",") + backend + ":" + std::to_string(gpu);
    }
    return out;
}

// --target-device auto: bind the model block to the placement the policy picks.
static bool resolve_auto_target_device(ModelOptions &model) {
    const std::vector<GpuDeviceInfo> devices = enumerate_gpu_devices(/*query_free=*/true);
    const uint64_t model_bytes = gguf_model_bytes(model.bargs.model_path);
    if (model_bytes == 0) {
        std::fprintf(stderr, "[server] --target-device auto: cannot read model %s\n",
                     model.bargs.model_path.c_str());
        return false;
    }
    // One sequence at --max-ctx must fit; paged serving sizes its pool from
    // whatever memory is left.
    const uint64_t kv_bytes = model_kv_cache_bytes(model);
    for (const GpuDeviceInfo &device : devices) {
        std::fprintf(stderr, "[server] --target-device auto: %s:%d (%s, %s) %.1f GiB free%s%s\n",
                     placement_backend_name(compiled_placement_backend()), device.index,
                     device.name.c_str(), device.arch.c_str(),
                     bytes_to_gib(auto_device_capacity(device)), device.busy ? ", busy: " : "",
                     device.busy_by.c_str());
    }
    const AutoPlacement placement = plan_auto_placement(devices, model.bargs, model_bytes, kv_bytes,
                                                        /*allow_multi_gpu=*/false);
    if (placement.gpus.empty()) {
        std::fprintf(stderr, "[server] --target-device auto: %s (%.1f GiB model + %.1f GiB KV)\n",
                     placement.reason.c_str(), bytes_to_gib(model_bytes), bytes_to_gib(kv_bytes));
        return false;
    }
    DevicePlacement &target = model.bargs.device;
    const PlacementBackend backend = compiled_placement_backend();
    target.backend = backend;
    target.gpu = placement.gpus[0];
    if (placement.technique == MultiGpuTechnique::LayerSplit) {
        target.split_mode = TargetSplitMode::Layer;
        target.layer_split_gpus = placement.gpus;
        target.layer_split_backends.assign(placement.gpus.size(), backend);
        target.layer_split_weights = placement.layer_weights;
    } else if (placement.technique == MultiGpuTechnique::ExpertParallel) {
        DevicePlacement expert;
        expert.backend = backend;
        expert.gpu = placement.gpus[1];
        model.expert_device = expert;
        // The routed-expert join copies between the two GPUs every layer.
        target.peer_access = true;
    }
    std::fprintf(stderr,
                 "[server] --target-device auto: %s on %s for a %.1f GiB model + %.1f GiB KV at %d "
                 "tokens: %s\n",
                 multi_gpu_technique_name(placement.technique),
                 auto_placement_devices(placement).c_str(), bytes_to_gib(model_bytes),
                 bytes_to_gib(kv_bytes), target.max_ctx, placement.reason.c_str());
    return true;
}

// After a failed load on a fixed device, name the device auto would pick when
// the fixed one is too small for the model and a different one is available.
static void print_target_device_hint(const std::string &model_path, const DevicePlacement &target,
                                     uint64_t kv_bytes) {
    if (target.is_multi_device())
        return;
    const std::vector<GpuDeviceInfo> devices = enumerate_gpu_devices();
    const uint64_t model_bytes = gguf_model_bytes(model_path);
    if (devices.size() < 2 || model_bytes == 0)
        return;
    if (target.gpu < 0 || (size_t)target.gpu >= devices.size())
        return;
    const GpuDeviceInfo &current = devices[(size_t)target.gpu];
    if (current.total_bytes >= auto_device_required_bytes(model_bytes, kv_bytes))
        return;
    const AutoDeviceChoice choice = choose_auto_target_device(devices, model_bytes, kv_bytes);
    if (choice.index < 0 || choice.index == target.gpu)
        return;
    const GpuDeviceInfo &better = devices[(size_t)choice.index];
    const char *backend = placement_backend_name(compiled_placement_backend());
    std::fprintf(stderr,
                 "[server] hint: the %.1f GiB model is too large for %s:%d (%s, %.1f GiB). "
                 "%s:%d (%s, %s, %.1f GiB) is the better fit: pass --target-device %s:%d "
                 "or --target-device auto (see --list-devices).\n",
                 bytes_to_gib(model_bytes), backend, target.gpu, current.name.c_str(),
                 bytes_to_gib(current.total_bytes), backend, choice.index, better.name.c_str(),
                 better.arch.c_str(), bytes_to_gib(better.total_bytes), backend, choice.index);
}

// --expert-device: in-process expert parallelism. For DeepSeek4 the flag is the
// command-line spelling of LUCE_DS4_MOE_TP=1 LUCE_DS4_MOE_TP_INPROC=1
// LUCE_DS4_MOE_TP_GPU=<n> LUCE_DS4_MOE_TP_BACKEND=<backend>; Qwen3.8-Flash-Next
// (qwen4exp) reads it from the backend plan.
static bool apply_expert_device(const DevicePlacement &expert, const BackendPlan &plan) {
    const DevicePlacement &target = plan.placement().target;
    const bool qwen4exp = plan.arch() == "qwen4exp";
    if (!luce::common::arch_is_deepseek4_family(plan.arch()) && !qwen4exp) {
        std::fprintf(stderr,
                     "[server] --expert-device is only valid for DeepSeek V4 / V4.1 and "
                     "Qwen3.8-Flash-Next models "
                     "(detected '%s')\n",
                     plan.arch().c_str());
        return false;
    }
    if (target.is_multi_device() || plan.placement().remote_target_shard.enabled()) {
        std::fprintf(stderr, "[server] --expert-device requires one local --target-device\n");
        return false;
    }
    const PlacementBackend compiled = compiled_placement_backend();
    const PlacementBackend target_backend =
        target.backend == PlacementBackend::Auto ? compiled : target.backend;
    const PlacementBackend expert_backend =
        expert.backend == PlacementBackend::Auto ? compiled : expert.backend;
    if (expert_backend == target_backend && expert.gpu == target.gpu) {
        std::fprintf(stderr, "[server] --expert-device must differ from the target device\n");
        return false;
    }
    if (qwen4exp)
        return true;
    const std::string gpu = std::to_string(expert.gpu);
    set_environment_variable("LUCE_DS4_MOE_TP", "1", true);
    set_environment_variable("LUCE_DS4_MOE_TP_INPROC", "1", true);
    set_environment_variable("LUCE_DS4_MOE_TP_GPU", gpu.c_str(), true);
    set_environment_variable("LUCE_DS4_MOE_TP_BACKEND", placement_backend_name(expert_backend),
                             true);
    return true;
}

static int load_model(ModelOptions &model, LoadedModel &loaded, bool multi_model) {
    auto &bargs = model.bargs;
    auto &sconfig = model.sconfig;
    auto &cache_type_k = model.cache_type_k;
    auto &cache_type_v = model.cache_type_v;
    auto &fast_rollback_forced_off = model.fast_rollback_forced_off;
    auto &target_split_fast_rollback_cli = model.target_split_fast_rollback_cli;
    auto &cli_set = model.cli_set;
    auto &legacy_max_tokens_set = model.legacy_max_tokens_set;
    auto &legacy_max_tokens_val = model.legacy_max_tokens_val;
    if (fast_rollback_forced_off) {
        bargs.fast_rollback = false;
        target_split_fast_rollback_cli = false;
        // This is the global rollback kill switch, including an externally
        // supplied layer-split opt-in.
        unset_environment_variable("LUCE_SPLIT_FAST_ROLLBACK");
    } else if (target_split_fast_rollback_cli) {
        if (!bargs.device.is_layer_split()) {
            std::fprintf(stderr, "[server] --target-split-fast-rollback requires "
                                 "--target-devices with at least two local devices\n");
            return 2;
        }
        if (bargs.device.is_mixed_layer_split() || bargs.remote_target_shard.enabled()) {
            std::fprintf(stderr, "[server] --target-split-fast-rollback supports only local "
                                 "same-backend target splits\n");
            return 2;
        }
        set_environment_variable("LUCE_SPLIT_FAST_ROLLBACK", "1", true);
    }

    // Resolve documented environment defaults before factory preparation so
    // compatibility warnings describe the effective backend configuration.
    // An explicit --draft-swa value continues to take precedence.
    if (bargs.draft_swa_window == 0) {
        if (const char *e = std::getenv("LUCE_DRAFT_SWA")) {
            bargs.draft_swa_window = std::atoi(e);
        }
    }

    if (model.target_device_auto && !resolve_auto_target_device(model)) {
        return 1;
    }
    bargs.draft_device = resolve_draft_placement(bargs.draft_device, model.draft_device_set,
                                                 bargs.device, model.target_device_auto);

    // Explicit --cache-type-* overrides enter the request here; the qwen35
    // env/default resolution runs inside prepare_backend() once the model
    // architecture is known. Other families still consume their env vars.
    if (!cache_type_k.empty())
        bargs.cache_type_k = luce::parse_kv_type(cache_type_k.c_str());
    if (!cache_type_v.empty())
        bargs.cache_type_v = luce::parse_kv_type(cache_type_v.c_str());

    // Ask the factory to resolve model/placement facts and apply its feature
    // admission policy before any setup work. server_main only maps the
    // categorized result to the existing process exit convention.
    bargs.routing_stats_requested = sconfig.freq_tracking || !sconfig.collect_routing_path.empty();

    // ── Expert-parallel cluster: structural validation, RCCL environment.
    // The request descriptor the head broadcasts carries no prefix-cache
    // restore points and snapshots are not shipped between ranks, so every
    // snapshot cache stays off on a cluster rank.
    const luce::cluster::ClusterConfig cluster_cfg = bargs.cluster;
    if (cluster_cfg.enabled() || cluster_cfg.rank >= 0) {
        if (!cluster_cfg.enabled()) {
            std::fprintf(stderr, "[server] --cluster-rank requires --cluster-size\n");
            return 2;
        }
        const std::string cluster_error = cluster_cfg.validate();
        if (!cluster_error.empty()) {
            std::fprintf(stderr, "[server] %s\n", cluster_error.c_str());
            return 2;
        }
        sconfig.prefix_cache_cap = 0;
        sconfig.prefill_cache_cap = 0;
        sconfig.disk_cache_dir.clear();
        sconfig.disk_cache_policy.mode = DiskPrefixCacheMode::Off;
        const int n_env = luce::cluster::export_rccl_environment(cluster_cfg);
        std::fprintf(
            stderr,
            "cluster: rank %d/%d head=%s:%d iface=%s hca=%s placement=%s "
            "(gid=%d shared_expert=%s allreduce=%s timeout=%u ms; %d NCCL vars exported)\n",
            cluster_cfg.rank, cluster_cfg.size, cluster_cfg.head_host.c_str(),
            cluster_cfg.head_port,
            cluster_cfg.ifname.empty() ? "(env)" : cluster_cfg.ifname.c_str(),
            cluster_cfg.ib_hca.empty() ? "(env)" : cluster_cfg.ib_hca.c_str(),
            cluster_cfg.placement_source == luce::cluster::PlacementSource::File
                ? cluster_cfg.placement_file.c_str()
                : luce::cluster::placement_source_name(cluster_cfg.placement_source),
            cluster_cfg.gid_index,
            luce::cluster::shared_expert_mode_name(cluster_cfg.shared_expert),
            luce::cluster::allreduce_dtype_name(cluster_cfg.allreduce_dtype),
            cluster_cfg.timeout_ms, n_env);
    }

    BackendAdmissionContext backend_admission;
    backend_admission.pflash_enabled = sconfig.pflash_mode != ServerConfig::PflashMode::OFF;
    backend_admission.pflash_drafter_configured = !sconfig.pflash_drafter_path.empty();
    backend_admission.draft_residency = sconfig.draft_residency;
    // Fixed pools are known incompatibilities before model setup. Automatic
    // sizing needs the backend's real VRAM budget; if it produces a live pool,
    // the backend rejects the pairing after sizing.
    const char *kvflash_config = std::getenv("LUCE_KVFLASH");
    backend_admission.kvflash = kvflash_fixed_pool_requested(kvflash_config) ? KvFlashRequest::Fixed
                                : kvflash_pool_requested(kvflash_config)     ? KvFlashRequest::Auto
                                                                             : KvFlashRequest::Off;
    BackendPreparation backend_preparation = prepare_backend(std::move(bargs), backend_admission);
    if (const auto *failure = std::get_if<BackendPreparationFailure>(&backend_preparation)) {
        for (const std::string &warning : failure->warnings) {
            std::fprintf(stderr, "[server] warning: %s\n", warning.c_str());
        }
        std::fprintf(stderr, "[server] %s\n", failure->message.c_str());
        return failure->error == BackendPreparationError::FeatureCompatibility ? 2 : 1;
    }
    BackendPlan backend_plan = std::get<BackendPlan>(std::move(backend_preparation));
    // Options that parsed cleanly but do nothing on this model. Reported up
    // front so they are visible before the backend's own startup chatter.
    for (const std::string &warning : backend_plan.warnings()) {
        std::fprintf(stderr, "[server] warning: %s\n", warning.c_str());
    }
    // All later reporting and serving setup reads the same grouped,
    // normalized snapshot that backend construction consumes.
    const BackendPlan::Model &backend_model = backend_plan.model();
    const BackendPlan::Placement &backend_placement = backend_plan.placement();
    const BackendPlan::Cache &backend_cache = backend_plan.cache();
    const BackendPlan::Speculation &backend_speculation = backend_plan.speculation();
    const BackendPlan::Execution &backend_execution = backend_plan.execution();
    const std::string &arch = backend_plan.arch();
    if (multi_model && !backend_cache.paged_attention && !arch_is_deepseek4_family(arch) &&
        arch != "qwen35") {
        std::fprintf(
            stderr,
            "[server] model '%s': single-request routing currently supports Qwen and DeepSeek4; "
            "use --max-concurrency for a supported batched model\n",
            sconfig.model_name.c_str());
        return 2;
    }
    if (target_split_fast_rollback_cli && arch != "qwen35") {
        std::fprintf(stderr,
                     "[server] --target-split-fast-rollback is only supported for "
                     "qwen35 targets (detected '%s')\n",
                     arch.c_str());
        return 2;
    }

    // Continuous Qwen serving supports copied in-memory prefix checkpoints:
    // restore allocates fresh pages and scatters logical K/V through the new
    // sequence's block table. Checkpoints that leave RAM go to the disk
    // session cache (the scheduler writes and reads them). Exact-prefill
    // snapshots still use the classic single-sequence format and remain
    // disabled in paged mode; single-sequence paged serving keeps no
    // snapshots at all, so it has no disk cache either.
    // This rewrites ServerConfig rather than rejecting the launch, which is
    // why it lives here and not in the gate.
    if (backend_cache.paged_attention) {
        if (backend_execution.max_concurrency > 1 && sconfig.prefix_cache_cap > 0) {
            std::fprintf(stderr,
                         "[server] concurrent paged serving enables copied in-memory "
                         "prefix checkpoints and %s; the full-prefill cache stays disabled\n",
                         sconfig.disk_cache_dir.empty() ? "no disk cache (off)"
                                                        : "the disk session cache");
        } else {
            std::fprintf(stderr,
                         "[server] %s: prefix checkpoints and the disk cache are "
                         "disabled\n",
                         backend_execution.max_concurrency > 1
                             ? "concurrent paged serving without prefix slots"
                             : "single-sequence --paged-attention");
            sconfig.prefix_cache_cap = 0;
            sconfig.disk_cache_dir.clear();
            sconfig.disk_cache_policy.mode = DiskPrefixCacheMode::Off;
        }
        sconfig.prefill_cache_cap = 0;
    }
    // Every concurrent engine takes its prefix checkpoints from the scheduler:
    // paged engines copy pages, qwen4exp copies full-cache snapshots. Both use
    // the concurrent budget and no single-sequence superseded pruning.
    sconfig.concurrent_prefix_cache =
        backend_execution.max_concurrency > 1 && sconfig.prefix_cache_cap > 0;

    if (sconfig.agent_turn_cache && backend_cache.paged_attention) {
        std::fprintf(stderr, "[server] --agent-turn-cache is not yet supported with "
                             "--paged-attention or --max-concurrency\n");
        return 2;
    }
    if (sconfig.agent_turn_cache && sconfig.prefix_cache_cap <= 0) {
        std::fprintf(stderr,
                     "[server] --agent-turn-cache requires an enabled inline prefix cache\n");
        return 2;
    }

    // Sync max_ctx: if --max-ctx was not provided, use the backend's default.
    // This prevents the HTTP server from accepting prompts larger than the
    // KV cache the backend actually allocates.
    if (sconfig.max_ctx <= 0) {
        sconfig.max_ctx = backend_placement.target.max_ctx;
    }
    const PFlashDrafterPlacement pflash_placement = resolve_pflash_drafter_placement(
        backend_placement.target, backend_placement.draft, backend_placement.remote_draft,
        sconfig.pflash_mode != ServerConfig::PflashMode::OFF);
    sconfig.pflash_drafter_gpu = pflash_placement.drafter_gpu;
    sconfig.pflash_remote_drafter = pflash_placement.remote_drafter;
    sconfig.pflash_remote = pflash_placement.remote;
    if (sconfig.pflash_remote_drafter && backend_execution.max_concurrency > 1 &&
        arch == "qwen35") {
        std::fprintf(stderr,
                     "[server] PFlash with --max-concurrency > 1 needs an in-process drafter "
                     "(the IPC drafter is single-request only)\n");
        return 2;
    }

    // ── Apply environment defaults ─────────────────────────────────────
    // --freq / --collect-routing: enable routing stats via env vars that
    // the backends already check. This ensures both laguna and qwen35moe
    // allocate their routing_stats_ so we can print freq analysis at shutdown.
    if (sconfig.freq_tracking || !sconfig.collect_routing_path.empty()) {
        // Enable routing stats on all MoE backends. An explicit CLI flag must
        // guarantee stats are allocated, but overwrite=false would leave a
        // pre-existing EMPTY env var in place — and the backends treat an empty
        // path as "disabled", so --freq/--collect-routing would silently no-op.
        // Force the value when unset or empty; preserve a non-empty user path.
        auto ensure_stats_env = [](const char *name, const char *val) {
            const char *cur = std::getenv(name);
            if (!cur || cur[0] == '\0')
                set_environment_variable(name, val, true);
        };
        ensure_stats_env("LUCE_QWEN35MOE_RUNTIME_STATS_OUT", "/dev/null");
        ensure_stats_env("LUCE_LAGUNA_NEXT_PLACEMENT_OUT", "/dev/null");
    }

    // Monolithic Qwen owns its KV overrides, including allocation/budgeting.
    // DS4 has a family-specific cache layout and never consumed these flags.
    if (arch == "qwen35" && !backend_placement.target.is_multi_device()) {
        cache_type_k = luce::kv_type_name(backend_cache.cache_type_k);
        cache_type_v = luce::kv_type_name(backend_cache.cache_type_v);
    } else if (arch_is_deepseek4_family(arch)) {
        if (!cache_type_k.empty() || !cache_type_v.empty()) {
            std::fprintf(stderr,
                         "[server] model '%s': --cache-type-k/v are ignored by DeepSeek4's fixed "
                         "cache layout\n",
                         sconfig.model_name.c_str());
        }
        cache_type_k = cache_type_v = "fixed (deepseek4)";
    } else {
        // Preserve existing single-model architectures and remote-shard launches.
        // These paths cannot participate in multi-model paged serving.
        if (!cache_type_k.empty())
            set_environment_variable("LUCE_KV_K", cache_type_k.c_str(), true);
        if (!cache_type_v.empty())
            set_environment_variable("LUCE_KV_V", cache_type_v.c_str(), true);
    }

    // TQ3_0 KV auto-selection was removed (2026-07): tq3_0 saved ~40% VRAM on
    // large qwen contexts but is quality-risky and garbles laguna outright.
    // KV types now come from each family's default (q8_0 for laguna, q4_0
    // base) unless the user passes --cache-type-k/v explicitly.

    // PFlash performance defaults: BSA kernel + sparse alpha + full attention window.
    bool pflash_enabled = (sconfig.pflash_mode != ServerConfig::PflashMode::OFF);
    if (pflash_enabled) {
        set_environment_variable("LUCE_FP_USE_BSA", "1", false);
        set_environment_variable("LUCE_FP_ALPHA", "0.85", false);
        set_environment_variable("LUCE_FA_WINDOW", "0", false);
    }

    if (sconfig.draft_residency == DraftResidencyPolicy::RequestScoped &&
        !(pflash_enabled || backend_speculation.draft_path)) {
        std::fprintf(stderr, "[server] --draft-residency=request-scoped ignored: requires "
                             "--prefill-compression or --draft\n");
        sconfig.draft_residency = DraftResidencyPolicy::Auto;
        sconfig.lazy_draft = false;
    }

    // Load tokenizer.
    std::fprintf(stderr, "[server] loading tokenizer from %s\n", backend_model.path.c_str());
    Tokenizer &tokenizer = loaded.tokenizer;
    if (!tokenizer.load_from_gguf(backend_model.path.c_str())) {
        std::fprintf(stderr, "[server] tokenizer load failed\n");
        return 1;
    }

    // Load pflash drafter tokenizer (if pflash enabled).
    Tokenizer &drafter_tokenizer = loaded.drafter_tokenizer;
    if (pflash_enabled) {
        std::fprintf(stderr, "[server] loading pflash drafter tokenizer from %s\n",
                     sconfig.pflash_drafter_path.c_str());
        if (!drafter_tokenizer.load_from_gguf(sconfig.pflash_drafter_path.c_str())) {
            std::fprintf(stderr, "[server] drafter tokenizer load failed\n");
            return 1;
        }
        std::fprintf(
            stderr, "[server] pflash: mode=%s threshold=%d keep=%.3f drafter_gpu=%d skip_park=%d\n",
            sconfig.pflash_mode == ServerConfig::PflashMode::AUTO ? "auto" : "always",
            sconfig.pflash_threshold, sconfig.pflash_keep_ratio, sconfig.pflash_drafter_gpu,
            (int)sconfig.pflash_skip_park);
        if (!sconfig.pflash_curve.empty()) {
            std::fprintf(stderr, "[server] pflash curve:");
            for (const auto &p : sconfig.pflash_curve)
                std::fprintf(stderr, " %d:%.3f", p.first, p.second);
            std::fprintf(stderr, "\n");
        }
        if (const char *ident = std::getenv("PFLASH_EVAL_REF_IDENT_QUERY")) {
            if (std::strcmp(ident, "off") != 0) {
                std::fprintf(stderr,
                             "[server] PFLASH_EVAL_REF_IDENT_QUERY=%s: EVALUATION REFERENCE ARM "
                             "(identifier heuristic), not a product path\n",
                             ident);
            }
        }
        if (!sconfig.pflash_upstream_base.empty()) {
            std::fprintf(stderr, "[server] pflash upstream: %s  model=%s\n",
                         sconfig.pflash_upstream_base.c_str(),
                         sconfig.pflash_upstream_model.c_str());
        }
    }

    // Create backend.
    g_peer_access_opt_in = backend_placement.target.peer_access;
    std::fprintf(stderr, "[server] creating backend...\n");

    if (model.expert_device && !apply_expert_device(*model.expert_device, backend_plan)) {
        return 2;
    }
    auto backend_owner = create_backend(backend_plan);
    if (!backend_owner) {
        std::fprintf(stderr, "[server] backend creation failed\n");
        if (!model.expert_device) {
            print_target_device_hint(backend_model.path, backend_placement.target,
                                     model_kv_cache_bytes(model));
        }
        return 1;
    }
    if (cluster_cfg.is_worker()) {
        // Ranks >= 1 serve no HTTP: they replay what rank 0 broadcasts.
        return luce::cluster::run_cluster_worker(cluster_cfg, std::move(backend_owner),
                                                 backend_model.path, backend_placement.target.gpu);
    }
    if (cluster_cfg.is_head()) {
        auto head = std::make_unique<luce::cluster::ClusterHeadBackend>(
            std::move(backend_owner), cluster_cfg, backend_model.path,
            backend_placement.target.gpu);
        if (!head->init()) {
            std::fprintf(stderr, "[server] cluster head init failed\n");
            return 1;
        }
        backend_owner = std::move(head);
    }
    ModelBackend *backend = backend_owner.get();
    // --max-ctx auto: serve the context the backend fitted to its devices.
    if (backend_placement.target.fit_ctx && backend->context_limit() > 0) {
        sconfig.max_ctx = backend->context_limit();
    }
    // Cross-check the capability table against the backend that was actually
    // built. arch_supports_remote_draft() admitted this launch from the arch
    // string alone; if the two ever disagree the table is stale, and failing
    // here beats routing draft work to a backend that cannot serve it.
    if (backend_placement.remote_draft.enabled() && backend_speculation.draft_path &&
        !backend->supports_remote_draft()) {
        std::fprintf(stderr,
                     "[server] internal: architecture '%s' is listed as supporting "
                     "remote draft execution but the constructed backend does not\n",
                     arch.c_str());
        backend->shutdown();
        return 2;
    }
    // ── Thinking-budget v2: resolve model card and apply to ServerConfig ──
    // Reuse the metadata captured during factory preparation instead of
    // opening the GGUF header again.
    const std::string &general_name = backend_model.metadata.name;
    const std::string &general_arch = backend_plan.arch();
    std::fprintf(stderr, "[server] gguf meta: general.name='%s' general.architecture='%s'\n",
                 general_name.c_str(), general_arch.c_str());

    ModelCard card = resolve_model_card(backend_model.path, general_name, general_arch,
                                        /*repo_root_hint=*/"");

    // Qwen3.8-Flash-Next renders with the GGUF's own chat template (reasoning-effort instruction,
    // thinking default, tool format), as llama.cpp does, unless --chat-template-file overrides it.
    if (general_arch == "qwen4exp" && sconfig.chat_template_src.empty() &&
        !backend_model.metadata.chat_template.empty()) {
        sconfig.chat_template_src = backend_model.metadata.chat_template;
        sconfig.chat_template_path = "gguf:tokenizer.chat_template";
        std::fprintf(stderr, "[server] using the GGUF chat template (%zu bytes)\n",
                     sconfig.chat_template_src.size());
    }

    // Apply each tunable to sconfig only if the operator did NOT set it
    // via CLI. CLI always wins (spec §3.1 source #1).
    //
    // --max-tokens is a documented legacy alias for --default-max-tokens
    // and beats the card; --default-max-tokens still wins over it when
    // both are passed (the more specific flag).
    if (!cli_set.default_max_tokens) {
        if (legacy_max_tokens_set) {
            sconfig.default_max_tokens = legacy_max_tokens_val;
            cli_set.default_max_tokens = true;
        } else {
            sconfig.default_max_tokens = card.max_tokens;
        }
    }
    if (!cli_set.hard_limit_reply_budget) {
        sconfig.hard_limit_reply_budget = card.hard_limit_reply_budget;
    }
    if (!cli_set.think_max_tokens) {
        // Recompute from possibly-updated combined cap + reply budget so
        // the invariant (think_max = default_max - hard_limit) holds when
        // the operator overrode one but not the other.
        sconfig.think_max_tokens =
            std::max(0, sconfig.default_max_tokens - sconfig.hard_limit_reply_budget);
        // But if the card itself specified a smaller think_max_tokens
        // (because complex tiers ride above default_max_tokens — see
        // spec §3.3), respect that as a floor on the ceiling.
        // Practically: card.think_max_tokens is just (max_tokens - reply),
        // so this collapses to the same value when neither was overridden.
        if (card.think_max_tokens > 0 && card.think_max_tokens < sconfig.think_max_tokens) {
            sconfig.think_max_tokens = card.think_max_tokens;
        }
    }
    // Effort tiers: per-tier CLI override. We pre-stored the CLI value
    // into sconfig.effort_tiers above; for any tier the operator didn't
    // set, take the card's value.
    if (!cli_set.effort_low)
        sconfig.effort_tiers.low = card.effort_tiers.low;
    if (!cli_set.effort_medium)
        sconfig.effort_tiers.medium = card.effort_tiers.medium;
    if (!cli_set.effort_high)
        sconfig.effort_tiers.high = card.effort_tiers.high;
    if (!cli_set.effort_x_high)
        sconfig.effort_tiers.x_high = card.effort_tiers.x_high;
    if (!cli_set.effort_max)
        sconfig.effort_tiers.max = card.effort_tiers.max;

    // Sampler defaults — currently no CLI surface; always take from card.
    sconfig.sampler_defaults = card.sampling;
    // Instruct-mode (non-thinking) sampler defaults, if the card supplies
    // `sampling_no_thinking`; all has_* false otherwise, which is a no-op
    // at request time. See docs/specs/thinking-budget.md §3.3.
    sconfig.sampler_defaults_no_thinking = card.sampling_no_thinking;

    sconfig.model_card_source_label = card.source_label;
    // Stash the raw sidecar JSON (or null on family/hard fallback) so
    // /props.model_card can re-emit it verbatim. See
    // docs/specs/props-endpoint.md §4.9.
    sconfig.model_card_json = card.raw_json;

    // Spec §3.5 invariant: each effort tier must fit under the server's
    // absolute ceiling, which is `max_ctx - hard_limit_reply_budget` (the
    // most tokens any single request — including its phase-1 portion —
    // can occupy while still leaving the reply-reserve headroom).
    //
    // This is intentionally *not* clamped to think_max_tokens / default_
    // max_tokens: effort tiers are phase-1 budgets, and the card's
    // complex_problem_max_tokens can legitimately exceed default_max_tokens
    // (Qwen3.6's card says max=81408 with default=32768). A request that
    // wants to use such a tier must also pass an explicit max_tokens large
    // enough to cover it (see spec §4.4); the request parser narrows the
    // effective phase-1 cap when max_tokens is smaller.
    const int tier_ceiling = std::max(0, sconfig.max_ctx - sconfig.hard_limit_reply_budget);
    std::fprintf(stderr,
                 "[server] effort-tier ceiling = max_ctx(%d) - hard_limit_reply_budget(%d) = %d\n",
                 sconfig.max_ctx, sconfig.hard_limit_reply_budget, tier_ceiling);
    auto clamp_tier = [&](const char *name, int &v) {
        if (tier_ceiling > 0 && v > tier_ceiling) {
            std::fprintf(stderr,
                         "[server] reasoning-effort %s=%d clamped to "
                         "max_ctx - hard_limit_reply_budget = %d\n",
                         name, v, tier_ceiling);
            v = tier_ceiling;
        }
        if (v < 0)
            v = 0;
    };
    clamp_tier("low", sconfig.effort_tiers.low);
    clamp_tier("medium", sconfig.effort_tiers.medium);
    clamp_tier("high", sconfig.effort_tiers.high);
    clamp_tier("x-high", sconfig.effort_tiers.x_high);
    clamp_tier("max", sconfig.effort_tiers.max);

    // Start HTTP server.
    std::fprintf(stderr, "\n");
    std::fprintf(stderr, "[server] ╭─── Configuration ───────────────────────────────────╮\n");
    std::fprintf(stderr, "[server] │  host            = %s\n", sconfig.host.c_str());
    std::fprintf(stderr, "[server] │  port            = %d\n", sconfig.port);
    std::fprintf(stderr, "[server] │  model           = %s\n", backend_model.path.c_str());
    std::fprintf(stderr, "[server] │  draft           = %s\n",
                 backend_speculation.draft_path ? backend_speculation.draft_path->c_str()
                                                : "(none)");
    std::fprintf(stderr, "[server] │  model_name      = %s\n", sconfig.model_name.c_str());
    std::fprintf(stderr, "[server] │  max_ctx         = %d\n", sconfig.max_ctx);
    // max_tokens default for requests that omit the field. The request
    // parser reads default_max_tokens (16000), NOT sconfig.max_tokens
    // (legacy 4096). Print default_max_tokens so the banner doesn't lie.
    std::fprintf(stderr, "[server] │  model_card      = %s\n",
                 sconfig.model_card_source_label.empty() ? "(unresolved)"
                                                         : sconfig.model_card_source_label.c_str());
    auto src_of = [&](bool cli_overridden) {
        return cli_overridden ? "from CLI" : sconfig.model_card_source_label.c_str();
    };
    std::fprintf(stderr, "[server] │  max_tokens      = %d (%s)\n", sconfig.default_max_tokens,
                 src_of(cli_set.default_max_tokens));
    std::fprintf(stderr, "[server] │  think_max_tokens= %d (%s)\n", sconfig.think_max_tokens,
                 src_of(cli_set.think_max_tokens));
    std::fprintf(stderr, "[server] │  hard_limit_reply= %d (%s)\n", sconfig.hard_limit_reply_budget,
                 src_of(cli_set.hard_limit_reply_budget));
    std::fprintf(stderr, "[server] │  effort tiers    = low=%d (%s)\n", sconfig.effort_tiers.low,
                 src_of(cli_set.effort_low));
    std::fprintf(stderr, "[server] │                    medium=%d (%s)\n",
                 sconfig.effort_tiers.medium, src_of(cli_set.effort_medium));
    std::fprintf(stderr, "[server] │                    high=%d (%s)\n", sconfig.effort_tiers.high,
                 src_of(cli_set.effort_high));
    std::fprintf(stderr, "[server] │                    x-high=%d (%s)\n",
                 sconfig.effort_tiers.x_high, src_of(cli_set.effort_x_high));
    std::fprintf(stderr, "[server] │                    max=%d (%s)\n", sconfig.effort_tiers.max,
                 src_of(cli_set.effort_max));
    std::fprintf(stderr, "[server] │  target_device   = %s\n",
                 placement_device_name(backend_placement.target).c_str());
    std::fprintf(stderr, "[server] │  target_split    = %s\n",
                 target_split_mode_name(backend_placement.target.split_mode));
    if (backend_placement.target.is_multi_device()) {
        std::fprintf(stderr, "[server] │  target_devices  =");
        for (size_t i = 0; i < backend_placement.target.layer_split_gpus.size(); ++i) {
            std::fprintf(stderr, " %s:%d",
                         placement_backend_name(backend_placement.target.layer_split_backend(i)),
                         backend_placement.target.layer_split_gpus[i]);
        }
        std::fprintf(stderr, "\n");
        if (backend_placement.remote_target_shard.enabled()) {
            std::fprintf(stderr, "[server] │  target_shard_ipc= %s\n",
                         backend_placement.remote_target_shard.ipc_bin.c_str());
            if (!backend_placement.remote_target_shard.work_dir.empty()) {
                std::fprintf(stderr, "[server] │  target_shard_dir= %s\n",
                             backend_placement.remote_target_shard.work_dir.c_str());
            }
        }
    }
    std::fprintf(stderr, "[server] │  draft_device    = %s\n",
                 placement_device_name(backend_placement.draft).c_str());
    std::fprintf(stderr, "[server] │  draft_exec      = %s\n",
                 backend_placement.remote_draft.enabled() && backend_speculation.draft_path
                     ? "remote-ipc"
                     : "local");
    if (backend_placement.remote_draft.enabled()) {
        std::fprintf(stderr, "[server] │  draft_ipc_bin  = %s\n",
                     backend_placement.remote_draft.ipc_bin.c_str());
        if (!backend_placement.remote_draft.work_dir.empty()) {
            std::fprintf(stderr, "[server] │  draft_ipc_dir  = %s\n",
                         backend_placement.remote_draft.work_dir.c_str());
        }
        std::fprintf(stderr, "[server] │  draft_ipc_cap  = %d\n",
                     backend_placement.remote_draft.ring_cap);
    }
    std::fprintf(stderr, "[server] │  peer_access     = %s\n",
                 backend_placement.target.peer_access ? "ON" : "off");
    std::fprintf(stderr, "[server] │  chunk           = %d\n",
                 backend->prefill_chunk_size() > 0 ? backend->prefill_chunk_size()
                                                   : backend_execution.chunk);
    std::fprintf(stderr, "[server] │  admission_wait  = %d ms\n", sconfig.admission_coalesce_ms);
    if (arch_is_deepseek4_family(arch)) {
        std::fprintf(stderr, "[server] │  ds4_fused      = %s\n",
                     backend_execution.fused_decode ? "ON" : "off");
        std::fprintf(stderr, "[server] │  ds4_verify_f16kv= %s\n",
                     backend_execution.fused_verify_f16_kv ? "ON" : "off");
        if (backend_execution.expert_top_k > 0) {
            std::fprintf(stderr, "[server] │  ds4_expert_topk= %d\n",
                         backend_execution.expert_top_k);
        } else {
            std::fprintf(stderr, "[server] │  ds4_expert_topk= model default\n");
        }
        std::fprintf(stderr, "[server] │  ds4_prefill     = %s\n",
                     prefill_attention_mode_name(backend_execution.prefill_mode));
    }
    std::fprintf(stderr, "[server] │  fa_window       = %d\n", backend_cache.fa_window);
    if (backend_cache.fa_window > 0) {
        std::fprintf(stderr, "[server] │  ⚠  fa_window > 0 drops system prompt / "
                             "tool definitions from attention at long contexts.\n"
                             "[server] │     Use --fa-window 0 for tool-call workloads.\n");
    }
    std::fprintf(stderr, "[server] │  ddtree          = %s\n",
                 backend_speculation.ddtree_mode ? "ON" : "off");
    std::fprintf(stderr, "[server] │  specla          = %s\n",
                 backend_speculation.specla_mode ? "ON" : "off");
    if (backend_speculation.specla_mode) {
        std::fprintf(stderr, "[server] │  specla_top_k    = %d\n",
                     backend_speculation.specla_top_k);
        std::fprintf(stderr, "[server] │  ddtree_tau      = %.3g\n",
                     backend_speculation.ddtree_tau);
    }
    std::fprintf(stderr, "[server] │  fast_rollback   = %s\n",
                 backend_speculation.fast_rollback ? "ON" : "off");
    if (backend_placement.target.is_layer_split()) {
        std::fprintf(stderr, "[server] │  split_rollback  = %s\n",
                     split_chain_fast_rollback_enabled() ? "ON" : "off");
    }
    std::fprintf(stderr, "[server] │  ddtree_budget   = %d\n", backend_speculation.ddtree_budget);
    std::fprintf(stderr, "[server] │  prefix_cache    = %d slots\n", sconfig.prefix_cache_cap);
    const PrefixCacheBudget prefix_ram = resolve_prefix_cache_budget(sconfig, *backend);
    if (!prefix_ram.error.empty()) {
        std::fprintf(stderr, "[server] %s\n", prefix_ram.error.c_str());
        return 2;
    }
    if (sconfig.concurrent_prefix_cache &&
        sconfig.prefix_cache_max_bytes != ServerConfig::kPrefixCacheBudgetAuto) {
        std::fprintf(stderr, "[server] --prefix-cache-max-mib has no effect with concurrent "
                             "serving; use --concurrent-prefix-cache-max-mib\n");
    }
    // Store the resolved value: auto depends on the memory available now,
    // and the budget printed here must be the one the server enforces.
    if (!sconfig.concurrent_prefix_cache) {
        sconfig.prefix_cache_max_bytes = prefix_ram.bytes;
    }
    if (sconfig.prefix_cache_cap <= 0) {
        std::fprintf(stderr, "[server] │  prefix_cache_ram= n/a (prefix cache off)\n");
    } else if (prefix_ram.bytes == 0) {
        std::fprintf(stderr, "[server] │  prefix_cache_ram= unlimited%s\n",
                     prefix_ram.sized ? "" : " (backend cannot size snapshots)");
    } else {
        std::fprintf(stderr, "[server] │  prefix_cache_ram= %zu MiB resident limit%s\n",
                     prefix_ram.bytes / (1024 * 1024), prefix_ram.automatic ? " (auto)" : "");
    }
    std::fprintf(stderr, "[server] │  agent_turn_cache= %s\n",
                 sconfig.agent_turn_cache ? "ON" : "off");
    std::fprintf(stderr, "[server] │  prefill_cache   = %d slots\n", sconfig.prefill_cache_cap);
    std::fprintf(stderr, "[server] │  cors            = %s\n", sconfig.enable_cors ? "ON" : "off");
    std::fprintf(stderr, "[server] │  cache_type_k    = %s\n",
                 cache_type_k.empty() ? "family default" : cache_type_k.c_str());
    std::fprintf(stderr, "[server] │  cache_type_v    = %s\n",
                 cache_type_v.empty() ? "family default" : cache_type_v.c_str());
    std::fprintf(stderr, "[server] │  pflash          = %s\n",
                 sconfig.pflash_mode == ServerConfig::PflashMode::AUTO     ? "auto"
                 : sconfig.pflash_mode == ServerConfig::PflashMode::ALWAYS ? "always"
                                                                           : "off");
    if (pflash_enabled) {
        std::fprintf(stderr, "[server] │  pflash_threshold= %d\n", sconfig.pflash_threshold);
        std::fprintf(stderr, "[server] │  pflash_keep     = %.3f\n", sconfig.pflash_keep_ratio);
        std::fprintf(stderr, "[server] │  pflash_drafter  = %s\n",
                     sconfig.pflash_drafter_path.c_str());
        std::fprintf(stderr, "[server] │  pflash_drafter_gpu= %d\n", sconfig.pflash_drafter_gpu);
        std::fprintf(stderr, "[server] │  pflash_drafter_exec= %s\n",
                     sconfig.pflash_remote_drafter ? "remote-ipc" : "local");
        std::fprintf(stderr, "[server] │  pflash_skip_park= %s\n",
                     sconfig.pflash_skip_park ? "ON" : "off");
        std::fprintf(stderr, "[server] │  fp_use_bsa      = %s\n",
                     getenv("LUCE_FP_USE_BSA") ? "ON" : "off");
        std::fprintf(stderr, "[server] │  fp_alpha        = %s\n",
                     getenv("LUCE_FP_ALPHA") ? getenv("LUCE_FP_ALPHA") : "0.12 (default)");
    }
    std::fprintf(stderr, "[server] │  draft_residency = %s\n",
                 draft_residency_policy_name(sconfig.draft_residency));
    if (backend_speculation.draft_path) {
        std::fprintf(stderr, "[server] │  lazy_draft      = %s\n",
                     sconfig.lazy_draft ? "ON" : "off");
    }
    std::fprintf(stderr, "[server] ╰─────────────────────────────────────────────────────╯\n\n");

    // Populate /props introspection fields. These are runtime config snaps
    // — the /props handler reads them lockless from config_ so they need to
    // be set BEFORE the HttpServer constructor copies sconfig.
    sconfig.arch = arch;
    sconfig.model_path = backend_model.path;
    sconfig.draft_path = backend_speculation.draft_path.value_or("");
    sconfig.fa_window = backend_cache.fa_window;
    sconfig.ddtree_budget = backend_speculation.ddtree_budget;
    sconfig.speculative_enabled = backend_speculation.ddtree_mode;
    sconfig.target_sharding = backend_placement.target.is_layer_split();
    // KV type: report the operator's choice if set, else the family default
    // the backend resolves (the tq3_0 auto policy was removed; laguna uses
    // q8_0, base default q4_0). Matches the printed table above.
    sconfig.kv_cache_k = cache_type_k.empty() ? "family default" : cache_type_k;
    sconfig.kv_cache_v = cache_type_v.empty() ? "family default" : cache_type_v;
    sconfig.runtime_backend =
#ifdef GGML_USE_HIP
        "hip";
#else
        "cuda";
#endif
    sconfig.chunk =
        backend->prefill_chunk_size() > 0 ? backend->prefill_chunk_size() : backend_execution.chunk;
    sconfig.target_device = placement_device_name(backend_placement.target);
    sconfig.draft_device = backend_speculation.draft_path
                               ? placement_device_name(backend_placement.draft)
                               : std::string();
    // Tokenizer ID: best-effort. The Tokenizer class doesn't currently
    // expose the GGUF metadata key it was loaded from, so leave empty
    // and let /props report null. (Add a getter on Tokenizer later.)

    // Resolve the Level 2 force-close sequence. Two concepts, both sourced
    // from the model card sidecar (see model_card.h for semantics):
    //   - marker: bytes that signal end-of-thinking to *us* (parsers).
    //     Arch default if sidecar doesn't override: `</think>` for qwen,
    //     `<channel|>` for gemma4, `</think>` for everything else.
    //   - hint: directive injected to tell the *model* to wrap up. Taken
    //     verbatim — the operator decides whether to include the marker
    //     at the end. Empty hint → inject just the marker (bare close).
    //
    // We do NOT auto-append the marker to the hint. Reasoning models have
    // varied trained pathways; some respond to a directive followed by the
    // marker (Qwen3.x: trained "Considering the limited time..." lead-in),
    // others to just a transition cue after the marker (gemma4: `<channel|>\n\n`
    // — see docs/experiments/gemma4-26b-thinking-control-2026-05-25.md
    // for the empirical finding that the `\n\n` mirrors Qwen3's no-think
    // template suffix and gives gemma4 the trained "now answer" cue, where
    // a bare `<channel|>` left it mid-derivation). For each arch ship the
    // right `thinking_terminator_hint` in its sidecar; for new arches the
    // bare-marker fallback is safe but suboptimal. See spec §5.3.
    if (sconfig.hard_limit_reply_budget > 0) {
        std::string marker = card.thinking_marker;
        if (marker.empty()) {
            marker = (arch == "gemma4") ? "<channel|>" : "</think>";
        }
        const std::string close_text =
            card.thinking_terminator_hint.empty() ? marker : card.thinking_terminator_hint;
        auto close_ids = tokenizer.encode(close_text);
        if (!close_ids.empty()) {
            sconfig.think_close_token_ids = close_ids;
            // The marker alone is how the hook recognizes that the model
            // closed thinking itself, after which it no longer intervenes.
            sconfig.think_marker_token_ids = tokenizer.encode(marker);
            const char *src =
                card.thinking_terminator_hint.empty() ? "marker-only" : "sidecar-hint";
            std::fprintf(stderr,
                         "[server] level-2 force-close (%s, %zu chars → %zu tokens, "
                         "hard_limit_reply_budget = %d)\n",
                         src, close_text.size(), close_ids.size(), sconfig.hard_limit_reply_budget);
            std::fprintf(stderr, "[server] level-2 force-close token ids: ");
            for (size_t i = 0; i < std::min<size_t>(close_ids.size(), 16); ++i) {
                std::fprintf(stderr, "%s%d", i ? "," : "", close_ids[i]);
            }
            if (close_ids.size() > 16)
                std::fprintf(stderr, ",...");
            std::fprintf(stderr, "\n");
        } else {
            std::fprintf(stderr,
                         "[server] level-2 force-close DISABLED: text %.40s... "
                         "tokenizes to empty.\n",
                         close_text.c_str());
        }
    }

    loaded.engine = std::make_unique<luce::engine::LuceEngine>(std::move(backend_owner));
    loaded.server = std::make_unique<HttpServer>(*loaded.engine, tokenizer, sconfig);
    HttpServer &server = *loaded.server;
    server.set_chat_format(chat_format_for_arch(arch));
    loaded.freq_tracking = sconfig.freq_tracking;
    if (pflash_enabled) {
        server.set_drafter_tokenizer(&drafter_tokenizer);
    }

    // Lazy-draft: park decode draft at startup to free VRAM (~3.3 GB).
    if (sconfig.lazy_draft && backend_speculation.draft_path) {
        backend->park(ParkTarget::DraftModel);
    }

    // Set up routing data collector (--collect-routing)
    auto &routing_collector = loaded.routing_collector;
    if (!sconfig.collect_routing_path.empty()) {
        if (!routing_collector.open(sconfig.collect_routing_path)) {
            std::fprintf(stderr, "[server] failed to open routing collector output\n");
            return 1;
        }
        if (!backend->set_routing_collector(&routing_collector)) {
            std::fprintf(stderr, "[server] --collect-routing: this backend does not "
                                 "support routing collection (model may not be MoE); "
                                 "no data will be written\n");
            routing_collector.close();
        }
    }

    return 0;
}

int main(int argc, char **argv) {
    if (argc == 2 && (std::strcmp(argv[1], "--help") == 0 || std::strcmp(argv[1], "-h") == 0)) {
        print_usage(argv[0]);
        return 0;
    }
    ModelOptions options;
    if (const int status = parse_model_options(argc, argv, options))
        return status;
    LoadedModel model;
    if (const int status = load_model(options, model, false))
        return status;
    if (!model.server)
        return 1;
    g_server = model.server.get();
    std::signal(SIGTERM, signal_handler);
    std::signal(SIGINT, signal_handler);
    const int status = g_server->run();
    g_server = nullptr;
    return status;
}
