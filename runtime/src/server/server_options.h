#pragma once
// Shared native CLI parser: tested without constructing a backend or loading a model.
#include "http_server.h"
#include "serving_environment.h"
#include "common/backend_factory.h"
#include "common/paged_attention_config.h"
#include "placement/device_select.h"
#include <charconv>
#include <cstdio>
#include <string>
using namespace luce::common;

static void print_usage(const char *prog) {
    std::fprintf(stderr,
                 "Usage: %s model.gguf [--host ADDRESS] [--port PORT]\n"
                 "  --max-ctx N        Context capacity\n"
                 "  --chunk N          Prefill chunk size (6..8192)\n"
                 "  --max-concurrency N  Active sequences (1..4; qualification pending)\n"
                 "  --ds41-cohort-hilo POLICY  native_only (default) or experimental_q12_hilo\n"
                 "  --draft PATH       Prepared MTP checkpoint (serial only)\n"
                 "  --mmproj PATH      Prepared V4.1 vision encoder (loaded on demand)\n"
                 "  --prefix-cache-slots N  Live prefixes (serial 0..1; paged 0..8)\n"
                 "  --disk-prefix-cache full|off  Optional persistent prefix transport\n"
                 "  --kv-cache-dir PATH  Private cache directory\n"
                 "  --kv-cache-ttl-hours N  Unused KV retention (0=never expire)\n"
                 "  --kv-cache-budget-mb N  Disk cache budget in MiB\n"
                 "Use scripts/serve.sh with config/local.toml for the supported launch.\n",
                 prog);
}

struct ModelOptions {
    BackendArgs bargs;
    ServerConfig sconfig;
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
    server.disk_cache_ttl_hours=24.0;
    server.disk_cache_policy = DiskPrefixCachePolicy{};
    server.prefix_cache_cap = 0;
    auto integer = [](const std::string &value, int &out, int low, int high) {
        const auto result = std::from_chars(value.data(), value.data() + value.size(), out);
        return result.ec == std::errc{} && result.ptr == value.data() + value.size() &&
               out >= low && out <= high;
    };
    bool disk_policy_explicit=false;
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
        } else if (key == "--ds41-cohort-hilo") {
            valid = parse_ds41_hilo_policy(value, backend.ds41_hilo_policy);
        } else if (key == "--draft") {
            valid = !value.empty();
            if (valid) backend.draft_path = value;
        } else if (key == "--mmproj") {
            valid = !value.empty();
            if (valid) backend.mmproj_path = value;
        } else if (key == "--prefix-cache-slots") {
            // Serial uses one live alias; paged serving retains bounded shared-page prefixes.
            valid = integer(value, server.prefix_cache_cap, 0, DEEPSEEK4_MAX_PREFIX_CHECKPOINTS);
        } else if (key == "--disk-prefix-cache") {
            valid = (value=="full"||value=="off")&&parse_disk_prefix_cache_policy(value,server.disk_cache_policy);
            disk_policy_explicit=true;
        } else if (key == "--kv-cache-dir") {
            valid=!value.empty();
            if(valid)server.disk_cache_dir=value;
        } else if (key == "--kv-cache-ttl-hours") {
            int hours=0;valid=integer(value,hours,0,87600);
            if(valid)server.disk_cache_ttl_hours=hours;
        } else if (key == "--kv-cache-budget-mb") {
            int budget=0;valid=integer(value,budget,1,2147483647);
            if(valid)server.disk_cache_budget_mb=size_t(budget);
        }
        if (!valid) {
            std::fprintf(stderr, "[server] unsupported option/value: %s %s\n", key.c_str(),
                         value.c_str());
            return 2;
        }
    }
    if(server.disk_cache_policy.mode==DiskPrefixCacheMode::Off)server.disk_cache_dir.clear();
    else if((disk_policy_explicit&&server.disk_cache_dir.empty())||
            (!server.disk_cache_dir.empty()&&server.prefix_cache_cap==0)) {
        std::fprintf(stderr,"[server] disk cache requires --kv-cache-dir and --prefix-cache-slots > 0\n");
        return 2;
    }
    if (backend.chunk > backend.device.max_ctx) {
        std::fprintf(stderr, "[server] chunk must not exceed context\n");
        return 2;
    }
    // A one-slot server uses the same admitted engine and prefix-store
    // protocol; concurrency is capacity, not an execution-path selector.
    backend.paged_attention = true;
    if (backend.ds41_hilo_policy == Ds41HiloPolicy::ExperimentalQ12Hilo &&
        (backend.max_concurrency != 4 || !backend.draft_path)) {
        std::fprintf(stderr,"[server] experimental_q12_hilo requires --max-concurrency 4 and --draft\n");
        return 2;
    }
    server.agent_turn_cache = !backend.paged_attention && server.prefix_cache_cap > 0;
    std::string environment_error;
    if (!resolve_serving_environment(server, environment_error)) {
        std::fprintf(stderr, "[server] %s\n", environment_error.c_str());
        return 2;
    }
    return 0;
}

