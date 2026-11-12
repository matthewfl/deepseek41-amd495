#include "server/server_options.h"
#include <cassert>
#include <string>
#include <vector>

static int parse(std::vector<std::string> values, ModelOptions &options) {
    std::vector<char *> argv;
    for (auto &value : values) argv.push_back(value.data());
    return parse_model_options(static_cast<int>(argv.size()), argv.data(), options);
}
int main() {
    ModelOptions images;
    assert(parse({"server", "unused.gguf", "--max-concurrency", "2",
                  "--mmproj", "vision.gguf"}, images) == 0);
    assert(images.bargs.mmproj_path && *images.bargs.mmproj_path == "vision.gguf");
    ModelOptions empty_projector;
    assert(parse({"server", "unused.gguf", "--mmproj", ""}, empty_projector) == 2);
    ModelOptions default_hilo;
    assert(parse({"server", "unused.gguf"}, default_hilo) == 0);
    assert(default_hilo.bargs.ds41_hilo_policy == Ds41HiloPolicy::NativeOnly);
    ModelOptions experimental_hilo;
    assert(parse({"server", "unused.gguf", "--max-concurrency", "4", "--draft", "draft.gguf",
                  "--ds41-cohort-hilo", "experimental_q12_hilo"}, experimental_hilo) == 0);
    assert(experimental_hilo.bargs.ds41_hilo_policy == Ds41HiloPolicy::ExperimentalQ12Hilo);
    for (const auto &args : std::vector<std::vector<std::string>>{
        {"server", "unused.gguf", "--ds41-cohort-hilo", "on"},
        {"server", "unused.gguf", "--ds41-cohort-hilo", "experimental_q12_hilo"},
        {"server", "unused.gguf", "--max-concurrency", "2", "--draft", "draft.gguf",
         "--ds41-cohort-hilo", "experimental_q12_hilo"}}) {
        ModelOptions invalid; assert(parse(args, invalid) == 2);
    }

    for (const int slots : {0, 1, 2, 4, 8}) {
        ModelOptions options;
        assert(parse({"server", "unused.gguf", "--max-concurrency", "2",
                      "--ds4-prefill", "dense", "--prefix-cache-slots", std::to_string(slots)}, options) == 0);
        assert(options.bargs.paged_attention && options.bargs.max_concurrency == 2);
        assert(options.sconfig.prefix_cache_cap == slots);
        assert(!options.sconfig.agent_turn_cache);
    }
    for(const auto hours:{"0","8","24"}) {
        ModelOptions cached;
        assert(parse({"server","unused.gguf","--prefix-cache-slots","8","--disk-prefix-cache","full",
                      "--kv-cache-dir","/tmp/cache","--kv-cache-ttl-hours",hours,
                      "--kv-cache-budget-mb","8192"},cached)==0);
        assert(cached.sconfig.disk_cache_dir=="/tmp/cache"&&cached.sconfig.disk_cache_budget_mb==8192);
        assert(cached.sconfig.disk_cache_ttl_hours==std::stoi(hours));
        assert(cached.sconfig.disk_cache_policy.mode==DiskPrefixCacheMode::Full);
    }
    for(const auto args:std::vector<std::vector<std::string>>{
        {"server","unused.gguf","--disk-prefix-cache","full"},
        {"server","unused.gguf","--kv-cache-dir","/tmp/cache"},
        {"server","unused.gguf","--kv-cache-ttl-hours","-1"},
        {"server","unused.gguf","--kv-cache-ttl-hours","nan"},
        {"server","unused.gguf","--kv-cache-budget-mb","0"}}) {
        ModelOptions invalid;assert(parse(args,invalid)==2);
    }
    ModelOptions serial;
    assert(parse({"server", "unused.gguf", "--prefix-cache-slots", "1"}, serial) == 0);
    assert(serial.bargs.paged_attention && !serial.sconfig.agent_turn_cache);
    assert(serial.sconfig.pflash_mode == ServerConfig::PflashMode::OFF);
    assert(!serial.bargs.remote_draft.enabled());
    ModelOptions draft;
    assert(parse({"server", "unused.gguf", "--draft", "prepared-mtp.gguf"}, draft) == 0);
    assert(draft.bargs.draft_path && *draft.bargs.draft_path == "prepared-mtp.gguf");
    for (int concurrency:{1,2,3,4}) {
        ModelOptions concurrent;
        assert(parse({"server","unused.gguf","--draft","prepared-mtp.gguf","--max-concurrency",
                      std::to_string(concurrency)},concurrent)==0);
        assert(concurrent.bargs.paged_attention&&concurrent.bargs.draft_path);
    }
    for (const auto &args : std::vector<std::vector<std::string>>{
             {"server", "unused.gguf", "--draft", ""},
             {"server", "unused.gguf", "--prefill-compression", "always"},
             {"server", "unused.gguf", "--remote-draft", "worker"},
             {"server", "unused.gguf", "--max-concurrency", "2", "--prefix-cache-slots", "9"},
             {"server", "unused.gguf", "--max-concurrency", "2", "--prefix-cache-slots", "-1"}}) {
        ModelOptions invalid;
        assert(parse(args, invalid) == 2);
    }
}
