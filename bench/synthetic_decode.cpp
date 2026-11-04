// Real model, synthetic zero history. Kernel-profile diagnostic, never a
// serving-throughput or generated-text quality benchmark.
#include "synthetic_paged_seed.h"
#include "deepseek4/deepseek4_backend.h"
#include "deepseek4/adaptive_mixed_registry.h"
#include "deepseek4/deepseek4_roctx.h"
#include "common/pinned_graph_metadata.h"
#include "ggml-cuda.h"
#include "ggml-cuda-eager-replay.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace ds41_fixture {
// Reuse the existing benchmark/test friend. No production visibility changes.
struct PagedEngineFixtureAccess {
    static auto &weights(luce::common::DeepSeek4Backend &b){return b.w_;}
    static auto &cache(luce::common::DeepSeek4Backend &b){return b.paged_cache_;}
    static auto handle(luce::common::DeepSeek4Backend &b){return b.backend_;}
    static auto activity(luce::common::DeepSeek4Backend &b){
        return b.acquire_execution_activity([]{return false;});
    }
};
}
using namespace luce::common;
static void require(bool ok,const char *message){if(!ok)throw std::runtime_error(message);}
static int integer(const char *value){size_t consumed=0;int n=std::stoi(value,&consumed);
    require(consumed==std::strlen(value),"invalid integer argument");return n;}
int main(int argc,char **argv)try {
    if(argc!=6){std::fprintf(stderr,"usage: %s prepared-model.gguf capacity seed-position warmup-rounds profile-rounds\n",argv[0]);return 2;}
    const int capacity=integer(argv[2]),position=integer(argv[3]),warmup=integer(argv[4]),rounds=integer(argv[5]);
    require(capacity==401408&&position>=1&&warmup>=4&&warmup<=32&&rounds>=1&&rounds<=32&&
        int64_t(position)+warmup+rounds<=capacity,"diagnostic requires capacity401408, bounded warmup/profile, and in-range seed");
    require(std::getenv("LUCE_DS41_CHECKPOINT_CATALOG")&&std::getenv("LUCE_DS41_EXPERT_SIDECARS"),
        "use the maintained launcher with authenticated catalog and expert owners");
    require(!std::getenv("LUCE_DS4_DRAFT"),"synthetic AR diagnostic refuses draft loading");
    setvbuf(stdout,nullptr,_IONBF,0);
    std::fprintf(stderr,"SYNTHETIC_KV_DIAGNOSTIC real_weights=1 zero_kv=1 prompt_prefill=0 capacity=%d slots=4 seed_position=%d warmup=%d measured_rounds=%d no_serving_tps_claim=1\n",
        capacity,position,warmup,rounds);
    // Resolve SDK selected-region controls before loading any weights. No trace
    // resumes here. Missing requested controls fail before the costly init.
    {DeepSeek4ProfilerRegion paused(0);}
    DeepSeek4BackendConfig config;
    config.model_path=argv[1];config.device.backend=PlacementBackend::Hip;config.device.gpu=0;
    config.max_ctx=capacity;config.device.max_ctx=capacity;config.chunk=2048;
    config.prefill_mode=PrefillAttentionMode::Dense;config.paged_attention=true;config.max_concurrency=4;
    DeepSeek4Backend backend(config);require(backend.init(),"actual backend initialization failed");
    using Access=ds41_fixture::PagedEngineFixtureAccess;
    auto activity=Access::activity(backend);require(bool(activity),"resident execution admission unavailable");
    auto &weights=Access::weights(backend);auto &cache=Access::cache(backend);auto handle=Access::handle(backend);
    require(weights.adaptive_runtime&&cache.plan.slots==4&&cache.plan.max_ctx==uint32_t(capacity),
        "actual adaptive four-slot cache required");
    weights.adaptive_runtime->prepare_model_admission(reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(handle)));
    const size_t embedding_floats=4*size_t(weights.n_embd),logit_floats=4*size_t(weights.n_vocab);
    const size_t bytes=(embedding_floats+logit_floats)*sizeof(float);
    auto ticket=ggml_backend_cuda_reserve_workspace(handle,bytes,ggml_cuda_workspace_kind::HostGraphBuffer);
    auto staging=PinnedGraphMetadata::create(weights.adaptive_runtime->owner_metadata_pool(),bytes,std::move(ticket));
    auto *embeddings=static_cast<float*>(staging->data()),*logits=embeddings+embedding_floats;
    ds41_bench::SyntheticPagedSeed seed(handle,cache,weights.n_vocab,position,warmup+rounds);
    const uint8_t want[]{0,0,0,0};std::vector<float> unused;std::vector<int32_t> argmax;
    // Initial HC is formed by the production graph from each token embedding;
    // only the paged raw/compressed/compressor state and Engram history persist.
    for(int round=0;round<warmup+rounds;++round){
        const bool measured=round>=warmup;
        for(size_t lane=0;lane<4;++lane)seed.append_lane(lane);
        require(weights.embedder.embed(seed.tokens.data(),4,embeddings),"diagnostic embedding failed");
        DeepSeek4StepTelemetry telemetry;
        const auto start=std::chrono::steady_clock::now();
        {
            DeepSeek4ProfilerRegion selected(measured?int(seed.positions[0]):0);
            DeepSeek4RoctxRange range(measured?"ds41.synthetic_kv.measured":"ds41.synthetic_kv.warmup",
                {InferencePhase::Batched,4,0,weights.n_layer,0});
            require(deepseek4_paged_gathered_step(handle,0,weights,cache,embeddings,seed.tokens.data(),
                seed.positions.data(),seed.slots.data(),4,seed.tables.data(),cache.plan.max_blocks_per_sequence,
                false,want,unused,argmax,nullptr,nullptr,&telemetry,
                reinterpret_cast<const uint64_t*>(seed.rows.data()),logits,logit_floats),
                "synthetic gathered round failed; diagnostic stops without claiming an output");
        }
        require(argmax.size()==4,"synthetic output lane count changed");
        for(size_t lane=0;lane<4;++lane){require(argmax[lane]>=0&&argmax[lane]<weights.n_vocab,"invalid diagnostic argmax");seed.tokens[lane]=argmax[lane];}
        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
        ggml_cuda_eager_replay_stats stats{};require(ggml_backend_cuda_eager_replay_get_stats(handle,&stats),"replay counters unavailable");
        std::printf("synthetic_kv_round phase=%s round=%d position=%lld rows=4 wall_ms=%.3f build_us=%llu set_us=%llu compute_us=%llu read_us=%llu engram_read_us=%llu engram_wait_us=%llu direct_paged_launches=%zu captures=%llu replays=%llu fallbacks=%llu hip_nodes=%llu last_fallback=%s\n",
            measured?"measured":"warmup",round,(long long)seed.positions[0],ms,
            (unsigned long long)telemetry.full_graph_build_us,(unsigned long long)telemetry.full_graph_set_us,
            (unsigned long long)telemetry.full_graph_compute_us,(unsigned long long)telemetry.full_graph_read_us,
            (unsigned long long)telemetry.engram_read_us,(unsigned long long)telemetry.engram_wait_us,
            ggml_backend_cuda_get_indexer_direct_paged_launch_count(),(unsigned long long)stats.captures,
            (unsigned long long)stats.replays,(unsigned long long)stats.fallbacks,
            (unsigned long long)stats.hip_nodes_current,stats.last_fallback);
    }
    std::fprintf(stderr,"SYNTHETIC_KV_DIAGNOSTIC complete; no prompt, quality, acceptance, or serving-throughput qualification\n");
    return 0;
}catch(const std::exception &error){std::fprintf(stderr,"synthetic decode diagnostic failed: %s\n",error.what());return 1;}
