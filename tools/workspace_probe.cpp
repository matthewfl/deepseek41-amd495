// Header/topology diagnostic: never loads weights or executes GPU kernels.
#include "deepseek4/prepared_model_descriptors.h"
#include "deepseek4/deepseek4_prefill_owners.h"
#include "deepseek4/deepseek4_paged_target_features.h"
#include "ggml-cuda.h"
#include "deepseek4/paged_verifier_working_set.h"
#include "deepseek4/prepared_dspark_descriptors.h"
#include "deepseek4/deepseek4_dspark.h"
#include "deepseek4/startup_execution_working_set.h"
#include "deepseek4/deepseek4_paged_cache.h"
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <stdexcept>
#include <string>
using namespace luce::common;
int main(int argc, char **argv) {
    bool tiers=false, text_phase=false, interval_samples=false;
    int positional_argc=argc;
    std::string physical_blocks_override;
    bool physical_blocks_given=false;
    while(positional_argc>1) {
        const std::string flag=argv[positional_argc-1];
        if(flag.rfind("--physical-blocks=",0)==0){physical_blocks_override=flag.substr(18);physical_blocks_given=true;}
        else if(flag=="--startup-tiers")tiers=true;
        else if(flag=="--interval-samples")interval_samples=true;
        else if(flag=="--text-phase")text_phase=true;
        else break;
        --positional_argc;
    }
    if ((positional_argc!=7 && positional_argc!=8 && positional_argc!=9) ||
        ((tiers||interval_samples) && positional_argc!=9)) {
        std::fprintf(stderr,"usage: %s TARGET_GGUF CATALOG CONTEXT ROWS SLOTS IMAGES [HISTORY [DRAFT_GGUF]] [--startup-tiers] [--text-phase] [--interval-samples] [--physical-blocks=N]\n",argv[0]);
        return 2;
    }
    try {
        const auto integer=[](const char *s,int lo,int hi){
            char *end=nullptr;long n=std::strtol(s,&end,10);
            if(!end||*end||n<lo||n>hi)throw std::invalid_argument("invalid numeric argument");
            return int(n);
        };
        PreparedModelDescriptorRequest request;
        request.max_context=integer(argv[3],128,524288);
        request.slots=integer(argv[5],1,4);
        request.images=integer(argv[6],0,1)!=0;
        if (!plan_deepseek4_paged_pool_blocks(request.max_context,request.slots,0,request.physical_blocks))
            throw std::invalid_argument("invalid paged pool geometry");
        if(physical_blocks_given)
            request.physical_blocks=uint32_t(integer(physical_blocks_override.c_str(),1,int(request.physical_blocks)));
        request.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
        std::unique_ptr<PreparedDSparkDescriptors> draft;
        if(positional_argc>=9){
            draft=PreparedDSparkDescriptors::load(argv[8],argv[2],PlacementBackend::Hip);
            request.capture_layers=draft->drafter().capture_layer_ids;
        }
        auto target=PreparedModelDescriptors::load(argv[1],argv[2],request);
        auto *buft=ggml_backend_cuda_buffer_type(0);
        size_t vl_biases=0;
        for(const auto &layer:target->weights().layers)vl_biases+=layer.ffn_gate_bias_vl!=nullptr;
        std::fprintf(stderr,"workspace_probe descriptor_images=%d vl_biases_bound=%zu image_prefill_topologies=%d\n",
            int(request.images),vl_biases,int(!text_phase));
        if (draft) {
            const int rows=integer(argv[4],128,8192);
            const auto history=uint32_t(integer(argv[7],rows,request.max_context));
            if(interval_samples) {
                StartupExecutionSizingCache cache{*target,*draft,buft,{}, {}};
                bool complete=true;
                for(uint32_t verifier_history:{131072u,262144u}) {
                    if(verifier_history>request.max_context)continue;
                    for(const auto interval:std::array<std::pair<int,int>,3>{{{0,8192},{57344,65536},{122880,131071}}}) {
                        DeepSeek4PrefillOwnerRequest exact;
                        exact.max_context=int(request.max_context);exact.maximum_chunk_rows=rows;
                        exact.prefix_tokens=interval.second;exact.true_prompt_tokens=131071;
                        exact.first_token=interval.first;exact.end_token=interval.second;
                        exact.history_ceiling=interval.second+1;exact.bounded_cache=true;
                        exact.images=false;exact.include_image_topologies=false;
                        exact.allocator_max_chunk_bytes=deepseek4_serial_prefill_arena_chunk_bytes();
                        exact.retain_diagnostics=true;
                        DeepSeek4PrefillOwnerPlan receipt;
                        const auto started=std::chrono::steady_clock::now();
                        const auto proof=size_startup_execution_working_set(*target,*draft,buft,rows,false,
                            verifier_history,&cache,false,&exact,&receipt);
                        const double ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
                        std::printf("{\"proof_mode\":\"exact_interval\",\"complete\":%s,\"first\":%d,\"end\":%d,"
                            "\"true_prompt\":%d,\"cache_history\":%d,\"verifier_history\":%u,\"rows\":%d,\"planning_ms\":%.3f,"
                            "\"floor\":%llu,\"prefill_native\":%llu,\"prefill_host\":%llu,\"prefill_metadata\":%llu,"
                            "\"shared_hc\":%llu,\"verifier\":%llu,\"kernel_pool\":%llu,\"mtp\":%llu,\"opaque\":%llu,"
                            "\"phase_saved\":%llu,\"resumable_native\":%llu,\"shared_phase_arena\":%zu,\"intervals\":%zu}\n",
                            proof.complete?"true":"false",interval.first,interval.second,exact.true_prompt_tokens,
                            exact.history_ceiling,verifier_history,rows,ms,
                            (unsigned long long)proof.execution_floor,(unsigned long long)proof.prefill_native,
                            (unsigned long long)proof.prefill_host,(unsigned long long)proof.prefill_metadata,
                            (unsigned long long)proof.shared_hc,(unsigned long long)proof.verifier,
                            (unsigned long long)proof.kernel_pool_bytes,(unsigned long long)proof.mtp,
                            (unsigned long long)(proof.opaque_platform+proof.opaque_replay),
                            (unsigned long long)proof.phase_exclusive_saved,(unsigned long long)proof.prefill_resumable_native,
                            receipt.peak_shared_phase_arena_bytes,receipt.intervals.size());
                        if(!proof.complete){complete=false;std::fprintf(stderr,"interval failure: %s\n",proof.reason.c_str());}
                        std::fflush(stdout);
                    }
                }
                return complete?0:1;
            }
            // Use exactly the server's target/draft/attention/capture union,
            // rather than a partial prefill-only scratch estimate.
            if (tiers) {
                const auto proofs=size_startup_execution_tiers(*target,*draft,buft,history,rows,!text_phase);
                for (const auto &p:proofs) {
                    std::printf("{\"proof_mode\":\"startup_tier\",\"complete\":%s,\"rows\":%d,"
                        "\"floor\":%llu,\"kernel_pool\":%llu,\"vision\":%llu,\"image_prefill_topologies\":%s}\n",
                        p.complete?"true":"false",p.maximum_prefill_rows,
                        (unsigned long long)p.execution_floor,(unsigned long long)p.kernel_pool_bytes,
                        (unsigned long long)p.vision_workspace_bytes,p.image_prefill_topologies?"true":"false");
                    if (!p.complete) return 1;
                }
                return 0;
            }
            const auto p=size_startup_execution_working_set(*target,*draft,buft,rows,false,history,nullptr,!text_phase);
            std::printf("{\"proof_mode\":\"full_startup\",\"complete\":%s,\"context\":%u,\"history\":%u,"
                "\"rows\":%d,\"physical_blocks\":%u,\"floor\":%llu,\"kernel_pool\":%llu,"
                "\"prefill_native\":%llu,\"prefill_host\":%llu,\"prefill_metadata\":%llu,"
                "\"shared_hc\":%llu,\"verifier\":%llu,\"mtp\":%llu,\"vision\":%llu}\n",
                p.complete?"true":"false",request.max_context,history,rows,request.physical_blocks,
                (unsigned long long)p.execution_floor,(unsigned long long)p.kernel_pool_bytes,
                (unsigned long long)p.prefill_native,(unsigned long long)p.prefill_host,
                (unsigned long long)p.prefill_metadata,(unsigned long long)p.shared_hc,
                (unsigned long long)p.verifier,(unsigned long long)p.mtp,
                (unsigned long long)p.vision_workspace_bytes);
            if (!p.complete) std::fprintf(stderr,"%s\n",p.reason.c_str());
            return p.complete?0:1;
        }
        DeepSeek4PrefillOwnerRequest prefill;
        prefill.images=request.images;prefill.max_context=request.max_context;
        prefill.include_image_topologies=!text_phase;
        prefill.maximum_chunk_rows=integer(argv[4],128,8192);
        prefill.backend_capabilities=request.backend_capabilities;
        if(positional_argc>=8)prefill.history_ceiling=integer(argv[7],prefill.maximum_chunk_rows,request.max_context);
        auto p=deepseek4_size_prefill_owner_envelope(target->weights(),buft,prefill);
        const auto verifier=size_paged_verifier_working_set(*target,buft,false,
            uint32_t(prefill.history_ceiling));
        if(!verifier.supported)throw std::runtime_error(verifier.reason);
        std::printf("{\"context\":%u,\"rows\":%d,\"native\":%zu,\"host\":%zu,"
          "\"metadata\":%zu,\"cache_selection\":%zu,\"transport\":%zu,\"shared_phase\":%zu,"
          "\"retained_small_ffn\":%zu,\"attention\":%zu,\"ffn\":%zu,"
          "\"attention_arena\":%zu,\"ffn_arena\":%zu,\"hc_pre\":%zu,\"hc_post\":%zu,\"engram\":%zu,\"kernel_pool\":%zu,\"verifier\":%zu,\"verifier_pool\":%zu,\"capture_layers\":%zu}\n",
          request.max_context,prefill.maximum_chunk_rows,p.native_bytes,p.host_bytes,p.metadata_bytes,
          p.cache_and_selection_bytes,p.native_transport_bytes,p.shared_attention_ffn_bytes,
          p.retained_small_ffn_bytes,p.attention_only_bytes,p.ordinary_ffn_bytes,
          p.attention_arena_bytes,p.ordinary_ffn_arena_bytes,p.hc_pre_bytes,p.hc_post_bytes,p.engram_apply_bytes,p.kernel_scratch.total_charge,
          verifier.mandatory_bytes,verifier.kernel_scratch.total_charge,request.capture_layers.size());
    } catch(const std::exception &e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
