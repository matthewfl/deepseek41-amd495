#include "prefill_phase_arena_policy.h"
#include "startup_execution_profile.h"
#include "startup_physical_readmission.h"
#include "startup_execution_working_set.h"
#include "prepared_model_descriptors.h"
#include "prepared_dspark_descriptors.h"
#include "deepseek4_dspark.h"
#include "deepseek4_engram.h"
#include "deepseek4_prefill_owners.h"
#include "paged_verifier_working_set.h"
#include "mtp_graph_working_set.h"
#include "mtp_kernel_scratch_accumulator.h"
#include "startup_workspace_plan.h"
#include "paged_mtp_cohort_working_set.h"
#include "mxfp8_hilo_allocation_proof.h"
#include <algorithm>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <cstring>
namespace luce::common {
StartupExecutionWorkingSet size_startup_execution_working_set(
        PreparedModelDescriptors &target, const PreparedDSparkDescriptors &draft,
        ggml_backend_buffer_type_t buft, int maximum_prefill_rows) {
    return size_startup_execution_working_set(target,draft,buft,maximum_prefill_rows,false);
}
StartupExecutionWorkingSet size_startup_execution_working_set(
        PreparedModelDescriptors &target, const PreparedDSparkDescriptors &prepared_draft,
        ggml_backend_buffer_type_t buft, int maximum_prefill_rows,
        bool preserve_concurrent_captures, uint32_t history_ceiling, StartupExecutionSizingCache *cache,
        bool include_image_topologies,
        const DeepSeek4PrefillOwnerRequest *exact_interval,
        DeepSeek4PrefillOwnerPlan *interval_receipt) {
    StartupExecutionWorkingSet result;
    try {
        using luce::deepseek4::workspace_add;
        const auto page = [](uint64_t bytes) {
            return luce::deepseek4::workspace_align(bytes, 4096);
        };
        const auto &w = target.weights();
        const auto &draft = prepared_draft.drafter();
        const auto &facts = target.verification_inputs();
        if (!buft || target.source_identity() != prepared_draft.source_identity())
            throw std::invalid_argument("target/draft startup provenance mismatch");
        if (cache && (&cache->target != &target || &cache->draft != &prepared_draft || cache->buft != buft))
            throw std::invalid_argument("startup sizing cache descriptor/backend mismatch");
        if (!facts.backend_capabilities || !facts.backend_capabilities->hip_backend ||
            w.n_layer != 40 || w.n_embd != 5120 || w.n_hc != 4 || w.head_dim != 512 ||
            w.n_expert != 384 || w.n_vocab != 129280 || !w.shared_index_topk ||
            !w.engram.present() || !luce::deepseek4::typed_startup_execution_profile(
                target.cache().plan.slots, target.cache().plan.max_ctx) ||
            facts.capture_layers != draft.capture_layer_ids ||
            facts.capture_layers.size() != size_t(draft.n_target_layers))
            throw std::invalid_argument("unsupported normal startup execution profile");
        const int window = std::min(w.n_swa, draft.core.n_swa);
        if (window < 1)
            throw std::invalid_argument("invalid startup draft feature window");
        DeepSeek4PrefillOwnerRequest request;
        request.profiled_experts=facts.profiled_experts;
        request.images = !w.layers.empty() && w.layers[0].ffn_gate_bias_vl;
        request.include_image_topologies=include_image_topologies;
        result.image_prefill_topologies=request.images && include_image_topologies;
        request.max_context = int(target.cache().plan.max_ctx);
        // Select among producer-sized topology families; each tier
        // retains its complete producer-derived ownership allowance.
        if (maximum_prefill_rows != 8192 && maximum_prefill_rows != 4096 && maximum_prefill_rows != 3072 && maximum_prefill_rows != 2048 &&
            !(maximum_prefill_rows == 1280 && request.images) &&
            !(maximum_prefill_rows == 512 || maximum_prefill_rows == 256 || maximum_prefill_rows == 128))
            throw std::invalid_argument("unsupported startup prefill topology tier");
        request.maximum_chunk_rows = maximum_prefill_rows;
        request.history_ceiling = history_ceiling;
        request.bounded_cache = history_ceiling != 0;
        request.backend_capabilities = facts.backend_capabilities;
        request.capture = DeepSeek4PagedTargetCapturePlan{facts.capture_layers, size_t(window)};
        DeepSeek4PrefillOwnerEnvelope prefill;
        if(exact_interval) {
            if(!interval_receipt || include_image_topologies || exact_interval->images ||
                    exact_interval->include_image_topologies ||
                    exact_interval->max_context!=request.max_context ||
                    exact_interval->maximum_chunk_rows!=maximum_prefill_rows ||
                    exact_interval->history_ceiling<=exact_interval->end_token ||
                    exact_interval->history_ceiling>int(history_ceiling))
                throw std::invalid_argument("invalid exact interval execution geometry");
            // Bind provenance/capture/backend facts from immutable descriptors;
            // only request-owned interval geometry comes from the caller.
            request.images=false;request.include_image_topologies=false;
            // The private chronological cache covers this quantum only. The
            // verifier below independently covers all committed peer history.
            request.history_ceiling=exact_interval->history_ceiling;
            request.prefix_tokens=exact_interval->prefix_tokens;
            request.true_prompt_tokens=exact_interval->true_prompt_tokens;
            request.dependency_tokens=exact_interval->dependency_tokens;
            request.first_token=exact_interval->first_token;
            request.end_token=exact_interval->end_token;
            request.checkpoint=exact_interval->checkpoint;
            request.decoders_present=exact_interval->decoders_present;
            request.allocator_max_chunk_bytes=exact_interval->allocator_max_chunk_bytes;
            request.retain_diagnostics=true;
            auto plan=deepseek4_size_prefill_interval(w,buft,request);
            if(!plan.concrete_interval || plan.intervals.empty())
                throw std::runtime_error("incomplete concrete interval receipt");
            prefill.native_bytes=plan.peak_stager_native_bytes;
            prefill.host_bytes=plan.peak_stager_host_bytes;
            prefill.metadata_bytes=plan.peak_stager_metadata_bytes;
            prefill.shared_hc_native_bytes=plan.shared_hc_native_bytes;
            prefill.shared_hc_host_bytes=plan.shared_hc_host_bytes;
            prefill.shared_hc_metadata_bytes=plan.shared_hc_metadata_bytes;
            prefill.cache_and_selection_bytes=workspace_add(page(plan.cache_native_bytes),page(plan.selection_native_bytes));
            for(const auto &chunk:plan.chunks)
                prefill.native_transport_bytes=std::max(prefill.native_transport_bytes,size_t(page(chunk.native_transport_bytes)));
            prefill.kernel_scratch=plan.kernel_scratch;
            *interval_receipt=std::move(plan);
            result.image_prefill_topologies=false;
        } else {
            prefill=deepseek4_size_prefill_owner_envelope(w,buft,request);
        }
        // Verifier topology depends on history/capture ownership, not prefill
        // rows. Each row class still sizes its own uncached prefill envelope.
        const auto verifier_key = std::make_pair(history_ceiling, preserve_concurrent_captures);
        PagedVerifierWorkingSet verifier;
        if (cache && cache->verifiers.count(verifier_key))
            verifier = cache->verifiers.at(verifier_key);
        else {
            verifier = size_paged_verifier_working_set(target, buft,preserve_concurrent_captures,history_ceiling);
            if (cache && verifier.supported) cache->verifiers.emplace(verifier_key, verifier);
        }
        if (!verifier.supported)
            throw std::runtime_error("verifier working set: " + verifier.reason);
        const auto mtp = cache && cache->mtp ? *cache->mtp :
            size_mtp_graph_working_set(prepared_draft, w.output, buft, {window, true});
        if (cache && !cache->mtp) cache->mtp = mtp;
        auto kernel = absent_graph_kernel_scratch();
        for (const auto *part : std::initializer_list<const GraphKernelScratchEstimate *>{&prefill.kernel_scratch, &verifier.kernel_scratch,
                                  &mtp.kernel_scratch}) {
            if (!part->complete)
                throw std::runtime_error("startup kernel scratch: " + part->reason);
            merge_mtp_evaluation_scratch(kernel, *part, "startup");
        }
        result.kernel_pool_bytes = page(kernel.total_charge);
        result.prefill_native = page(prefill.native_bytes);
        result.prefill_host = page(prefill.host_bytes);
        result.prefill_metadata = page(prefill.metadata_bytes);
        result.shared_hc = workspace_add(page(prefill.shared_hc_native_bytes),
            workspace_add(page(prefill.shared_hc_host_bytes), page(prefill.shared_hc_metadata_bytes)));
        const uint64_t verifier_kernel = page(verifier.kernel_scratch.total_charge);
        if (verifier.mandatory_bytes < verifier_kernel)
            throw std::runtime_error("verifier kernel ownership exceeds total");
        result.verifier = verifier.mandatory_bytes - verifier_kernel;
        result.mtp = page(mtp.total_bytes); // The MTP result excludes its pool already.
        DeepSeek4EngramHasher hasher;
        std::string error;
        if (!hasher.init(w, &error))
            throw std::invalid_argument("startup Engram metadata: " + error);
        result.engram_immutable = page(hasher.immutable_storage_bytes());
        // Existing reserved platform residual: graph allocator/control objects,
        // small backend/host bookkeeping and MTP vector malloc padding remain
        // classified here. Never spend this as optional cache or kernel space.
        // Normal workspace qualification must still validate the real residual.
        result.opaque_platform = uint64_t(1) << 30;
        // Four HIP replay executables have a separate, additional reservation.
        // Preserve the entire historical platform bound above.
        result.opaque_replay = uint64_t(256) << 20;
        for (uint64_t owner : {result.prefill_native, result.prefill_host,
                result.prefill_metadata, result.shared_hc, result.verifier,
                result.mtp, result.engram_immutable, result.opaque_platform, result.opaque_replay,
                result.kernel_pool_bytes})
            result.execution_floor = workspace_add(result.execution_floor, owner);
        add_startup_vision_workspace(result, request.images);
        result.maximum_prefill_rows = request.maximum_chunk_rows;
        result.history_ceiling = history_ceiling ? history_ceiling : target.cache().plan.max_ctx;
        // Operating-history profiles use the existing fenced phase handoff:
        // the gathered runtime is retired before staging, and every stager
        // child/native graph is retired before gathered target execution.
        if (history_ceiling) {
            // Cached KV, selection tables and private chunk inputs survive
            // a layer-boundary yield. Only retired graph arenas are shared.
            result.prefill_resumable_native = workspace_add(page(prefill.cache_and_selection_bytes),
                page(prefill.native_transport_bytes));
            if (result.prefill_resumable_native>result.prefill_native)
                throw std::logic_error("resumable prefill owners exceed native allocation proof");
            result.phase_exclusive_saved = std::min(
                result.prefill_native-result.prefill_resumable_native,result.verifier);
            result.execution_floor -= result.phase_exclusive_saved;
        }
        result.complete = true;
    } catch (const std::exception &error) {
        result.complete = false;
        result.reason = error.what();
        result.execution_floor = 0;
    }
    return result;
}
StartupExecutionWorkingSet size_startup_cohort_execution_working_set(
        PreparedModelDescriptors &target, const PreparedDSparkDescriptors &draft,
        ggml_backend_buffer_type_t buft) {
    auto result=size_startup_execution_working_set(target,draft,buft,512,true);
    if(!result.complete)return result;
    try {
        using luce::deepseek4::workspace_add;
        const auto wide=size_paged_mtp_cohort_working_set(target,buft,131072,139264);
        if(!wide.supported || !wide.kernel_scratch.complete)
            throw std::runtime_error("cohort execution envelope: "+wide.reason);
        const uint64_t pool=luce::deepseek4::workspace_align(wide.kernel_scratch.total_charge,4096);
        if(wide.mandatory_bytes<pool || result.execution_floor<result.verifier ||
            result.execution_floor-result.verifier<result.kernel_pool_bytes)
            throw std::runtime_error("cohort execution ownership inconsistent");
        // Only one target graph evaluates at a time. Older cached graphs are
        // optional evictable owners. Full-capacity legacy verification remains
        // charged to cover AR fallback at401408, independently of this band.
        const uint64_t fixed=result.execution_floor-result.verifier-result.kernel_pool_bytes;
        result.verifier=std::max(result.verifier,wide.mandatory_bytes-pool);
        result.kernel_pool_bytes=std::max(result.kernel_pool_bytes,pool);
        result.execution_floor=workspace_add(fixed,workspace_add(result.verifier,result.kernel_pool_bytes));
        result.phase_exclusive_saved=std::min(result.prefill_native,result.verifier);
        // The engine retires the complete gathered runtime before bulk work,
        // and the complete prefill runtime before resuming gathered execution.
        // All prefill HOST/METADATA charges remain summed even after their
        // owners retire: worker stacks/allocator residuals receive no credit.
        // Canonical KV, features, HC mirrors, draft and opaque owners remain
        // separate charges. A pending async stager child blocks the handoff.
        result.execution_floor-=result.phase_exclusive_saved;
        const auto hilo=luce::deepseek4::prove_mxfp8_hilo_allocation_profile(buft,
            luce::deepseek4::Mxfp8HiloSizingPolicy::native_and_hilo_allocation_union);
        if(hilo.complete) {
            // A scalar native pool receipt does not expose its transient/memo
            // decomposition. Retain it in full and add only the largest NEW
            // cold request class, not a sum across roles, layers or receipts.
            result.kernel_pool_bytes=workspace_add(result.kernel_pool_bytes,hilo.largest_pool_charge);
            result.execution_floor=workspace_add(result.execution_floor,hilo.largest_pool_charge);
            result.cohort_hilo_allocation_complete=true;
            result.cohort_hilo_pool_request=hilo.largest_raw_request;
            result.cohort_hilo_pool_charge=hilo.largest_pool_charge;
        }
        std::fprintf(stderr,"[ds41-hilo-allocation] complete=%d raw_request=%zu cold_charge=%zu "
            "numerical_enable=0 reason=%s\n",hilo.complete,hilo.largest_raw_request,
            hilo.largest_pool_charge,hilo.reason.c_str());
        result.cohort_rows=wide.maximum_rows;result.cohort_min_context=wide.minimum_context;
        result.cohort_max_context=wide.maximum_context;result.cohort_topology_families=wide.topology_families;
    } catch(const std::exception &error) {
        result.complete=false;result.reason=error.what();result.execution_floor=0;
        result.cohort_rows=0;result.cohort_min_context=0;result.cohort_max_context=0;
    }
    return result;
}
StartupExecutionWorkingSet size_startup_ar_execution_working_set(
        PreparedModelDescriptors &target, ggml_backend_buffer_type_t buft, int rows) {
    StartupExecutionWorkingSet result;
    try {
        using luce::deepseek4::workspace_add;
        const auto page=[](uint64_t n){return luce::deepseek4::workspace_align(n,4096);};
        const auto &w=target.weights();const auto &facts=target.verification_inputs();
        rows=luce::deepseek4::startup_execution_tier_rows(target.cache().plan.slots,
            !w.layers.empty() && w.layers[0].ffn_gate_bias_vl,
            std::min(target.cache().plan.max_ctx,uint32_t(std::max(rows,128))),rows).front();
        if(!buft||!facts.backend_capabilities||!facts.backend_capabilities->hip_backend||
            !luce::deepseek4::typed_startup_execution_profile(target.cache().plan.slots,target.cache().plan.max_ctx)||
            w.n_layer!=40||w.n_embd!=5120||w.n_hc!=4||w.head_dim!=512||w.n_expert!=384||
            w.n_vocab!=129280||!w.shared_index_topk||!w.engram.present()||!facts.capture_layers.empty()||
            (rows!=128&&rows!=256&&rows!=512&&rows!=1280&&rows!=2048&&rows!=3072&&rows!=4096&&rows!=8192))
            throw std::invalid_argument("unsupported complete AR execution profile");
        // Both startup and physical readmission use the same native build policy.
        // The physical stager additionally enforces GPU HC/device-only ownership.
        for(const char *key:{"LUCE_DS41_MONOLITHIC_LAYER_MAJOR","LUCE_DS41_MONOLITHIC_PREFILL_FLASH",
                "LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC","LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL",
                "LUCE_DS41_DEVICE_ONLY_PREFILL","LUCE_DS4_PREFILL_F16_KV_ALL",
                "LUCE_DS41_CAUSAL_DECODER_TAIL","LUCE_DS41_KV_ONLY_SOURCE_PREFIX",
                "LUCE_DS4_ENGRAM_DEVICE","LUCE_DS41_LAYER_SCOPED_ENGRAM_KEYS"}) {
            const char *value=std::getenv(key);
            if(!value||std::strcmp(value,"1"))throw std::invalid_argument(std::string("AR execution policy requires ")+key+"=1");
        }
        DeepSeek4PrefillOwnerRequest request;
        request.profiled_experts=facts.profiled_experts;
        request.images = !w.layers.empty() && w.layers[0].ffn_gate_bias_vl;
        result.image_prefill_topologies=request.images;
        request.max_context=int(target.cache().plan.max_ctx);
        request.maximum_chunk_rows=rows;request.backend_capabilities=facts.backend_capabilities;
        const auto prefill=deepseek4_size_prefill_owner_envelope(w,buft,request);
        const auto verifier=size_paged_verifier_working_set(target,buft);
        if(!verifier.supported)throw std::runtime_error("AR fallback ownership: "+verifier.reason);
        auto kernel=absent_graph_kernel_scratch();
        for(const auto *part:{&prefill.kernel_scratch,&verifier.kernel_scratch}) {
            if(!part->complete)throw std::runtime_error("AR execution scratch: "+part->reason);
            merge_mtp_evaluation_scratch(kernel,*part,"AR");
        }
        result.kernel_pool_bytes=page(kernel.total_charge);
        result.prefill_native=page(prefill.native_bytes);result.prefill_host=page(prefill.host_bytes);
        result.prefill_metadata=page(prefill.metadata_bytes);
        result.shared_hc=workspace_add(page(prefill.shared_hc_native_bytes),
            workspace_add(page(prefill.shared_hc_host_bytes),page(prefill.shared_hc_metadata_bytes)));
        const auto verifier_pool=page(verifier.kernel_scratch.total_charge);
        if(verifier.mandatory_bytes<verifier_pool)throw std::runtime_error("AR fallback pool exceeds owners");
        result.verifier=verifier.mandatory_bytes-verifier_pool;
        DeepSeek4EngramHasher hasher;std::string error;
        if(!hasher.init(w,&error))throw std::runtime_error("AR Engram control metadata: "+error);
        result.engram_immutable=page(hasher.immutable_storage_bytes());
        result.opaque_platform=uint64_t(1)<<30;result.opaque_replay=uint64_t(256)<<20;
        for(uint64_t owner:{result.prefill_native,result.prefill_host,result.prefill_metadata,
                result.shared_hc,result.verifier,result.engram_immutable,result.opaque_platform,
                result.opaque_replay,result.kernel_pool_bytes})result.execution_floor=workspace_add(result.execution_floor,owner);
        add_startup_vision_workspace(result, request.images);
        result.maximum_prefill_rows=rows;result.complete=true;
    }catch(const std::exception &error){result={};result.reason=error.what();}
    return result;
}
StartupPrefillCohortWorkingSet size_startup_prefill_cohort_working_set(
        PreparedModelDescriptors &target, ggml_backend_buffer_type_t buft, int member_rows) {
    StartupPrefillCohortWorkingSet proof;
    auto &out=proof.execution;
    try {
        using luce::deepseek4::workspace_add;
        const auto page=[](uint64_t n){return luce::deepseek4::workspace_align(n,4096);};
        const auto &w=target.weights();const auto &facts=target.verification_inputs();
        if((member_rows!=512 && member_rows!=1024 && member_rows!=2048)||!buft||!facts.backend_capabilities||!facts.backend_capabilities->hip_backend||
            target.cache().plan.slots!=4||target.cache().plan.max_ctx!=401408||
            w.n_layer!=40||w.n_embd!=5120||w.n_hc!=4||w.head_dim!=512||w.n_expert!=384||
            w.n_vocab!=129280||!w.shared_index_topk||!w.engram.present()||!facts.capture_layers.empty())
            throw std::invalid_argument("unsupported complete prefill cohort profile");
        for(const char *key:{"LUCE_DS41_MONOLITHIC_LAYER_MAJOR","LUCE_DS41_MONOLITHIC_PREFILL_FLASH",
                "LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC","LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL",
                "LUCE_DS41_DEVICE_ONLY_PREFILL","LUCE_DS4_PREFILL_F16_KV_ALL",
                "LUCE_DS41_CAUSAL_DECODER_TAIL","LUCE_DS41_KV_ONLY_SOURCE_PREFIX",
                "LUCE_DS4_ENGRAM_DEVICE","LUCE_DS41_LAYER_SCOPED_ENGRAM_KEYS"}) {
            const char *v=std::getenv(key);
            if(!v||std::strcmp(v,"1"))throw std::invalid_argument(std::string("cohort policy requires ")+key+"=1");
        }
        DeepSeek4PrefillCohortOwnerRequest request;
        request.profiled_experts=facts.profiled_experts;
        request.member_rows=member_rows;
        request.backend_capabilities=facts.backend_capabilities;
        const auto cohort=deepseek4_size_prefill_cohort_owners(w,buft,request);
        if(!cohort.complete)throw std::runtime_error(cohort.reason);
        DeepSeek4PrefillOwnerRequest ordinary_request;
        ordinary_request.profiled_experts=facts.profiled_experts;
        ordinary_request.images = !w.layers.empty() && w.layers[0].ffn_gate_bias_vl;
        ordinary_request.max_context=401408;ordinary_request.maximum_chunk_rows=512;
        ordinary_request.backend_capabilities=facts.backend_capabilities;
        const auto ordinary=deepseek4_size_prefill_owner_envelope(w,buft,ordinary_request);
        const auto fallback=size_paged_verifier_working_set(target,buft);
        if(!fallback.supported)throw std::runtime_error(fallback.reason);
        auto kernel=absent_graph_kernel_scratch();
        for(const auto *p:{&cohort.kernel_scratch,&ordinary.kernel_scratch,&fallback.kernel_scratch}){
            if(!p->complete)throw std::runtime_error(p->reason);
            merge_mtp_evaluation_scratch(kernel,*p,"prefill cohort");
        }
        // Conditional policy: not a claim that sampled allocator maxima bound
        // every geometry. Complete per-request planning must select a fitting
        // band BEFORE payload allocation; ordinary512 remains fully charged.
        const bool canonical=member_rows==2048 && cohort.canonical_phase_arena_bytes && prefill_canonical_phase_policy();
        proof.cohort_native=page(canonical?prefill_canonical_phase_native_bytes(
            cohort.native_bytes,cohort.shared_phase,cohort.canonical_phase_arena_bytes):cohort.native_bytes);
        proof.cohort_host=page(workspace_add(cohort.host_bytes,canonical?prefill_phase_preflight_host_bytes:0));
        out.prefill_cohort_phase_arena_bytes=canonical?cohort.canonical_phase_arena_bytes:0;
        out.prefill_cohort_packed_arena_bytes=canonical?cohort.packed_ffn_arena:0;
        proof.cohort_metadata=page(cohort.metadata_bytes);
        proof.cohort_prefill_bytes=workspace_add(proof.cohort_native,
            workspace_add(proof.cohort_host,proof.cohort_metadata));
        proof.ordinary_prefill_bytes=workspace_add(page(ordinary.native_bytes),
            workspace_add(page(ordinary.host_bytes),page(ordinary.metadata_bytes)));
        // Both modes require the same ONE bank try_begin_stager generation.
        // Transition is legal only after child owners fence/retire and the
        // bank is ready_for_staging. No pointer/phase-label credit substitutes
        // for that physical retirement. Gathered fallback can coexist below.
        const bool choose_cohort=proof.cohort_prefill_bytes>=proof.ordinary_prefill_bytes;
        out.image_prefill_topologies=ordinary_request.images;
        out.prefill_native=choose_cohort?proof.cohort_native:page(ordinary.native_bytes);
        out.prefill_host=choose_cohort?proof.cohort_host:page(ordinary.host_bytes);
        out.prefill_metadata=choose_cohort?proof.cohort_metadata:page(ordinary.metadata_bytes);
        if(cohort.shared_hc_native_bytes!=ordinary.shared_hc_native_bytes||
            cohort.shared_hc_host_bytes!=ordinary.shared_hc_host_bytes||
            cohort.shared_hc_metadata_bytes!=ordinary.shared_hc_metadata_bytes)
            throw std::runtime_error("prefill modes disagree on shared HC ownership");
        out.shared_hc=workspace_add(page(cohort.shared_hc_native_bytes),
            workspace_add(page(cohort.shared_hc_host_bytes),page(cohort.shared_hc_metadata_bytes)));
        const auto fallback_pool=page(fallback.kernel_scratch.total_charge);
        if(fallback.mandatory_bytes<fallback_pool)throw std::runtime_error("fallback pool exceeds owners");
        out.verifier=fallback.mandatory_bytes-fallback_pool;
        out.kernel_pool_bytes=page(kernel.total_charge);
        DeepSeek4EngramHasher hasher;std::string error;
        if(!hasher.init(w,&error))throw std::runtime_error(error);
        out.engram_immutable=page(hasher.immutable_storage_bytes());
        out.opaque_platform=uint64_t(1)<<30;out.opaque_replay=uint64_t(256)<<20;
        for(uint64_t n:{out.prefill_native,out.prefill_host,out.prefill_metadata,out.shared_hc,
                out.verifier,out.kernel_pool_bytes,out.engram_immutable,out.opaque_platform,out.opaque_replay})
            out.execution_floor=workspace_add(out.execution_floor,n);
        proof.packed_ffn=cohort.packed_ffn;proof.serial_attention=cohort.serial_attention;
        proof.histories_and_selections=cohort.histories_and_selections;
        proof.retained_boundary=cohort.retained_collapsed_and_split;
        proof.packed_graph_nodes=cohort.packed_ffn_nodes;
        proof.members=4;proof.history_ceiling=131072;proof.member_rows=member_rows;
        out.maximum_prefill_rows=512;
        out.prefill_cohort_members=4;out.prefill_cohort_history=131072;out.prefill_cohort_member_rows=member_rows;
        add_startup_vision_workspace(out, ordinary_request.images);
        out.complete=true;
    }catch(const std::exception &e){out={};out.reason=e.what();}
    return proof;
}
ArKernelPoolWorkingSet size_ar_kernel_pool_working_set(
        PreparedModelDescriptors &target, ggml_backend_buffer_type_t buft) {
    ArKernelPoolWorkingSet result;
    try {
        const auto &w = target.weights();
        const auto &facts = target.verification_inputs();
        if (!buft || !facts.backend_capabilities || !facts.backend_capabilities->hip_backend ||
            target.cache().plan.slots != 4 || target.cache().plan.max_ctx != 401408 ||
            w.n_layer != 40 || w.n_embd != 5120 || w.n_hc != 4 || w.head_dim != 512 ||
            w.n_expert != 384 || w.n_vocab != 129280 || !w.shared_index_topk ||
            !w.engram.present() || !facts.capture_layers.empty())
            throw std::invalid_argument("unsupported four-stream AR kernel profile");
        DeepSeek4PrefillOwnerRequest request;
        request.profiled_experts=facts.profiled_experts;
        request.images = !w.layers.empty() && w.layers[0].ffn_gate_bias_vl;
        request.max_context = int(target.cache().plan.max_ctx);
        request.maximum_chunk_rows = 4096;
        request.backend_capabilities = facts.backend_capabilities;
        const auto prefill = deepseek4_size_prefill_owner_envelope(w, buft, request);
        const auto verifier = size_paged_verifier_working_set(target, buft);
        if (!verifier.supported)
            throw std::runtime_error("AR verifier scratch: " + verifier.reason);
        auto kernel = absent_graph_kernel_scratch();
        for (const auto *part : {&prefill.kernel_scratch, &verifier.kernel_scratch}) {
            if (!part->complete)
                throw std::runtime_error("AR kernel scratch: " + part->reason);
            merge_mtp_evaluation_scratch(kernel, *part, "AR");
        }
        result.kernel_pool_bytes = luce::deepseek4::workspace_align(kernel.total_charge, 4096);
        if (!result.kernel_pool_bytes)
            throw std::runtime_error("empty AR kernel scratch envelope");
        result.maximum_prefill_rows = request.maximum_chunk_rows;
        result.complete = true;
    } catch (const std::exception &error) {
        result.reason = error.what();
    }
    return result;
}
StartupExecutionTiers size_startup_execution_tiers(
        PreparedModelDescriptors &target, const PreparedDSparkDescriptors &draft,
        ggml_backend_buffer_type_t buft, uint32_t history_ceiling, int requested_prefill_rows,
        bool include_image_topologies) {
    StartupExecutionTiers tiers;
    const auto &w = target.weights();
    const auto rows = luce::deepseek4::startup_execution_tier_rows(target.cache().plan.slots,
        !w.layers.empty() && w.layers[0].ffn_gate_bias_vl, target.cache().plan.max_ctx, requested_prefill_rows);
    StartupExecutionSizingCache sizing{target, draft, buft, {}, {}};
    for (size_t i = 0; i < tiers.size(); ++i) {
        tiers[i] = size_startup_execution_working_set(target, draft, buft, rows[i], false, history_ceiling, &sizing, include_image_topologies);
        if (!tiers[i].complete)
            throw std::runtime_error("startup execution tier sizing incomplete: " + tiers[i].reason);
    }
    // Each startup tier funds its own warm geometry. Larger row/history
    // requirements remain immutable metadata proofs and are admitted on demand.
    // This entry point is used before encoder materialization. Keep the
    // full graph/kernel capability, but do not promise absent encoder owners
    // in the text startup floor. Image-tier requests retain their allowance.
    for (auto &tier:tiers) omit_absent_startup_encoder(tier,!include_image_topologies);
    return tiers;
}
} // namespace luce::common
