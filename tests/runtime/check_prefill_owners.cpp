// Header/topology-only owner accounting; never allocates checkpoint payloads.
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/prepared_model_descriptors.h"
#include "prefill/random_target_fixture.h"
#include "ggml-cpu.h"
#include "deepseek4/paged_verifier_working_set.h"
#include "deepseek4/mtp_kernel_scratch_accumulator.h"
#include "deepseek4/startup_workspace_plan.h"
#include "deepseek4/startup_execution_working_set.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;

static void report(const DeepSeek4PrefillOwnerPlan &p) {
    std::printf("prefill owners cache_native=%zu cache_metadata=%zu selection_native=%zu "
        "prompt=%zu feature_window=%zu feature_hc=%zu shared_hc_native=%zu "
        "shared_hc_host=%zu shared_hc_metadata=%zu hash_host=%zu "
        "peak_native=%zu peak_host=%zu peak_metadata=%zu all_temporary_native_bound=%zu "
        "chunks=%zu intervals=%zu\n", p.cache_native_bytes, p.cache_metadata_bytes,
        p.selection_native_bytes, p.prompt_tokens_bytes, p.feature_window_bytes,
        p.feature_hc_scratch_bytes, p.shared_hc_native_bytes, p.shared_hc_host_bytes,
        p.shared_hc_metadata_bytes, p.cache_hash_host_bytes, p.peak_stager_native_bytes,
        p.peak_stager_host_bytes, p.peak_stager_metadata_bytes,
        p.peak_native_all_temporaries_bound, p.chunks.size(), p.intervals.size());
    for (const auto &c : p.chunks)
        std::printf("chunk first=%d rows=%d native_transport=%zu pinned_transport=%zu "
            "keys=%zu read_scratch=%zu reader_stack=%zu shared_graph=%zu retained_ffn=%zu hc_pre=%zu "
            "hc_post=%zu engram_apply=%zu phase_metadata=%zu host_inputs=%zu "
            "phase_sum_bound=%zu\n", c.first, c.rows, c.native_transport_bytes,
            c.pinned_transport_bytes, c.engram_keys_bytes, c.engram_read_scratch_bytes,
            c.engram_reader_stack_bytes, c.shared_attention_ffn_bytes, c.retained_ffn_bytes, c.hc_pre_bytes,
            c.hc_post_bytes, c.engram_apply_bytes, c.phase_metadata_bytes,
            c.attention_host_staging_bytes, c.phase_all_temporaries_bound);
}
// The persistent carrier holds this execution step's queries, not one column
// per historical context token. Exercise its real allocator and view bounds.
static void check_selection_step_owner() {
    DeepSeek4Weights w;
    w.shared_index_topk = true;
    w.n_indexer_top_k = 512;
    w.candidate_source_layer = 20;
    w.candidate_topk_blocks = 2048;
    auto *backend = ggml_backend_cpu_init(); assert(backend);
    Ds4IndexSelectionStore store;
    assert(store.ensure(backend, w, 4096));
    constexpr int columns = DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS;
    assert(store.rows->ne[0] == 2560 && store.rows->ne[1] == columns);
    assert(ggml_backend_buffer_get_size(store.buf) == size_t(2560) * columns * sizeof(int32_t));
    const auto generation = store.generation;
    auto *ctx = ggml_init({64 * ggml_tensor_overhead(), nullptr, true}); assert(ctx);
    for (const auto &step : {std::array<int,3>{4096, 0, 4096}, {4096, 4090, 6},
            {3072, 3010, 62}, {2048, 2040, 8}, {9, 0, 9}, {5, 0, 5},
            {2, 0, 2}, {8192, 8186, 6}}) {
        assert(store.ensure(backend, w, step[0]));
        assert(store.generation == generation && store.rows->ne[1] == columns);
        auto *view = store.view(ctx, step[1], step[2]);
        assert(view && view->ne[1] == step[2]);
    }
    assert(!store.view(ctx, columns - 2, 6));
    // Wider legacy callers still grow normally; this change only corrects the
    // bounded stager producer and does not truncate the generic runtime owner.
    assert(store.ensure(backend, w, 12288) && store.rows->ne[1] == 12288);
    assert(store.generation != generation);
    ggml_free(ctx);
    store.free();
    ggml_backend_free(backend);
}
static void check_cohort_boundary_layout() {
    DeepSeek4Weights w;w.n_embd=5120;w.n_hc=4;w.n_hash_layer=0;
    auto *ctx=ggml_init({64*ggml_tensor_overhead()+4096,nullptr,true});assert(ctx);
    const int rows[4]={512,7,1,128};
    const auto b=define_adaptive_prefill_cohort_boundary(ctx,w,rows,4);
    assert(!b.hash_ids);
    w.n_hash_layer=1;
    const auto hashed=define_adaptive_prefill_cohort_boundary(ctx,w,rows,4);
    assert(hashed.hash_ids&&ggml_nbytes(hashed.hash_ids)==size_t(648*6*4));
    assert(hashed.member_hash_ids[2]->view_offs==size_t(519*6*4));
    assert(b.total_rows==648&&b.members==4);
    size_t first=0;
    for(int i=0;i<4;++i){
        assert(b.member_collapsed[size_t(i)]->view_src==b.collapsed);
        assert(b.member_collapsed[size_t(i)]->view_offs==first*b.collapsed->nb[1]);
        assert(b.member_split[size_t(i)]->view_offs==first*b.split->nb[1]);
        assert(b.member_split[size_t(i)]->ne[1]==rows[i]);first+=size_t(rows[i]);
    }
    bool rejected=false;const int invalid[4]={512,512,0,512};
    try{(void)define_adaptive_prefill_cohort_boundary(ctx,w,invalid,4);}
    catch(const std::invalid_argument&){rejected=true;}
    assert(rejected);ggml_free(ctx);
}
static void check_fast_prefill_graph_metadata() {
    DeepSeek4Weights w;ds41_fixture::initialize_random_target_metadata(w,1);
    auto &L=w.layers[0];
    L.adaptive_profile_pointers=ggml_new_tensor_2d(w.ctx,GGML_TYPE_I64,18,6);
    L.adaptive_profile_formats=ggml_new_tensor_1d(w.ctx,GGML_TYPE_I8,18);
    auto *journal=ggml_new_tensor_1d(w.ctx,GGML_TYPE_I64,12+sizeof(ds41_sample_tail)/8);
    for(auto profile:{ServingProfile::full,ServingProfile::fast_1bit,ServingProfile::fast_2bit})
      for(bool hash:{false,true})for(bool images:{false,true})for(int rows:{6,64}) {
        DeepSeek4CachedDecodeFfnGraph graph;
        assert(ds4_define_prefill_ffn(graph,w,L,0,rows,hash,journal,nullptr,nullptr,images,profile));
        assert(graph.serving_profile==profile && graph.capture_journal==journal);
        assert(bool(graph.hash_ids)==(hash&&!images) && bool(graph.image_bias)==images);
        auto *out=graph.sg.hidden_states;
        assert(out->op==GGML_OP_DS41_BULK_FFN);
        const bool fast=profile!=ServingProfile::full;
        assert(out->src[3]==(fast?L.adaptive_profile_pointers:L.adaptive_expert_pointers));
        assert(out->src[4]==(fast?L.adaptive_profile_formats:L.adaptive_expert_formats));
        assert(graph.capture_completion->src[4]==journal);
        assert(graph.capture_completion->op_params[1]==(fast?int(profile)+1:0));
        if(fast)assert(ggml_ds41_bulk_capture_profile(out,6)==int(profile));
        size_t producers=0;
        for(int i=0;i<graph.sg.gf->n_nodes;++i)
            producers+=graph.sg.gf->nodes[i]->op==GGML_OP_DS41_BULK_FFN;
        assert(producers==1);graph.free();
    }
    {
        w.layers[1]=L;
        auto backend=ggml_backend_cpu_init();assert(backend);
        DeepSeek4Cache cache;assert(deepseek4_define_cache(w,256,cache));
        DeepSeek4PrefillSizingInputs inputs;
        inputs.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
        inputs.adaptive=true;
        const auto ordinary=deepseek4_size_prefill_layer(w,cache,0,0,64,ggml_backend_cpu_buffer_type(),inputs);
        inputs.profiled_experts=true;
        const auto combined=deepseek4_size_prefill_layer(w,cache,0,0,64,ggml_backend_cpu_buffer_type(),inputs);
        assert(combined.ffn.arena_bytes>=ordinary.ffn.arena_bytes);
        assert(combined.ffn.all_temporaries_bytes>ordinary.ffn.all_temporaries_bytes);
        assert(combined.ffn.metadata_bytes>=ordinary.ffn.metadata_bytes);
        assert(combined.attention.arena_bytes==ordinary.attention.arena_bytes);
        free_deepseek4_cache(cache);ggml_backend_free(backend);
    }
    {
        // Header-only production geometry: no expert weights are allocated.
        DeepSeek4Weights packed;ds41_fixture::initialize_random_target_metadata(packed,1);
        packed.n_layer=40;packed.n_expert=384;
        auto layer=packed.layers[0];
        layer.ffn_gate_inp=ggml_new_tensor_2d(packed.ctx,GGML_TYPE_Q8_0,5120,384);
        layer.adaptive_expert_pointers=ggml_new_tensor_2d(packed.ctx,GGML_TYPE_I64,384,6);
        layer.adaptive_expert_formats=ggml_new_tensor_1d(packed.ctx,GGML_TYPE_I8,384);
        layer.adaptive_profile_pointers=ggml_new_tensor_2d(packed.ctx,GGML_TYPE_I64,1152,6);
        layer.adaptive_profile_formats=ggml_new_tensor_1d(packed.ctx,GGML_TYPE_I8,1152);
        packed.layers.assign(40,layer);
        const auto ordinary=deepseek4_size_packed_prefill_ffn(packed,ggml_backend_cpu_buffer_type(),512,true,false);
        const auto combined=deepseek4_size_packed_prefill_ffn(packed,ggml_backend_cpu_buffer_type(),512,true,true);
        assert(combined.arena_bytes>=ordinary.arena_bytes);
        assert(combined.all_temporaries_bytes>ordinary.all_temporaries_bytes);
        assert(combined.topology_cases==2*ordinary.topology_cases);
        assert(combined.metadata_classes==ordinary.metadata_classes);
        ggml_free(packed.ctx);packed.ctx=nullptr;
    }
    auto *banks=L.adaptive_profile_pointers;L.adaptive_profile_pointers=nullptr;
    DeepSeek4CachedDecodeFfnGraph missing;bool rejected=false;
    try {(void)ds4_define_prefill_ffn(missing,w,L,0,6,false,journal,nullptr,nullptr,false,ServingProfile::fast_2bit);}
    catch(const std::invalid_argument &){rejected=true;}
    assert(rejected);missing.free();L.adaptive_profile_pointers=banks;
    ggml_free(w.ctx);w.ctx=nullptr;
}
// The concrete receipt preserves the ACTUAL quantum cone/capture endpoint;
// true prompt length remains separate identity for this restored interval.
static void check_concrete_interval() {
    setenv("LUCE_DS41_MONOLITHIC_PREFILL_FLASH","1",1);
    setenv("LUCE_DS41_PREFILL_SHARED_ARENA","1",1);
    setenv("LUCE_DS41_HC_PRE_BORROW_INPUT","1",1);
    setenv("LUCE_DS41_HC_POST_BORROW_BOUNDARY","1",1);
    setenv("LUCE_DS41_HC_POST_INPLACE","1",1);
    setenv("LUCE_DS41_CAUSAL_DECODER_TAIL","0",1);
    DeepSeek4Weights w;ds41_fixture::initialize_random_target_metadata(w,2);
    w.layers[1]=w.layers[0];
    DeepSeek4PrefillOwnerRequest request;
    request.max_context=256;request.prefix_tokens=128;request.maximum_chunk_rows=64;
    request.backend_capabilities=luce::deepseek4::graph_backend_capabilities("CPU");
    request.capture=DeepSeek4PagedTargetCapturePlan{{0,1},128};
    auto full=deepseek4_size_prefill_owners(w,ggml_backend_cpu_buffer_type(),request);
    request.first_token=64;request.end_token=128;request.true_prompt_tokens=256;
    request.allocator_max_chunk_bytes=deepseek4_serial_prefill_arena_chunk_bytes();
    auto interval=deepseek4_size_prefill_interval(w,ggml_backend_cpu_buffer_type(),request);
    assert(interval.concrete_interval && interval.chunks.size()==1 && interval.chunks[0].first==64);
    assert(interval.interval_identity.prefix_tokens==128 && interval.interval_identity.true_prompt_tokens==256 && interval.interval_identity.first_token==64);
    assert(interval.peak_stager_native_bytes<=full.peak_native_all_temporaries_bound);
    assert(interval.cache_native_bytes==full.cache_native_bytes);
    assert(interval.feature_window_bytes==full.feature_window_bytes);
    assert(interval.allocator_alignment==ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type()));
    auto repeat=deepseek4_size_prefill_interval(w,ggml_backend_cpu_buffer_type(),request);
    assert(interval.intervals.size()==repeat.intervals.size());
    for(size_t i=0;i<interval.intervals.size();++i){
        const auto &a=interval.intervals[i].phases.attention,&b=repeat.intervals[i].phases.attention;
        assert(a.topology_identity_complete && a.topology_identity==b.topology_identity);
    }
    // Real CPU allocator / real defined HC graph: external weight payloads
    // are symbolic (never read or executed). Uploaded coefficient values are
    // math-only; topology identity must match the metadata proof nonetheless.
    std::vector<ggml_tensor*> external;
    alignas(64) unsigned char symbolic[64]{};
    for(auto*t=ggml_get_first_tensor(w.ctx);t;t=ggml_get_next_tensor(w.ctx,t)){
        external.push_back(t);t->data=symbolic;
    }
    DeepSeek4PrefillHcPreGraph actual;
    actual.sg.ctx=quality_ggml_init({ds4_prefill_hc_pre_metadata,nullptr,true});assert(actual.sg.ctx);
    ds4_define_prefill_hc_pre_input(actual,w,64);
    const float coefficients[3]={.2f,.7f,1.3f};
    ds4_define_prefill_hc_pre(actual,w,w.layers[0].hc_attn_fn,w.layers[0].hc_attn_base,coefficients,64,true);
    const auto actual_id=deepseek4_prefill_topology_identity(actual.sg.gf,ggml_backend_cpu_buffer_type(),request.allocator_max_chunk_bytes,external);
    assert(actual_id==interval.intervals[0].phases.hc_pre.topology_identity);
    actual.sg.alloc=ggml_gallocr_new_with_max_chunk_size(ggml_backend_cpu_buffer_type(),request.allocator_max_chunk_bytes);
    const size_t cap=interval.chunks[0].hc_pre_bytes;
    assert(allocate_prefill_arena_checked(actual.sg.alloc,ggml_backend_cpu_buffer_type(),actual.sg.gf,request.allocator_max_chunk_bytes,cap));
    assert(ggml_gallocr_get_buffer_size(actual.sg.alloc,0)<=cap);
    for(int i=0;i<ggml_graph_n_nodes(actual.sg.gf);++i){auto*t=ggml_graph_node(actual.sg.gf,i);
        if(t->op==GGML_OP_DS4_HC){reinterpret_cast<int32_t*>(t->op_params)[3]+=1;break;}}
    assert(deepseek4_prefill_topology_identity(actual.sg.gf,ggml_backend_cpu_buffer_type(),request.allocator_max_chunk_bytes,external)!=actual_id);
    actual.free();
    for(auto*t:external)t->data=nullptr;
    request.end_token=127;bool rejected=false;
    try{(void)deepseek4_size_prefill_interval(w,ggml_backend_cpu_buffer_type(),request);}
    catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    request.end_token=128;request.decoders_present=true;
    auto decoded=deepseek4_size_prefill_interval(w,ggml_backend_cpu_buffer_type(),request);
    assert(decoded.interval_identity.decoders_present);
    request.allocator_max_chunk_bytes=0;rejected=false;
    try{(void)deepseek4_size_prefill_interval(w,ggml_backend_cpu_buffer_type(),request);}
    catch(const std::invalid_argument&){rejected=true;}assert(rejected);
    ggml_free(w.ctx);w.ctx=nullptr;
}

int main(int argc, char **argv) {
    if(argc==2 && std::string(argv[1])=="--concrete-interval"){check_concrete_interval();return 0;}
    check_cohort_boundary_layout();
    if(argc==5&&(std::string(argv[3])=="--four-ar-envelope"||std::string(argv[3])=="--four-ar-admission"||std::string(argv[3])=="--four-cohort-envelope"||std::string(argv[3])=="--four-cohort-endpoint")) {
        setvbuf(stdout,nullptr,_IONBF,0);
        const int cap=std::stoi(argv[4]);assert(cap==2048||cap==4096||(std::string(argv[3])=="--four-cohort-envelope"&&(cap==512||cap==1024)));
        PreparedModelDescriptorRequest descriptor;descriptor.slots=4;descriptor.max_context=401408;
        descriptor.physical_blocks=4*(401408/128);
        descriptor.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
        auto owner=PreparedModelDescriptors::load(argv[1],argv[2],descriptor);
        DeepSeek4PrefillOwnerRequest request;request.max_context=401408;request.maximum_chunk_rows=cap;
        request.backend_capabilities=descriptor.backend_capabilities;
        // Device allocator/architecture metadata only: no backend init, stream,
        // tensor payload allocation, weights or numerical GPU execution.
        auto *buft=ggml_backend_cuda_buffer_type(0);
        if(std::string(argv[3])=="--four-cohort-endpoint") {
            assert(cap==2048||cap==4096);
            DeepSeek4PrefillCohortOwnerRequest cohort;
            cohort.member_rows=cap;cohort.diagnostic_endpoints_only=cap==4096;
            cohort.backend_capabilities=descriptor.backend_capabilities;
            const auto e=deepseek4_size_prefill_cohort_owners(owner->weights(),buft,cohort);
            assert((cap==2048?e.complete:!e.complete) && e.packed_ffn_arena && e.serial_attention_arena);
            // Existing complete full-capacity ordinary512 proof supplies the
            // unchanged fallback/platform/mirror charges; no cohort sweep.
            const auto base=size_startup_ar_execution_working_set(*owner,buft,512);
            assert(base.complete);
            const uint64_t base_prefill=base.prefill_native+base.prefill_host+base.prefill_metadata;
            const uint64_t sampled_prefill=e.native_bytes+e.host_bytes+e.metadata_bytes;
            assert(base.execution_floor>=base_prefill+base.kernel_pool_bytes);
            const uint64_t sampled_floor=base.execution_floor-base_prefill-base.kernel_pool_bytes+
                std::max(base_prefill,sampled_prefill)+std::max(uint64_t(e.kernel_scratch.total_charge),base.kernel_pool_bytes);
            const size_t arena_phase=std::max({e.serial_attention_arena,e.packed_ffn_arena,e.ordinary_ffn_arena,e.engram_phase_bound});
            std::printf("COHORT_ARENA_COMPARISON rows=%d shared_sum=%zu shared_arena=%zu difference=%zu hypothetical_floor=%llu ADMISSION_UNPROVEN=1\n",cap,e.shared_phase,arena_phase,e.shared_phase-arena_phase,(unsigned long long)(sampled_floor-e.shared_phase+arena_phase));
            std::printf("COHORT_ENDPOINT_DIAGNOSTIC complete=0 rows=%d history=%d configured=%d packed_cases=%zu packed_classes=%zu attention_sum=%zu attention_arena=%zu ordinary_ffn_arena=%zu packed_sum=%zu packed_arena=%zu shared_phase=%zu histories=%zu transport=%zu boundary=%zu native=%zu host=%zu metadata=%zu pool=%zu sampled_floor=%llu NO_ADMISSION=1 reason=%s\n",
                cap,e.history_ceiling,e.configured_context,e.packed_topology_cases,e.packed_metadata_classes,
                e.serial_attention,e.serial_attention_arena,e.ordinary_ffn_arena,e.packed_ffn,e.packed_ffn_arena,
                e.shared_phase,e.histories_and_selections,e.member_transport,e.retained_collapsed_and_split,
                e.native_bytes,e.host_bytes,e.metadata_bytes,e.kernel_scratch.total_charge,
                (unsigned long long)sampled_floor,e.reason.c_str());
            return 0;
        }
        if(std::string(argv[3])=="--four-cohort-envelope") {
            DeepSeek4PrefillCohortOwnerRequest cohort;
            cohort.member_rows=cap;
            cohort.backend_capabilities=descriptor.backend_capabilities;
            const auto e=deepseek4_size_prefill_cohort_owners(owner->weights(),buft,cohort);
            assert(e.complete&&e.reason.empty()&&e.packed_ffn&&e.packed_ffn_arena&&e.packed_ffn_nodes);
            assert(e.member_control_bytes&&e.coordinator_control_bytes);
            const size_t serial_attention=(48u<<20)+size_t(cap)*(32u<<10);
            assert(e.member_serial_attention_metadata==serial_attention);
            assert(e.retired_attention_metadata_credit==3*serial_attention);
            if(cap==2048)assert(e.retired_attention_metadata_credit==(336u<<20));
            std::printf("COHORT_ATTENTION_METADATA single=%zu retired_duplicates=%zu ordinary_unchanged=1\n",
                e.member_serial_attention_metadata,e.retired_attention_metadata_credit);
            assert(e.packed_metadata_classes>=1&&e.packed_metadata_classes<=4);
            assert(e.packed_topology_cases==40+e.packed_metadata_classes*(4*(cap-5)-1));
            std::printf("COHORT_PACKED_FAMILY uniform_rows_min=6 uniform_rows_max=%d member_count_min=1 member_count_max=4 metadata_classes=%zu measured_graphs=%zu\n",
                cap,e.packed_metadata_classes,e.packed_topology_cases);
            std::printf("COHORT_CONTROL members=%zu coordinator=%zu packed_metadata=%zu boundary_metadata=%zu\n",
                e.member_control_bytes,e.coordinator_control_bytes,adaptive_prefill_packed_metadata_bytes,
                adaptive_prefill_cohort_boundary_metadata_bytes(false));
            assert(e.configured_context==401408&&e.history_ceiling==131072&&e.total_rows==4*cap);
            assert(e.histories_and_selections==2118877184ULL);
            if(cap==512)assert(e.retained_collapsed_and_split==42139648ULL);
            std::printf("COHORT_OWNER_COMPONENTS complete=%d configured=%d history=%d total_rows=%d histories_selections=%zu member_transport=%zu retained_boundary=%zu serial_attention=%zu packed_ffn=%zu shared_phase=%zu native=%zu host=%zu metadata=%zu kernel=%zu reason=%s\n",
                e.complete,e.configured_context,e.history_ceiling,e.total_rows,
                e.histories_and_selections,e.member_transport,e.retained_collapsed_and_split,
                e.serial_attention,e.packed_ffn,e.shared_phase,e.native_bytes,e.host_bytes,
                e.metadata_bytes,e.kernel_scratch.total_charge,e.reason.c_str());
            const auto full=size_startup_prefill_cohort_working_set(*owner,buft,cap);
            assert(full.execution.complete&&full.execution.execution_floor);
            assert(full.members==4&&full.history_ceiling==131072&&full.member_rows==cap);
            assert(full.execution.prefill_cohort_members==4&&full.execution.prefill_cohort_history==131072&&
                full.execution.prefill_cohort_member_rows==cap);
            assert(full.requires_generation_retirement_fence);
            assert(full.execution.prefill_native+full.execution.prefill_host+full.execution.prefill_metadata==
                std::max(full.cohort_prefill_bytes,full.ordinary_prefill_bytes));
            std::printf("COHORT_EXECUTION complete=%d floor=%llu kernel=%llu cohort_prefill=%llu ordinary_prefill=%llu selected_prefill=%llu shared_hc=%llu fallback=%llu engram=%llu platform=%llu replay=%llu packed_arena=%zu packed_nodes=%zu generation_retirement_fence=%d\n",
                full.execution.complete,(unsigned long long)full.execution.execution_floor,
                (unsigned long long)full.execution.kernel_pool_bytes,(unsigned long long)full.cohort_prefill_bytes,
                (unsigned long long)full.ordinary_prefill_bytes,
                (unsigned long long)(full.execution.prefill_native+full.execution.prefill_host+full.execution.prefill_metadata),
                (unsigned long long)full.execution.shared_hc,(unsigned long long)full.execution.verifier,
                (unsigned long long)full.execution.engram_immutable,(unsigned long long)full.execution.opaque_platform,
                (unsigned long long)full.execution.opaque_replay,e.packed_ffn_arena,e.packed_ffn_nodes,
                full.requires_generation_retirement_fence);
            cohort.history_ceiling=401408;
            bool rejected=false;
            try{(void)deepseek4_size_prefill_cohort_owners(owner->weights(),buft,cohort);}
            catch(const std::invalid_argument&){rejected=true;}
            assert(rejected);return 0;
        }
        if(std::string(argv[3])=="--four-ar-admission") {
            const auto proof=size_startup_ar_execution_working_set(*owner,buft,cap);
            std::printf("AR_ADMISSION_PRODUCER complete=%d requested=%d rows=%d floor=%llu pool=%llu reason=%s\n",
                proof.complete,cap,proof.maximum_prefill_rows,(unsigned long long)proof.execution_floor,
                (unsigned long long)proof.kernel_pool_bytes,proof.reason.c_str());
            assert(proof.complete&&proof.maximum_prefill_rows==cap);
            assert(proof.execution_floor==(cap==2048?17542787072ULL:27385667584ULL));
            return 0;
        }
        std::printf("AR_ENVELOPE_BEGIN context=401408 slots=4 chunk=%d capture_layers=0\n",cap);
        const auto e=deepseek4_size_prefill_owner_envelope(owner->weights(),buft,request);
        std::printf("AR_ENVELOPE context=%d slots=4 chunk=%d cases=%zu native=%zu host=%zu metadata=%zu shared_hc_native=%zu shared_hc_host=%zu shared_hc_metadata=%zu cache_selection=%zu transport=%zu attention_ffn=%zu retained_ffn=%zu hc_pre=%zu hc_post=%zu engram=%zu kernel=%zu kernel_complete=%d reason=%s\n",
            e.maximum_context,e.maximum_chunk_rows,e.topology_cases,e.native_bytes,e.host_bytes,e.metadata_bytes,
            e.shared_hc_native_bytes,e.shared_hc_host_bytes,e.shared_hc_metadata_bytes,e.cache_and_selection_bytes,
            e.native_transport_bytes,e.shared_attention_ffn_bytes,e.retained_small_ffn_bytes,e.hc_pre_bytes,e.hc_post_bytes,
            e.engram_apply_bytes,e.kernel_scratch.total_charge,e.kernel_scratch.complete,e.kernel_scratch.reason.c_str());
        const auto verifier=size_paged_verifier_working_set(*owner,buft);
        assert(verifier.supported&&verifier.kernel_scratch.complete&&e.kernel_scratch.complete);
        auto kernel=e.kernel_scratch;merge_mtp_evaluation_scratch(kernel,verifier.kernel_scratch,"AR");
        const auto page=[](size_t n){return (n+4095)/4096*4096;};
        const auto &w=owner->weights();DeepSeek4EngramHasher hasher;std::string error;assert(hasher.init(w,&error));
        const size_t shared=page(e.shared_hc_native_bytes)+page(e.shared_hc_host_bytes)+page(e.shared_hc_metadata_bytes);
        const size_t fallback=verifier.mandatory_bytes-page(verifier.kernel_scratch.total_charge);
        const size_t execution=page(e.native_bytes)+page(e.host_bytes)+page(e.metadata_bytes)+shared+fallback+
            page(kernel.total_charge)+page(hasher.immutable_storage_bytes())+(size_t(1)<<30)+(size_t(256)<<20);
        std::vector<DeepSeek4LayerGeometry> geometry;for(int layer=0;layer<w.n_layer;++layer)geometry.push_back(deepseek4_layer_geometry(w,layer));
        const auto startup=luce::deepseek4::startup_workspace_plan(0,&owner->cache().plan,geometry,w.n_vocab,w.n_embd,sizeof(DeepSeek4EngramTokens));
        std::printf("AR_LEDGER chunk=%d prefill_components=%zu fallback_nonpool=%zu fallback_total=%zu fallback_pool=%zu shared_pool=%zu engram_immutable=%zu platform=%zu replay_opaque=%zu execution_sum=%zu legacy_execution=%llu canonical_paged=%llu checkpoints=%llu transport=%llu signature=%llu fixed=%llu legacy_bank=%llu fits_legacy_execution=%d\n",
            cap,page(e.native_bytes)+page(e.host_bytes)+page(e.metadata_bytes)+shared,fallback,verifier.mandatory_bytes,
            page(verifier.kernel_scratch.total_charge),page(kernel.total_charge),page(hasher.immutable_storage_bytes()),
            size_t(1)<<30,size_t(256)<<20,execution,(unsigned long long)startup.execution,
            (unsigned long long)startup.paged_persistent,(unsigned long long)startup.checkpoint_state,
            (unsigned long long)startup.transport,(unsigned long long)startup.replay_signature,
            (unsigned long long)luce::deepseek4::startup_workspace_fixed_bytes(startup),(unsigned long long)startup.capacity,int(execution<=startup.execution));
        for(auto *t=ggml_get_first_tensor(owner->weights().ctx);t;t=ggml_get_next_tensor(owner->weights().ctx,t))
            assert(!t->data&&!t->buffer);
        return 0;
    }

    setvbuf(stdout, nullptr, _IONBF, 0);
    check_selection_step_owner();
    setenv("LUCE_DS41_MONOLITHIC_PREFILL_FLASH", "1", 1);
    setenv("LUCE_DS41_PREFILL_SHARED_ARENA", "1", 1);
    setenv("LUCE_DS41_HC_PRE_BORROW_INPUT", "1", 1);
    setenv("LUCE_DS41_HC_POST_BORROW_BOUNDARY", "1", 1);
    setenv("LUCE_DS41_HC_POST_INPLACE", "1", 1);
    setenv("LUCE_DS4_PREFILL_F16_KV_ALL", "1", 1);
    check_fast_prefill_graph_metadata();
    check_concrete_interval();
    if (argc == 3) {
        PreparedModelDescriptorRequest descriptors;
        descriptors.slots = 2;
        descriptors.max_context = 73728;
        descriptors.physical_blocks = 1152;
        descriptors.backend_capabilities = luce::deepseek4::graph_backend_capabilities("HIP");
        descriptors.capture_layers = {36, 37, 38};
        auto owner = PreparedModelDescriptors::load(argv[1], argv[2], descriptors);
        DeepSeek4PrefillOwnerRequest request;
        request.max_context = descriptors.max_context;
        request.prefix_tokens = 73728;
        request.backend_capabilities = descriptors.backend_capabilities;
        request.capture = DeepSeek4PagedTargetCapturePlan{descriptors.capture_layers,
                                                         size_t(owner->weights().n_swa)};
        for (int cap : {2048, 4096, 6144, 8192}) {
            request.maximum_chunk_rows = cap;
            std::printf("candidate maximum_chunk_rows=%d context=%d\n", cap, request.max_context);
            auto plan = deepseek4_size_prefill_owners(owner->weights(),
                ggml_backend_cpu_buffer_type(), request);
            report(plan);
        }
        auto *backend = std::getenv("DS41_PREFILL_OWNERS_HIP")
            ? ggml_backend_cuda_init(0) : ggml_backend_cpu_init();
        assert(backend);
        for (int cap : {2048, 3072, 4096}) {
            request.maximum_chunk_rows = cap;
            auto envelope = deepseek4_size_prefill_owner_envelope(owner->weights(),
                ggml_backend_get_default_buffer_type(backend), request);
            std::printf("envelope context=%d cap=%d cases=%zu native=%zu host=%zu metadata=%zu "
                "shared=%zu retained=%zu pre=%zu post=%zu engram=%zu scratch=%zu complete=%d reason=%s\n",
                envelope.maximum_context, envelope.maximum_chunk_rows, envelope.topology_cases,
                envelope.native_bytes, envelope.host_bytes, envelope.metadata_bytes,
                envelope.shared_attention_ffn_bytes, envelope.retained_small_ffn_bytes,
                envelope.hc_pre_bytes, envelope.hc_post_bytes, envelope.engram_apply_bytes,
                envelope.kernel_scratch.total_charge, envelope.kernel_scratch.complete,
                envelope.kernel_scratch.reason.c_str());
        }
        ggml_backend_free(backend);
        return 0;
    }
    setenv("LUCE_DS41_CAUSAL_DECODER_TAIL", "0", 1);
    for (int ratio : {1, 2, 128}) {
        DeepSeek4Weights w;
        ds41_fixture::initialize_random_target_metadata(w, ratio);
        w.layers[1] = w.layers[0];
        auto *selection_backend = ggml_backend_cpu_init(); assert(selection_backend);
        Ds4IndexSelectionStore selection_owner;
        for (int cap : {2048, 4096, 6144, 8192}) {
            for (int prefix : {6, 8, 129, 8193}) {
                DeepSeek4PrefillOwnerRequest request;
                request.max_context = 16384;
                request.maximum_chunk_rows = cap;
                request.prefix_tokens = prefix;
                request.backend_capabilities = luce::deepseek4::graph_backend_capabilities("HIP");
                request.capture = DeepSeek4PagedTargetCapturePlan{{0, 1}, 128};
                std::printf("checking ratio=%d prefix=%d\n", ratio, prefix);
                auto plan = deepseek4_size_prefill_owners(w, ggml_backend_cpu_buffer_type(), request);
                const auto persistent = deepseek4_size_prefill_owners_impl(
                    w, ggml_backend_cpu_buffer_type(), request, true);
                assert(persistent.chunks.empty() && persistent.intervals.empty());
                assert(persistent.cache_native_bytes == plan.cache_native_bytes);
                assert(persistent.cache_metadata_bytes == plan.cache_metadata_bytes);
                assert(persistent.selection_native_bytes == plan.selection_native_bytes);
                assert(persistent.selection_metadata_bytes == plan.selection_metadata_bytes);
                assert(persistent.prompt_tokens_bytes == plan.prompt_tokens_bytes);
                assert(persistent.feature_window_bytes == plan.feature_window_bytes);
                assert(persistent.feature_hc_scratch_bytes == plan.feature_hc_scratch_bytes);
                assert(persistent.shared_hc_native_bytes == plan.shared_hc_native_bytes);
                assert(persistent.shared_hc_host_bytes == plan.shared_hc_host_bytes);
                assert(persistent.shared_hc_metadata_bytes == plan.shared_hc_metadata_bytes);
                assert(persistent.cache_hash_host_bytes == plan.cache_hash_host_bytes);
                assert(plan.peak_native_all_temporaries_bound >= plan.peak_stager_native_bytes);
                assert(plan.cache_native_bytes && plan.selection_native_bytes && plan.shared_hc_native_bytes);
                assert(selection_owner.ensure(selection_backend, w, cap));
                assert(plan.selection_native_bytes == ggml_backend_buffer_get_size(selection_owner.buf));
                assert(plan.peak_stager_host_bytes && plan.peak_stager_metadata_bytes);
                int next = 0;
                for (const auto &c : plan.chunks) {
                    assert(c.first == next && c.rows >= 6 && c.rows <= cap);
                    next += c.rows;
                    assert(c.phase_all_temporaries_bound >= c.phase_native_bytes);
                    assert(bool(c.retained_ffn_bytes) == (c.rows <= 8));
                    auto layout = adaptive_prefill_chunk_layout(w, c.rows);
                    auto *ctx = ggml_init({layout.tensor_metadata_bytes + 4096, nullptr, true});
                    assert(ctx);
                    auto tensors = define_adaptive_prefill_chunk_tensors(ctx, w, c.rows, layout);
                    assert(ggml_nbytes(tensors.initial_input) == layout.embedding_bytes);
                    assert(ggml_nbytes(tensors.journal) == layout.journal_bytes);
                    auto *backend = ggml_backend_cpu_init();
                    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
                    assert(buffer);
                    assert(ggml_backend_buffer_get_size(buffer) == c.native_transport_bytes);
                    ggml_backend_buffer_free(buffer);
                    ggml_backend_free(backend);
                    ggml_free(ctx);
                }
                assert(next == prefix);
                for (auto *t = ggml_get_first_tensor(w.ctx); t; t = ggml_get_next_tensor(w.ctx, t))
                    assert(!t->data && !t->buffer);
            }
        }
        selection_owner.free();
        ggml_backend_free(selection_backend);
        if (ratio <= 2) {
            w.shared_comp_cache = true;
            w.n_indexer_top_k = 512;
            DeepSeek4PrefillOwnerRequest request;
            request.max_context = 8192;
            for (int cap : {2048, 3072, 4096}) {
                request.maximum_chunk_rows = cap;
                request.backend_capabilities = luce::deepseek4::graph_backend_capabilities("HIP");
                const auto envelope = deepseek4_size_prefill_owner_envelope(
                    w, ggml_backend_cpu_buffer_type(), request);
                assert(envelope.topology_cases && envelope.native_bytes && envelope.host_bytes);
                assert(envelope.metadata_bytes % 4096 == 0);
                assert(envelope.retained_small_ffn_bytes);
                assert(envelope.shared_hc_native_bytes && envelope.shared_hc_host_bytes &&
                       envelope.shared_hc_metadata_bytes);
                request.history_ceiling = cap;
                const auto operating = deepseek4_size_prefill_owner_envelope(
                    w, ggml_backend_cpu_buffer_type(), request);
                assert(operating.maximum_context == cap);
                assert(operating.cache_and_selection_bytes == envelope.cache_and_selection_bytes);
                assert(operating.native_transport_bytes == envelope.native_transport_bytes);
                assert(operating.shared_hc_native_bytes == envelope.shared_hc_native_bytes);
                assert(operating.native_bytes <= envelope.native_bytes);
                assert(operating.host_bytes <= envelope.host_bytes);
                request.bounded_cache = true;
                const auto bounded = deepseek4_size_prefill_owner_envelope(
                    w, ggml_backend_cpu_buffer_type(), request);
                assert(bounded.cache_and_selection_bytes < operating.cache_and_selection_bytes);
                assert(bounded.native_transport_bytes == operating.native_transport_bytes);
                assert(bounded.native_bytes < operating.native_bytes);
                assert(bounded.host_bytes <= operating.host_bytes);
                request.bounded_cache = false;
                request.history_ceiling = 0;
                assert(!envelope.kernel_scratch.complete); // CPU metadata is not a HIP pool qualification.
                assert(!envelope.kernel_scratch.reason.empty());
            }
            request.maximum_chunk_rows = 6144;
            bool rejected = false;
            try { (void)deepseek4_size_prefill_owner_envelope(w, ggml_backend_cpu_buffer_type(), request); }
            catch (const std::invalid_argument &) { rejected = true; }
            assert(rejected);
        }
        ggml_free(w.ctx);
    }
    std::puts("PASS concrete stager owner schedules and real CPU chunk allocation");
}
