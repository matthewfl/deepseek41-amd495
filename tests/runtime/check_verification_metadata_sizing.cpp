// Private builder access only for the real-buffer allocation oracle.
// Production exposes arena estimates, never an executable metadata graph.
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/deepseek4_verification_sizing.h"
#include "ggml-cpu.h"
#include "prefill/random_target_fixture.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
static void check_binary_vocab_union(ggml_backend_t backend) {
    DeepSeek4Weights w;
    ds41_fixture::initialize_random_target_metadata(w,1);
    w.layers[1]=w.layers[0];
    w.n_vocab=129280;
    w.output=ggml_new_tensor_2d(w.ctx,GGML_TYPE_BF16,5120,w.n_vocab);
    DeepSeek4PagedCache cache;
    assert(create_deepseek4_paged_cache(backend,w,2,512,8,cache));
    DeepSeek4VerificationSizingInputs inputs;
    inputs.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
    inputs.adaptive=true;inputs.bucket_history=false;
    inputs.hash_routing_loaded={false,false};
    int32_t blocks[20];for(int lane=0;lane<5;++lane)for(int page=0;page<4;++page)blocks[lane*4+page]=page;
    for(int q:{2,3}) {
        std::vector<int32_t> slots(q,0);std::vector<int64_t> positions(q);
        for(int t=0;t<q;++t)positions[t]=127+t;
        std::vector<std::vector<DeepSeek4GatheredLaneRows>> rows(2);
        for(int layer=0;layer<2;++layer)assert(prepare_deepseek4_gathered_lane_rows(slots.data(),positions.data(),q,blocks,4,8,1,rows[layer]));
        setenv("LUCE_DS41_BATCHED_VOCAB","0",1);
        auto baseline=ds4_build_metadata_verification(w,cache,rows,ggml_backend_cpu_buffer_type(),inputs);
        setenv("LUCE_DS41_BATCHED_VOCAB","1",1);
        auto candidate=ds4_build_metadata_verification(w,cache,rows,ggml_backend_cpu_buffer_type(),inputs);
        ggml_tensor *producer=nullptr;size_t old_producers=0,new_producers=0;
        for(int i=0;i<ggml_graph_n_nodes(baseline->graph.sg.gf);++i)old_producers+=ggml_graph_node(baseline->graph.sg.gf,i)->op==GGML_OP_DS41_VOCAB_TOP1;
        for(int i=0;i<ggml_graph_n_nodes(candidate->graph.sg.gf);++i) {
            auto *node=ggml_graph_node(candidate->graph.sg.gf,i);
            if(node->op==GGML_OP_DS41_VOCAB_TOP1){producer=node;++new_producers;}
        }
        assert(old_producers==0 && new_producers==1 && producer);
        const size_t words=q+q*(1280+2+w.n_vocab)+2*DS41_BINARY_VOCAB_CANDIDATES+260;
        assert(ggml_nbytes(producer)==words*4);
        auto *packed=producer->src[1];
        assert(std::find(candidate->sizing.external.begin(),candidate->sizing.external.end(),packed)!=candidate->sizing.external.end());
        assert(!packed->data && !packed->buffer && ggml_nelements(packed)==161*w.n_vocab);
        const size_t alignment=ggml_backend_buft_get_alignment(ggml_backend_cpu_buffer_type());
        const size_t owned=(ggml_backend_buft_get_alloc_size(ggml_backend_cpu_buffer_type(),producer)+alignment-1)/alignment*alignment;
        assert(candidate->sizing.result.all_temporaries_bytes>=baseline->sizing.result.all_temporaries_bytes+owned);
        assert(candidate->sizing.result.arena_bytes>=baseline->sizing.result.arena_bytes);
        std::printf("PASS prepared binary vocabulary union q%d actual_producer_bytes%zu baseline_all%zu candidate_all%zu baseline_arena%zu candidate_arena%zu packed_external1\n",q,ggml_nbytes(producer),baseline->sizing.result.all_temporaries_bytes,candidate->sizing.result.all_temporaries_bytes,baseline->sizing.result.arena_bytes,candidate->sizing.result.arena_bytes);
    }
    unsetenv("LUCE_DS41_BATCHED_VOCAB");
    free_deepseek4_paged_cache(cache);ggml_free(w.ctx);
}
static void check_profiled_verification_union(ggml_backend_t backend) {
    DeepSeek4Weights w;ds41_fixture::initialize_random_target_metadata(w,2);
    auto &L=w.layers[0];
    L.adaptive_profile_pointers=ggml_new_tensor_2d(w.ctx,GGML_TYPE_I64,18,6);
    L.adaptive_profile_formats=ggml_new_tensor_1d(w.ctx,GGML_TYPE_I8,18);
    w.layers[1]=L;
    DeepSeek4PagedCache cache;assert(create_deepseek4_paged_cache(backend,w,2,512,8,cache));
    DeepSeek4VerificationSizingInputs inputs;
    inputs.backend_capabilities=luce::deepseek4::graph_backend_capabilities("HIP");
    inputs.adaptive=true;inputs.bucket_history=false;inputs.hash_routing_loaded={false,false};
    for(int q:{1,3,5}) {
        std::vector<int32_t> slots(q,0),tables(q*4);std::vector<int64_t> positions(q);
        for(int row=0;row<q;++row){positions[row]=128+row;for(int page=0;page<4;++page)tables[row*4+page]=page;}
        std::vector<std::vector<DeepSeek4GatheredLaneRows>> rows(2);
        for(int layer=0;layer<2;++layer)assert(prepare_deepseek4_gathered_lane_rows(
            slots.data(),positions.data(),q,tables.data(),4,8,2,rows[layer]));
        inputs.profiled_experts=false;
        const auto ordinary=ds4_build_metadata_verification(w,cache,rows,ggml_backend_cpu_buffer_type(),inputs);
        inputs.profiled_experts=true;
        const auto profiled=ds4_build_metadata_verification(w,cache,rows,ggml_backend_cpu_buffer_type(),inputs);
        const auto bounds=deepseek4_size_paged_verification(w,cache,rows,ggml_backend_cpu_buffer_type(),inputs);
        assert(bounds.arena_bytes==std::max(ordinary->sizing.result.arena_bytes,profiled->sizing.result.arena_bytes));
        assert(bounds.all_temporaries_bytes>=ordinary->sizing.result.all_temporaries_bytes &&
               bounds.all_temporaries_bytes>=profiled->sizing.result.all_temporaries_bytes);
        size_t banked=0;
        for(int i=0;i<profiled->graph.sg.gf->n_nodes;++i) {
            const auto *op=profiled->graph.sg.gf->nodes[i];
            if(op->op==GGML_OP_DS41_ADAPTIVE_FFN) {
                assert(ggml_get_op_params_i32(op,GGML_DS41_FFN_PROFILE_EXPERTS_PARAM)==6);++banked;
            }
        }
        assert(banked==2);
    }
    w.layers[1].adaptive_profile_pointers=nullptr;bool rejected=false;
    std::vector<std::vector<DeepSeek4GatheredLaneRows>> rows(2);
    int32_t slot=0,tables[]{0,1,2,3};int64_t position=128;
    for(int layer=0;layer<2;++layer)assert(prepare_deepseek4_gathered_lane_rows(&slot,&position,1,tables,4,8,2,rows[layer]));
    try{(void)deepseek4_size_paged_verification(w,cache,rows,ggml_backend_cpu_buffer_type(),inputs);}
    catch(const std::invalid_argument &){rejected=true;}
    assert(rejected);free_deepseek4_paged_cache(cache);ggml_free(w.ctx);w.ctx=nullptr;
}
int main() {
    setvbuf(stdout, nullptr, _IONBF, 0);
    // Exercise the actual supported mapped-WMMA admission in CPU metadata
    // mode; absent these flags an unrelated serial path masks regressions.
    setenv("GGML_CUDA_MLA_STREAM_TOPK", "1", 1);
    setenv("GGML_CUDA_MLA_STREAM_WMMA", "1", 1);
    setenv("LUCE_DS4_DIRECT_INDEXER_TOPK", "1", 1); // Synthetic ratio4 mapped selections.
    auto backend = ggml_backend_cpu_init();
    check_profiled_verification_union(backend);
    assert(backend);
    for (int profile : {0, 1})
        for (int ratio : {1, 2, 4, 128}) {
            DeepSeek4Weights w;
            ds41_fixture::initialize_random_target_metadata(w, ratio);
            if (ratio == 4) {
                // CSA has double-width overlapping pooling. The ordinary
                // fixture initializes the single-width ratio1/2/128 geometry.
                auto &layer = w.layers[0];
                layer.attn_compressor_ape = ggml_new_tensor_2d(w.ctx, GGML_TYPE_F32, 1024, 4);
                layer.attn_compressor_kv = ggml_new_tensor_2d(w.ctx, GGML_TYPE_Q8_0, 5120, 1024);
                layer.attn_compressor_gate = ggml_new_tensor_2d(w.ctx, GGML_TYPE_Q8_0, 5120, 1024);
            }
            w.layers[1] = w.layers[0];
            if (profile) {
                auto &layer = w.layers[0];
                layer.engram_wkv =
                    ggml_new_tensor_2d(w.ctx, GGML_TYPE_MXFP8, 256, w.n_embd * (w.n_hc + 1));
                layer.engram_q = ggml_new_tensor_2d(w.ctx, GGML_TYPE_BF16, w.n_embd, w.n_hc);
                layer.engram_k = ggml_new_tensor_2d(w.ctx, GGML_TYPE_BF16, w.n_embd, w.n_hc);
                w.n_hash_layer = 1;
                layer.ffn_gate_tid2eid =
                    ggml_new_tensor_2d(w.ctx, GGML_TYPE_I32, w.n_expert_used, w.n_vocab);
            }
            DeepSeek4PagedCache cache;
            assert(create_deepseek4_paged_cache(backend, w, 2, 512, 8, cache));
            DeepSeek4VerificationSizingInputs inputs;
            inputs.backend_capabilities = luce::deepseek4::graph_backend_capabilities("HIP");
            inputs.adaptive = true;
            inputs.hash_routing_loaded = {false, false};
            inputs.capture_layers = {0, 1};
            if (profile) {
                inputs.hash_routing_loaded[0] = true;
                inputs.engram_key_floats = 256;
                inputs.engram_layer_ids = {0};
            }
            int32_t blocks[5 * 4];
            for (int lane = 0; lane < 5; ++lane)
                for (int page = 0; page < 4; ++page)
                    blocks[lane * 4 + page] = page;
            for (int q = 1; q <= 5; ++q) {
                std::vector<int32_t> slots(size_t(q), 0);
                std::vector<int64_t> positions;
                for (int t = 0; t < q; ++t)
                    positions.push_back(127 + t);
                std::vector<std::vector<DeepSeek4GatheredLaneRows>> rows;
                rows.resize(size_t(w.n_layer));
                for (int layer = 0; layer < w.n_layer; ++layer)
                    assert(prepare_deepseek4_gathered_lane_rows(slots.data(), positions.data(), q,
                                                                blocks, 4, 8, uint32_t(ratio),
                                                                rows[size_t(layer)]));
                DeepSeek4PagedPrefixSnapshots snapshots;
                if (profile && q > 1) {
                    snapshots.state_bytes = deepseek4_paged_prefix_state_bytes(cache);
                    snapshots.stride = (snapshots.state_bytes + 127) / 128 * 128;
                    snapshots.bytes = size_t(q - 1) * snapshots.stride;
                    snapshots.prefixes = uint32_t(q - 1);
                    snapshots.journal_layers = w.n_layer;
                    snapshots.journal_prefixes = 4;
                    snapshots.journal_layer_bytes =
                        2 * size_t(w.n_expert) * 8 + sizeof(ds41_sample_tail);
                    inputs.prefix_snapshots = &snapshots;
                } else
                    inputs.prefix_snapshots = nullptr;
                if (ratio <= 4) for (int start : {127, 128, 129, 130, 131, 253, 254, 255, 256, 257, 507}) {
                    if (start + q > 512) continue;
                    std::vector<int64_t> at;
                    for (int t = 0; t < q; ++t) at.push_back(start + t);
                    auto padded_rows = rows;
                    bool post_emission_monotonic = true;
                    bool emitted_coordinates_match = true;
                    for (int layer = 0; layer < w.n_layer; ++layer) {
                        auto &lanes = padded_rows[size_t(layer)];
                        assert(prepare_deepseek4_gathered_lane_rows(slots.data(), at.data(), q,
                            blocks, 4, 8, uint32_t(ratio), lanes));
                        for (auto &lane : lanes)
                            lane.compressed_history.resize(size_t(ds4_padded_comp_rows(
                                int(lane.compressed_history_valid), int(cache.layers[size_t(layer)].physical_rows))), 0);
                        const auto extent = [](const auto &lane) {
                            return lane.compressed_history.size() + size_t(lane.compressed_emitted);
                        };
                        for (const auto &lane : lanes) {
                            const auto &last = lanes.back();
                            post_emission_monotonic &= extent(lane) <= extent(last);
                            if (lane.compressed_emitted) {
                                const auto logical = lane.compressed_history.size();
                                emitted_coordinates_match &= logical < last.compressed_history.size()
                                    ? last.compressed_history[logical] == lane.compressed_scatter
                                    : last.compressed_emitted && last.compressed_scatter == lane.compressed_scatter;
                            }
                        }
                    }
                    auto exact = inputs;
                    exact.bucket_history = false;
                    exact.mapped_buckets = false;
                    auto padded = ds4_build_metadata_verification(
                        w, cache, padded_rows, ggml_backend_cpu_buffer_type(), exact);
                    size_t combined = 0;
                    for (int n = 0; n < ggml_graph_n_nodes(padded->graph.sg.gf); ++n)
                        combined += std::strcmp(ggml_graph_node(padded->graph.sg.gf, n)->name,
                            "ds41_consecutive_mapped_attention") == 0;
                    if (!post_emission_monotonic || !emitted_coordinates_match || q < 2 || q > 5)
                        assert(combined == 0);
                    else assert(combined == size_t(w.n_layer));
                    std::printf("padded-exact profile%d ratio%d q%d start%d monotonic%d coordinates%d combined%zu\n",
                        profile, ratio, q, start, post_emission_monotonic, emitted_coordinates_match, combined);
                }
                // Explicit policy inputs must override the ambient option.
                // Exercise raw/256-map boundaries and final-context cases on
                // both independently built metadata topologies.
                if (ratio <= 4) for (int start : {125, 126, 127, 128, 129, 253, 254, 255, 256, 257, 507}) {
                    if (start + q > 512) continue;
                    std::vector<int64_t> at;
                    for (int t = 0; t < q; ++t) at.push_back(start + t);
                    auto policies = inputs;
                    policies.bucket_history = false;
                    auto policy_rows = rows;
                    for (int layer = 0; layer < w.n_layer; ++layer)
                        assert(prepare_deepseek4_gathered_lane_rows(slots.data(), at.data(), q,
                            blocks, 4, 8, uint32_t(ratio), policy_rows[size_t(layer)]));
                    for (bool bucket : {false, true}) {
                        policies.mapped_buckets = bucket;
                        auto one = ds4_build_metadata_verification(
                            w, cache, policy_rows, ggml_backend_cpu_buffer_type(), policies);
                        size_t causal_masks = 0;
                        for (int n = 0; n < ggml_graph_n_nodes(one->graph.sg.gf); ++n)
                            causal_masks += std::strcmp(ggml_graph_node(one->graph.sg.gf, n)->name,
                                "ds41_paged_runtime_causal_mask") == 0;
                        assert(causal_masks == (bucket ? size_t(q * w.n_layer) : 0));
                        const auto &e = one->sizing.result;
                        std::printf("union-input profile%d ratio%d q%d start%d buckets%d temporary%zu metadata%zu nodes%zu gather%zu\n",
                            profile, ratio, q, start, bucket, e.all_temporaries_bytes,
                            e.metadata_bytes, e.graph_nodes, e.upload_gather);
                    }
                }
                auto topology = ds4_build_metadata_verification(
                    w, cache, rows, ggml_backend_cpu_buffer_type(), inputs);
                auto estimate = topology->sizing.result;
                assert(!estimate.kernel_scratch.complete); // CPU is explicitly unqualified.
                assert(!estimate.kernel_scratch.reason.empty());
                assert(estimate.all_temporaries_bytes >= estimate.arena_bytes);
                assert(estimate.arena_bytes > 0 &&
                       estimate.metadata_bytes >= estimate.metadata_used_bytes);
                assert(estimate.adaptive_ffn_nodes == size_t(profile ? q + 1 : w.n_layer));
                for (auto *t = ggml_get_first_tensor(w.ctx); t; t = ggml_get_next_tensor(w.ctx, t))
                    assert(!t->data && !t->buffer);
                // Oracle: materialize genuine CPU buffers for the same external
                // roots, then use ordinary gallocr reserve/allocation. No payload
                // initialization or inference is needed to compare real arenas.
                auto weight_buffer = ggml_backend_alloc_ctx_tensors(w.ctx, backend);
                assert(weight_buffer);
                std::vector<ggml_backend_buffer_t> extra_buffers;
                for (auto *t : topology->sizing.external) {
                    if (t->buffer || t->data || t->view_src)
                        continue;
                    auto buffer = ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(),
                                                                 ggml_nbytes(t));
                    assert(buffer);
                    assert(ggml_backend_tensor_alloc(buffer, t,
                                                     ggml_backend_buffer_get_base(buffer)) ==
                           GGML_STATUS_SUCCESS);
                    extra_buffers.push_back(buffer);
                }
                auto alloc = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
                size_t reference = 0;
                ggml_gallocr_reserve_n_size(alloc, topology->graph.sg.gf, nullptr, nullptr,
                                            &reference);
                assert(reference == estimate.arena_bytes);
                assert(ggml_gallocr_reserve(alloc, topology->graph.sg.gf));
                assert(ggml_gallocr_alloc_graph(alloc, topology->graph.sg.gf));
                assert(ggml_gallocr_get_buffer_size(alloc, 0) == estimate.arena_bytes);
                ggml_gallocr_free(alloc);
                topology.reset();
                for (auto buffer : extra_buffers)
                    ggml_backend_buffer_free(buffer);
                ggml_backend_buffer_free(weight_buffer);
                for (auto *t = ggml_get_first_tensor(w.ctx); t;
                     t = ggml_get_next_tensor(w.ctx, t)) {
                    t->buffer = nullptr;
                    t->data = nullptr;
                }
                std::printf("profile%d ratio%d q%d arena%zu metadata%zu nodes%zu\n", profile, ratio,
                            q, estimate.arena_bytes, estimate.metadata_bytes, estimate.graph_nodes);
                std::printf("verification scratch complete=%d total=%zu retained=%zu "
                            "unsupported=%zu first=%d reason=%s\n",
                            estimate.kernel_scratch.complete, estimate.kernel_scratch.total_charge,
                            estimate.kernel_scratch.retained_charge,
                            estimate.kernel_scratch.unsupported_nodes,
                            estimate.kernel_scratch.first_unsupported_node,
                            estimate.kernel_scratch.reason.c_str());
            }
            // Reject missing topology facts instead of silently measuring a
            // smaller non-adaptive/non-Engram graph.
            auto invalid = inputs;
            invalid.prefix_snapshots = nullptr;
            invalid.adaptive = false;
            bool rejected = false;
            try {
                (void)deepseek4_size_paged_verification(
                    w, cache,
                    std::vector<std::vector<DeepSeek4GatheredLaneRows>>(
                        2, std::vector<DeepSeek4GatheredLaneRows>(1)),
                    ggml_backend_cpu_buffer_type(), invalid);
            } catch (const std::invalid_argument &) {
                rejected = true;
            }
            assert(rejected);
            if (profile) {
                invalid = inputs;
                invalid.prefix_snapshots = nullptr;
                invalid.hash_routing_loaded[0] = false;
                rejected = false;
                try {
                    (void)deepseek4_size_paged_verification(
                        w, cache,
                        std::vector<std::vector<DeepSeek4GatheredLaneRows>>(
                            2, std::vector<DeepSeek4GatheredLaneRows>(1)),
                        ggml_backend_cpu_buffer_type(), invalid);
                } catch (const std::invalid_argument &) {
                    rejected = true;
                }
                assert(rejected);
            }
            w.fused_verify_f16_kv = true;
            invalid = inputs;
            invalid.prefix_snapshots = nullptr;
            rejected = false;
            try {
                (void)deepseek4_size_paged_verification(
                    w, cache, std::vector<std::vector<DeepSeek4GatheredLaneRows>>(
                                  2, std::vector<DeepSeek4GatheredLaneRows>(1)),
                    ggml_backend_cpu_buffer_type(), invalid);
            } catch (const std::invalid_argument &) { rejected = true; }
            assert(rejected);
            w.fused_verify_f16_kv = false;
            free_deepseek4_paged_cache(cache);
            ggml_free(w.ctx);
            w.ctx = nullptr;
        }
    check_binary_vocab_union(backend);
    ggml_backend_free(backend);
}
