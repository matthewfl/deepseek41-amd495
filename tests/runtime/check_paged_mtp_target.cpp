// Actual paged target verification and rollback, using bounded random weights.
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/deepseek4_paged_mtp.cpp"
#include "deepseek4/deepseek4_paged_observation.cpp"
#include "deepseek4/deepseek4_paged_target.cpp"
#include "common/concurrency/seq_slot_manager.cpp"
#include "common/concurrency/paged_kv_pool.cpp"
#include "prefill/random_dspark_fixture.h"
#include "prefill/adaptive_target_fixture.h"
#include "../../bench/synthetic_paged_seed.h"
#include <cassert>
#include <cstdio>
using namespace luce::common;
#include "prefill/paged_engram_split_fixture.h"
namespace {
void compare(const std::vector<float> & a, const std::vector<float> & b, const char * what, bool exact = true) {
    assert(a.size() == b.size());
    double error = 0, signal = 0, maxabs = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        assert(std::isfinite(a[i]) && std::isfinite(b[i]));
        error += double(a[i] - b[i]) * (a[i] - b[i]);
        signal += double(b[i]) * b[i];
        maxabs = std::max(maxabs, std::abs(double(a[i]) - b[i]));
    }
    const double nmse = error / std::max(signal, 1e-30);
    std::fprintf(stderr, "COMPARE %s nmse %.9g maxabs %.9g\n", what, nmse, maxabs);
    if (exact) assert(a == b);
}
std::vector<unsigned char> other_payload(const DeepSeek4PagedCache & cache,
                                         const int32_t * blocks) {
    std::vector<unsigned char> bytes;
    for (const auto & layer : cache.layers) {
        if (!layer.ratio) continue;
        for (auto * plane : {layer.comp_kv, layer.index_comp_kv}) {
            if (!plane) continue;
            const size_t page_bytes = size_t(128 / layer.ratio) * plane->nb[1];
            for (size_t logical = 0; logical < 2; ++logical) {
                const size_t start = bytes.size();
                bytes.resize(start + page_bytes);
                ggml_backend_tensor_get(plane, bytes.data() + start,
                                        size_t(blocks[logical]) * page_bytes, page_bytes);
            }
        }
    }
    return bytes;
}
void check(ggml_backend_t backend, DeepSeek4Weights & weights, int accepted) {
    constexpr int prefix = 4, proposed = 3;
    DeepSeek4Cache dense;
    assert(create_deepseek4_cache(backend, weights, 256, dense));
    DeepSeek4PagedCache paged;
    assert(create_deepseek4_paged_cache(backend, weights, 3, 256, 6, paged));
    const int32_t blocks[]{2, 0};
    const int32_t other[]{1, 3};
    const int32_t reference_blocks[]{4, 5};
    std::vector<int> layers{0, 1};
    std::vector<float> embeddings((prefix + proposed + 1) * weights.n_embd);
    std::vector<int32_t> tokens(prefix + proposed + 1);
    for (int t = 0; t <= prefix + proposed; ++t) {
        tokens[t] = t;
        for (int d = 0; d < weights.n_embd; ++d)
            embeddings[size_t(t) * weights.n_embd + d] =
                ggml_fp16_to_fp32(ggml_fp32_to_fp16(std::sin(float(t * weights.n_embd + d) * .013f) * .1f));
    }
    std::vector<float> logits, features;
    Ds4VerifyHooks hooks;
    hooks.capture_layer_ids = &layers;
    hooks.capture_out = &features;
    for (int t = 0; t < prefix; ++t)
        assert(deepseek4_step(backend, 0, weights, dense,
            embeddings.data() + size_t(t) * weights.n_embd, 1, t, logits,
            nullptr, tokens.data() + t, nullptr, nullptr, nullptr, &hooks));
    std::string error;
    assert(import_deepseek4_paged_slot(dense, prefix, paged, 0, blocks, 2, error));
    assert(import_deepseek4_paged_slot(dense, prefix, paged, 1, other, 2, error));
    assert(import_deepseek4_paged_slot(dense, prefix, paged, 2, reference_blocks, 2, error));
    std::vector<unsigned char> other_state(deepseek4_paged_prefix_state_bytes(paged));
    deepseek4_paged_prefix_save(paged, 1, other_state.data(), other_state.size());
    const auto other_pages = other_payload(paged, other);
    std::vector<unsigned char> arena(DeepSeek4PagedMtpRollback::required_bytes(paged, proposed));
    DeepSeek4PagedMtpRollback rollback;
    rollback.save(paged, 0, prefix, proposed, blocks, 2, arena.data(), arena.size());
    std::vector<unsigned char> reference_arena(arena.size());
    DeepSeek4PagedMtpRollback reference_rollback;
    reference_rollback.save(paged, 2, prefix, proposed, reference_blocks, 2,
                            reference_arena.data(), reference_arena.size());
    const int32_t slots[]{0, 0, 0};
    const int64_t positions[]{prefix, prefix + 1, prefix + 2};
    const int32_t tables[]{2, 0, 2, 0, 2, 0};
    const uint8_t want[]{1, 1, 1};
    std::vector<float> paged_logits, captured(size_t(proposed) * layers.size() * weights.n_embd);
    std::vector<int32_t> argmax;
    assert(deepseek4_paged_gathered_step(backend, 0, weights, paged,
        embeddings.data() + size_t(prefix) * weights.n_embd, tokens.data() + prefix,
        positions, slots, proposed, tables, 2, false, want, paged_logits, argmax,
        nullptr, nullptr, nullptr, nullptr, nullptr, 0, &layers, captured.data(), captured.size()));
    std::vector<float> dense_logits, dense_features;
    for (int i = 0; i < proposed; ++i) {
        assert(deepseek4_step(backend, 0, weights, dense,
            embeddings.data() + size_t(prefix + i) * weights.n_embd, 1, prefix + i, logits,
            nullptr, tokens.data() + prefix + i, nullptr, nullptr, nullptr, &hooks));
        dense_logits.insert(dense_logits.end(), logits.begin(), logits.end());
        dense_features.insert(dense_features.end(), features.begin(), features.end());
    }
    // First separate gathered multi-row correctness from the dense-profile
    // arithmetic comparison: slot 1 starts from the same immutable prefix.
    std::vector<float> q1_logits, q1_features;
    for (int i = 0; i < proposed; ++i) {
        const int32_t reference_slot = 2;
        std::vector<float> one_logits;
        std::vector<float> one_features(layers.size() * weights.n_embd);
        assert(deepseek4_paged_gathered_step(backend, 0, weights, paged,
            embeddings.data() + size_t(prefix + i) * weights.n_embd,
            tokens.data() + prefix + i, positions + i, &reference_slot, 1, reference_blocks, 2,
            false, want, one_logits, argmax, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, &layers, one_features.data(), one_features.size()));
        q1_logits.insert(q1_logits.end(), one_logits.begin(), one_logits.end());
        q1_features.insert(q1_features.end(), one_features.begin(), one_features.end());
    }
    compare(paged_logits, q1_logits, "paged q3 vs paged q1 logits");
    compare(captured, q1_features, "paged q3 vs paged q1 features");
    // Diagnostic only: dense fused decode rounds current KV through its F16
    // ring; gathered decode attends to the current transient F32 row. All
    // historical rows and the attended row set are equal in this tiny case.
    // Cross-profile errors are recorded, not a model-quality pass threshold.
    compare(paged_logits, dense_logits, "dense all-row logits (diagnostic)", false);
    compare(captured, dense_features, "dense all-row features (diagnostic)", false);
    // Rejection restores bounded state then replays only retained inputs.
    rollback.restore(paged);
    if (accepted) {
        assert(deepseek4_paged_gathered_step(backend, 0, weights, paged,
            embeddings.data() + size_t(prefix) * weights.n_embd, tokens.data() + prefix,
            positions, slots, accepted, tables, 2, false, want, paged_logits, argmax,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0, &layers, captured.data(), captured.size()));
        q1_logits.resize(size_t(accepted) * weights.n_vocab);
        compare(paged_logits, q1_logits, "accepted replay logits");
    }
    std::vector<unsigned char> after(other_state.size());
    deepseek4_paged_prefix_save(paged, 1, after.data(), after.size());
    assert(after == other_state);
    assert(other_payload(paged, other) == other_pages);
    // Restore the independently executed q1 oracle, retain precisely the
    // accepted inputs, then compare the next actual target forward exactly.
    reference_rollback.restore(paged);
    std::vector<float> next_reference;
    for (int t = 0; t <= accepted; ++t) {
        const int64_t position = prefix + t;
        const int32_t reference_slot = 2;
        assert(deepseek4_paged_gathered_step(backend, 0, weights, paged,
            embeddings.data() + size_t(position) * weights.n_embd, tokens.data() + position,
            &position, &reference_slot, 1, reference_blocks, 2, false, want,
            next_reference, argmax));
    }
    const int64_t next = prefix + accepted;
    assert(deepseek4_paged_gathered_step(backend, 0, weights, paged,
        embeddings.data() + size_t(next) * weights.n_embd, tokens.data() + next,
        &next, slots, 1, tables, 2, false, want, paged_logits, argmax));
    compare(paged_logits, next_reference, "continued rejection state");
    std::printf("PASS paged target verify/reject accepted=%d other slot unchanged\n", accepted);
    free_deepseek4_paged_cache(paged);
    free_deepseek4_cache(dense);
}
void check_adapter(ggml_backend_t backend, DeepSeek4Weights & weights,
                   ds41_fixture::AdaptiveFixture & adaptive, int retained, bool cancel, bool invalid_rows = false, uint32_t verify_rows = 3, PagedEngramSplitFixture *split=nullptr, bool io_fail=false) {
    DeepSeek4Cache dense;
    assert(create_deepseek4_cache(backend, weights, 256, dense));
    DeepSeek4PagedCache cache;
    assert(create_deepseek4_paged_cache(backend, weights, 2, 256, 4, cache));
    auto manager_owner = std::make_unique<SeqSlotManager>(*cache.pool, 256);
    auto & manager = *manager_owner;
    SamplerCfg sampler;
    sampler.temp = 0;
    const std::vector<int32_t> prompt{0, 1, 2, 3};
    auto admission = manager.admit(69, prompt, sampler);
    assert(admission.status == SeqEngine::AdmitResult::Status::admitted);
    auto prefix = manager.append_prefill(admission.slot, 4);
    assert(prefix.ok);
    manager.commit_prefill(admission.slot);
    PagedKvSequenceSnapshot sequence;
    assert(cache.pool->sequence(manager.slot(admission.slot).handle, sequence) == PagedKvStatus::Ok);
    std::vector<int32_t> blocks(2, -1);
    std::copy(sequence.block_table.begin(), sequence.block_table.end(), blocks.begin());
    std::vector<float> embedding(weights.n_embd), logits;
    for (int t = 0; t < 4; ++t) {
        assert(weights.embedder.embed(prompt.data() + t, 1, embedding.data()));
        assert(deepseek4_step(backend, 0, weights, dense, embedding.data(), 1, t, logits,
                              nullptr, prompt.data() + t));
    }
    std::string error;
    assert(import_deepseek4_paged_slot(dense, 4, cache, admission.slot, blocks.data(), 2, error));
    auto journal = [&] {
        std::vector<uint64_t> result(2 * adaptive.stride);
        ggml_backend_tensor_get(adaptive.journal, result.data(), 0, result.size() * 8);
        return result;
    };
    if(split){
        const auto before_initialization=journal();
        // First paged admission initializes cadence controls BEFORE its undo
        // snapshot. Establish that ordinary boundary before the strict byte
        // baseline, rather than excluding any journal field from comparison.
        const ds41_sample_row initial_row{69,4,manager.slot(admission.slot).handle.generation,1};
        auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
        auto initialize=adaptive.registry->begin_paged_batch(stream,&initial_row,1);
        initialize.reset();assert(hipStreamSynchronize(stream)==hipSuccess);
        const auto initialized=journal();
        for(size_t i=0;i<initialized.size();++i){
            if(i%adaptive.stride==18){assert(initialized[i]==32);assert(before_initialization[i]==0||before_initialization[i]==32);}
            else assert(initialized[i]==before_initialization[i]);
        }
    }
    const auto before = journal();
    const auto rollback_bytes = deepseek4_paged_mtp_rollback_bytes(cache, 5);
    std::vector<unsigned char> saved(rollback_bytes);
    DeepSeek4PagedMtpRollback reference_rollback;
    reference_rollback.save(cache, admission.slot, 4, verify_rows, blocks.data(), 2,
                            saved.data(), saved.size());
    const size_t bytes = DeepSeek4PagedTargetRound::scratch_bytes(weights, cache, 2);
    auto ticket = ggml_backend_cuda_reserve_workspace(backend, bytes,
                                                    ggml_cuda_workspace_kind::HostGraphBuffer);
    auto scratch = PinnedGraphMetadata::create(adaptive.registry->owner_metadata_pool(), bytes,
                                               std::move(ticket));
    bool poisoned = false;
    std::vector<float> target_logits;
    std::vector<float> accepted_features;
    const int32_t fed[]{4, 5, 6, 7, 8};
    ds41_sample_row rows[5]{};
    for (uint32_t i = 0; i < verify_rows; ++i)
        rows[i] = {69, uint64_t(4 + i), manager.slot(admission.slot).handle.generation, 1};
    if (invalid_rows) rows[0].position = 500;
    ggml_cuda_eager_replay_stats replay_before{};
    if(split)assert(ggml_backend_cuda_eager_replay_get_stats(backend,&replay_before));
    const int attempts=split&&cancel&&!io_fail&&verify_rows>=2?3:1;
    for(int attempt=0;attempt<attempts;++attempt){
    uint64_t submitted_before=0;
    if(split){
        assert(deepseek4_paged_engram_prefetch_seed(backend,weights,cache,fed[0],4,admission.slot));
        auto *runtime=static_cast<Ds4PagedGatheredRuntime*>(cache.gathered_runtime);
        assert(runtime->engram_worker->finish()); // seed succeeded before fault
        if(io_fail)assert(ftruncate(split->fd,0)==0);
        assert(deepseek4_paged_engram_prefetch_cohort(weights,cache,fed,verify_rows,4,admission.slot));
        submitted_before=runtime->engram_prefix_submissions;
    }

    {
        DeepSeek4PagedTargetRound round(backend, 0, weights, cache, manager,
            admission.slot, {0, 1}, scratch, [&] { poisoned = true; });
        DeepSeek4StepTelemetry invocation{};
        const bool verified = round.verify(fed, verify_rows, reinterpret_cast<const uint64_t *>(rows), true, &invocation);
        assert(verified == (!invalid_rows&&!io_fail));
        if(split){auto *runtime=static_cast<Ds4PagedGatheredRuntime*>(cache.gathered_runtime);
            assert(runtime->engram_prefix_submissions==submitted_before+(verify_rows>=2?1:0));
        }
        if (verified) assert(invocation.full_graph_compute_us > 0);
        const auto measured_set = invocation.full_graph_set_us;
        const auto measured_read = invocation.engram_read_us;
        const auto measured_wait = invocation.engram_wait_us;
        // This round's counter sink is used only synchronously by verify.
        // Cancel/retirement must not count an already completed read twice.
        assert(round.features().rows == 0); // no tentative tail publication
        if (invalid_rows) {
            assert(round.cancel() && !round.poisoned());
        }
        assert(manager.slot(admission.slot).cur_pos == 4); // host commit deferred
        if (cancel || invalid_rows || io_fail) {
            assert(round.cancel());
            assert(invocation.full_graph_set_us == measured_set &&
                   invocation.engram_read_us == measured_read && invocation.engram_wait_us == measured_wait);
            assert(round.features().rows == 0);
        } else {
            assert(round.commit(uint32_t(retained)));
            const auto features = round.features();
            assert(features.first_position == 4 && features.rows == size_t(retained));
            assert(features.columns == size_t(weights.n_embd) * 2 && features.owner);
            accepted_features.assign(features.data,features.data+features.rows*features.columns);
            target_logits.assign(round.logits(), round.logits() + size_t(retained) * weights.n_vocab);
        }
    }
    }
    if(attempts==3){ggml_cuda_eager_replay_stats after{};
        assert(ggml_backend_cuda_eager_replay_get_stats(backend,&after));
        assert(after.captures>replay_before.captures&&after.replays>replay_before.replays);
        std::fprintf(stderr,"PASS actual Engram suffix q=%u captures=%llu replays=%llu canceled_rounds=%d\n",verify_rows,
            (unsigned long long)(after.captures-replay_before.captures),
            (unsigned long long)(after.replays-replay_before.replays),attempts);
    }
    const int committed = cancel || invalid_rows || io_fail ? 0 : retained;
    assert(!poisoned && manager.slot(admission.slot).cur_pos == 4 + committed);
    assert(manager.slot(admission.slot).staged_tokens.empty());
    std::vector<unsigned char> committed_state(deepseek4_paged_prefix_state_bytes(cache));
    deepseek4_paged_prefix_save(cache,admission.slot,committed_state.data(),committed_state.size());
    std::vector<std::vector<unsigned char>> committed_planes;
    for (auto &layer:cache.layers)
        for (auto *plane:{layer.raw_kv,layer.comp_kv,layer.index_comp_kv}) {
            committed_planes.emplace_back(plane?ggml_nbytes(plane):0);
            if(plane) ggml_backend_tensor_get(plane,committed_planes.back().data(),0,committed_planes.back().size());
        }
    const auto after = journal();
    if(split&&committed==0){
        if(after!=before)for(size_t i=0;i<after.size();++i)if(after[i]!=before[i])
            std::fprintf(stderr,"JOURNAL DIFF q=%u word=%zu before=%llu after=%llu\n",verify_rows,i,(unsigned long long)before[i],(unsigned long long)after[i]);
        assert(after==before); // includes sample counter and every record byte
    }
    for (int layer = 0; layer < 2; ++layer) {
        uint64_t added = 0;
        for (int expert = 0; expert < 6; ++expert)
            added += after[size_t(layer) * adaptive.stride + expert] -
                     before[size_t(layer) * adaptive.stride + expert];
        assert(added == uint64_t(committed * 6)); // tentative suffix never counts
        const auto * tail = reinterpret_cast<const ds41_sample_tail *>(
            after.data() + size_t(layer) * adaptive.stride + 12);
        const auto * old_tail = reinterpret_cast<const ds41_sample_tail *>(
            before.data() + size_t(layer) * adaptive.stride + 12);
        for (const auto & record : tail->records)
            if (record.sequence > old_tail->counter && record.request_hash == 69 && record.position >= 4)
                assert(record.position < uint64_t(4 + committed));
    }
    // Replay the same retained inputs independently from the bounded saved
    // prefix using ordinary q1 paged forwards, including actual registry rows.
    reference_rollback.restore(cache);
    for (int i = 0; i < committed; ++i) {
        assert(weights.embedder.embed(fed + i, 1, embedding.data()));
        const int32_t slot = admission.slot;
        const int64_t position = 4 + i;
        const uint8_t want = 1;
        std::vector<float> unused;
        std::vector<int32_t> argmax;
        const std::vector<int> captures{0,1};
        std::vector<float> reference_features(size_t(weights.n_embd)*captures.size());
        assert(deepseek4_paged_gathered_step(backend, 0, weights, cache, embedding.data(),
            fed + i, &position, &slot, 1, blocks.data(), 2, false, &want, unused, argmax,
            nullptr, nullptr, nullptr, reinterpret_cast<const uint64_t *>(rows + i),
            reinterpret_cast<float *>(scratch->data()), size_t(weights.n_vocab),
            &captures,reference_features.data(),reference_features.size()));
        std::vector<float> actual_features(accepted_features.begin()+size_t(i)*reference_features.size(),
            accepted_features.begin()+size_t(i+1)*reference_features.size());
        compare(actual_features,reference_features,"retained feature rows exact q1");
        std::vector<float> one(static_cast<float *>(scratch->data()),
                                static_cast<float *>(scratch->data()) + weights.n_vocab);
        std::vector<float> observed(target_logits.begin() + size_t(i) * weights.n_vocab,
                                    target_logits.begin() + size_t(i + 1) * weights.n_vocab);
        compare(observed, one, "adapter retained logits vs actual q1 registry target");
    }
    std::vector<unsigned char> reference_state(committed_state.size());
    deepseek4_paged_prefix_save(cache,admission.slot,reference_state.data(),reference_state.size());
    assert(reference_state==committed_state);
    size_t plane_index=0;
    for(auto &layer:cache.layers)
        for(auto *plane:{layer.raw_kv,layer.comp_kv,layer.index_comp_kv}) {
            std::vector<unsigned char> reference(plane?ggml_nbytes(plane):0);
            if(plane) ggml_backend_tensor_get(plane,reference.data(),0,reference.size());
            assert(reference==committed_planes[plane_index++]);
        }
    std::fprintf(stderr, "PASS admitted paged adapter retained%d cancel%d journal exact accepted routes\n",
                 retained, cancel || invalid_rows);
    if(split&&io_fail)split->restore_file();
    scratch.reset();
    manager_owner.reset();
    free_deepseek4_paged_cache(cache);
    free_deepseek4_cache(dense);
}
} // namespace
#include "prefill/paged_target_long_fixture.h"
// Ordinary multi-client decode has no deferred speculative transaction. Its
// immutable maps can still share one upload per ratio/source capacity.
void check_shared_decode(ggml_backend_t backend, DeepSeek4Weights &weights,
                         ds41_fixture::AdaptiveFixture &adaptive) {
    constexpr int q=4, context=1152, stride=context/128;
    const bool independent_test=std::getenv("DS41_INDEPENDENT_ATTENTION_TEST");
    weights.n_indexer_top_k=independent_test?512:2;
    weights.compress_ratios={2,2};
    for(auto &layer:weights.layers)layer.attn_compressor_ape=nullptr;
    const int32_t slots[]{0,1,2,3}, tokens[]{4,5,6,7};
    std::vector<int32_t> tables(q*stride);
    for(int t=0;t<q;++t)for(int b=0;b<stride;++b)
        tables[t*stride+b]=(b*5)%stride+t*stride;
    std::vector<float> embedding(q*weights.n_embd);
    assert(weights.embedder.embed(tokens,q,embedding.data()));
    auto ticket=ggml_backend_cuda_reserve_workspace(backend,q*weights.n_vocab*sizeof(float),
        ggml_cuda_workspace_kind::HostGraphBuffer);
    auto output=PinnedGraphMetadata::create(adaptive.registry->owner_metadata_pool(),
        q*weights.n_vocab*sizeof(float),std::move(ticket));
    struct Result {std::vector<float> logits;std::vector<unsigned char> state;size_t gather=0,graphs=0,typed=0;};
    auto run=[&](bool shared,bool buckets,bool accelerated=false,bool mixed_short=false) {
        setenv("LUCE_DS41_SHARE_PAGED_MAP_INPUTS",shared?"1":"0",1);
        setenv("LUCE_DS41_PAGED_MAP_BUCKETS",buckets?"1":"0",1);
        setenv("LUCE_DS41_INDEXER_DIRECT_PAGED_B",accelerated?"1":"0",1);
        setenv("GGML_CUDA_EAGER_REPLAY",accelerated?"1":"0",1);
        setenv("GGML_CUDA_EAGER_POOL_ARENA",accelerated?"1":"0",1);
        if(accelerated&&independent_test)unsetenv("LUCE_DS41_INDEPENDENT_PAGED_ATTENTION");
        else setenv("LUCE_DS41_INDEPENDENT_PAGED_ATTENTION","0",1);
        ggml_cuda_eager_replay_stats before{},after{};
        assert(ggml_backend_cuda_eager_replay_get_stats(backend,&before));
        const auto direct_before=ggml_backend_cuda_get_indexer_direct_paged_launch_count();
        DeepSeek4PagedCache cache;
        assert(create_deepseek4_paged_cache(backend,weights,q,context,q*stride,cache));
        Result result;
        for(int round=0;round<8;++round) {
            int64_t positions[q];ds41_sample_row rows[q];
            const uint8_t want[]{1,1,1,1};
            for(int t=0;t<q;++t){positions[t]=1030+round+t*2;
                if(mixed_short&&t==3)positions[t]=13+round;
                rows[t]={uint64_t(100+t),uint64_t(positions[t]),1,1};}
            std::vector<float> unused;std::vector<int32_t> argmax;
            assert(deepseek4_paged_gathered_step(backend,0,weights,cache,embedding.data(),tokens,
                positions,slots,q,tables.data(),stride,false,want,unused,argmax,nullptr,nullptr,nullptr,
                reinterpret_cast<const uint64_t*>(rows),static_cast<float*>(output->data()),q*weights.n_vocab));
            auto *data=static_cast<float*>(output->data());
            result.logits.insert(result.logits.end(),data,data+q*weights.n_vocab);
        }
        auto *runtime=static_cast<Ds4PagedGatheredRuntime*>(cache.gathered_runtime);
        for(size_t i=0;i<runtime->model.fused_verify_graph_cache.slots.size();++i)
            if(runtime->model.fused_verify_graph_cache.slots[i].built()){
                ++result.graphs;
                result.gather=std::max(result.gather,size_t(runtime->model.fused_verify_graph_cache.extra[i].paged_gather_n));
                int combined=0;
                const auto *graph=runtime->model.fused_verify_graph_cache.slots[i].sg.gf;
                for(int node=0;node<graph->n_nodes;++node)
                    combined+=std::strcmp(graph->nodes[node]->name,"ds41_independent_mapped_attention")==0;
                assert(combined==(accelerated&&independent_test&&!mixed_short?weights.n_layer:0));
                result.typed+=size_t(combined);
            }
        for(const auto &layer:cache.layers)
            for(auto *plane:{layer.raw_kv,layer.comp_kv,layer.index_comp_kv,
                    layer.attn_compressor.state_kv,layer.attn_compressor.state_score})
                if(plane){size_t offset=result.state.size();result.state.resize(offset+ggml_nbytes(plane));
                    ggml_backend_tensor_get(plane,result.state.data()+offset,0,ggml_nbytes(plane));}
        if(accelerated){
            assert(ggml_backend_cuda_eager_replay_get_stats(backend,&after));
            const auto direct=ggml_backend_cuda_get_indexer_direct_paged_launch_count()-direct_before;
            std::fprintf(stderr,"four-slot accelerated direct=%zu captures=%llu replays=%llu fallbacks=%llu reason=%s\n",
                direct,(unsigned long long)(after.captures-before.captures),
                (unsigned long long)(after.replays-before.replays),
                (unsigned long long)(after.fallbacks-before.fallbacks),after.last_fallback);
            assert(direct>0);
            // This random-weight fixture owns real admitted buffers but has
            // no VMM baseline catalog. The production ownership proof must
            // refuse replay rather than treating those weights as certified.
            assert(after.captures==before.captures&&after.replays==before.replays);
            assert(after.fallbacks==before.fallbacks+8);
            assert(std::strcmp(after.last_fallback,"missing_resident_lease")==0);
        }
        free_deepseek4_paged_cache(cache);
        return result;
    };
    const auto reference=run(false,false),shared=run(true,false),bucketed=run(true,true),fast=run(true,true,true);
    compare(shared.logits,reference.logits,"four-slot ordinary shared decode");
    compare(bucketed.logits,reference.logits,"four-slot ordinary bucketed shared decode");
    compare(fast.logits,reference.logits,"four-slot direct-paged decode with replay refusal");
    assert(shared.state==reference.state&&bucketed.state==reference.state&&fast.state==reference.state);
    assert(shared.gather*2==reference.gather);
    assert(bucketed.graphs==2&&reference.graphs>bucketed.graphs);
    if(independent_test){
        const auto old_mixed=run(false,false,false,true),new_mixed=run(true,true,true,true);
        compare(new_mixed.logits,old_mixed.logits,"four-slot short-peer fallback");
        assert(new_mixed.state==old_mixed.state&&new_mixed.typed==0);
    }
    std::fprintf(stderr,"PASS four-slot ordinary maps exact state/logits gather=%zu->%zu graphs=%zu->%zu independent_typed_nodes=%zu\n",
        reference.gather,shared.gather,reference.graphs,bucketed.graphs,fast.typed);
}
void check_synthetic_seed(ggml_backend_t backend,DeepSeek4Weights &weights,
                          ds41_fixture::AdaptiveFixture &adaptive) {
    weights.n_indexer_top_k=2;weights.compress_ratios={2,2};
    for(auto &layer:weights.layers)layer.attn_compressor_ape=nullptr;
    auto ticket=ggml_backend_cuda_reserve_workspace(backend,4*weights.n_vocab*sizeof(float),
        ggml_cuda_workspace_kind::HostGraphBuffer);
    auto output=PinnedGraphMetadata::create(adaptive.registry->owner_metadata_pool(),
        4*weights.n_vocab*sizeof(float),std::move(ticket));
    struct Result{std::vector<float> logits;std::vector<unsigned char> state;};
    auto run=[&](bool batch){
        DeepSeek4PagedCache cache;
        assert(create_deepseek4_paged_cache(backend,weights,4,128,4,cache));
        Result result;
        {
            ds41_bench::SyntheticPagedSeed seed(backend,cache,weights.n_vocab,6,3);
            bool refused=false;
            try{ds41_bench::SyntheticPagedSeed alias(backend,cache,weights.n_vocab,6,3);}
            catch(const std::invalid_argument&){refused=true;}
            assert(refused&&cache.pool->active_sequence_count()==4);
            for(int lane=0;lane<4;++lane){assert(cache.engram_tokens[lane].at(5)==4+lane);
                assert(seed.rows[lane].slot_generation>0);
                for(int other=0;other<lane;++other)assert(seed.tables[lane]!=seed.tables[other]);}
            for(int round=0;round<3;++round){
                std::vector<int32_t> next(4);
                for(int first=0;first<4;first+=batch?4:1){
                    const int count=batch?4:1;
                    for(int lane=first;lane<first+count;++lane)seed.append_lane(lane);
                    std::vector<float> embedding(size_t(count)*weights.n_embd),unused;
                    assert(weights.embedder.embed(seed.tokens.data()+first,count,embedding.data()));
                    const uint8_t want[]{1,1,1,1};std::vector<int32_t> argmax;
                    assert(deepseek4_paged_gathered_step(backend,0,weights,cache,embedding.data(),
                        seed.tokens.data()+first,seed.positions.data()+first,seed.slots.data()+first,count,
                        seed.tables.data()+first,1,false,want,unused,argmax,nullptr,nullptr,nullptr,
                        reinterpret_cast<const uint64_t*>(seed.rows.data()+first),
                        static_cast<float*>(output->data()),4*weights.n_vocab));
                    const auto *data=static_cast<float*>(output->data());
                    result.logits.insert(result.logits.end(),data,data+count*weights.n_vocab);
                    std::copy(argmax.begin(),argmax.end(),next.begin()+first);
                }
                std::copy(next.begin(),next.end(),seed.tokens.begin());
            }
            for(const auto &layer:cache.layers)
                for(auto *plane:{layer.raw_kv,layer.comp_kv,layer.index_comp_kv,
                        layer.attn_compressor.state_kv,layer.attn_compressor.state_score})
                    if(plane){size_t offset=result.state.size();result.state.resize(offset+ggml_nbytes(plane));
                        ggml_backend_tensor_get(plane,result.state.data()+offset,0,ggml_nbytes(plane));}
        }
        assert(cache.pool->active_sequence_count()==0&&cache.pool->free_block_count()==4);
        free_deepseek4_paged_cache(cache);return result;
    };
    const auto batch=run(true),serial=run(false);
    compare(batch.logits,serial.logits,"synthetic seed q4 vs four q1");assert(batch.state==serial.state);
    std::fprintf(stderr,"PASS synthetic seed exact q4/fourq1 logits/state, exclusive pool pages, valid Engram history, active-cache refusal, drained release\n");
}
int main() {
    if(std::getenv("DS41_INDEPENDENT_ATTENTION_TEST")){
        setenv("GGML_CUDA_MLA_PAGED_WMMA_HEAD_GROUPS","1",1);
        setenv("GGML_CUDA_MLA_STREAM_WMMA_SPLITS","5",1);
    }
    if (std::getenv("DS41_PAGED_MAP_BUCKET_TEST"))
        setenv("LUCE_DS41_PAGED_MAP_BUCKETS", "1", 1);
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    setenv("LUCE_DS41_VERIFY_GRAPH_DECODE", "1", 1);
    setenv("LUCE_DS4_FUSED_VERIFY", "1", 1);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    DeepSeek4Weights weights;
    std::vector<uint64_t> pointers;
    const bool long_position = std::getenv("DS41_PAGED_TARGET_64K");
    ds41_fixture::initialize_random_target(weights, backend, long_position ? 128 : 2, 0, pointers);
    weights.layers[1] = weights.layers[0];
    weights.n_indexer_top_k = 512; // all compressed rows; indexed semantics tested separately.
    const bool shared_decode=std::getenv("DS41_SHARED_DECODE_TEST")||std::getenv("DS41_INDEPENDENT_ATTENTION_TEST");
    const bool synthetic_seed=std::getenv("DS41_SYNTHETIC_SEED_TEST");
    if (!long_position&&!shared_decode&&!synthetic_seed)
        for (int accepted : {0, 1, 3}) check(backend, weights, accepted);
    deepseek4_release_runtime_graphs(weights);
    weights.shared_hc_mirrors.reset();
    ds41_fixture::initialize_embeddings(weights);
    ggml_backend_cuda_trim_pool(backend);
    std::unique_ptr<PagedEngramSplitFixture> split;
    if(std::getenv("DS41_ENGRAM_PREFIX_TEST")){
        setenv("LUCE_DS41_ENGRAM_SEED_READ_AHEAD","1",1);
        setenv("GGML_CUDA_EAGER_REPLAY","1",1);setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);
        split=std::make_unique<PagedEngramSplitFixture>(weights,pointers);
    }
    {
        ds41_fixture::AdaptiveFixture adaptive(backend, weights, pointers, size_t(256)<<20, size_t(4)<<30,
            (split||shared_decode)?size_t(256)<<20:0);
        if(synthetic_seed)check_synthetic_seed(backend,weights,adaptive);
        else if(shared_decode)check_shared_decode(backend,weights,adaptive);
        else if(split){
            split->bind(adaptive);
            check_adapter(backend,weights,adaptive,0,true,false,1,split.get()); // q1 stays unsplit
            for(uint32_t q:{2U,3U,4U,5U}){
                check_adapter(backend,weights,adaptive,int(q),false,false,q,split.get());
                check_adapter(backend,weights,adaptive,0,true,false,q,split.get());
                check_adapter(backend,weights,adaptive,0,false,false,q,split.get(),true);
            }
        } else
        if (long_position) {
            weights.compress_ratios = ds4_env_flag("DS41_PAGED_MAP_BUCKET_TEST")
                ? std::vector<uint32_t>{1, 2} : std::vector<uint32_t>{2, 128};
            weights.layers[0].attn_compressor_ape = nullptr; // V4.1 ratio2 has no APE.
            if (ds4_env_flag("DS41_PAGED_MAP_BUCKET_TEST"))
                weights.layers[1].attn_compressor_ape = nullptr;
            for (int retained : {0, 1, 3}) check_long_adapter(backend, weights, adaptive, retained, false);
            check_long_adapter(backend, weights, adaptive, 0, true);
            if (ds4_env_flag("DS41_PAGED_MAP_BUCKET_TEST"))
                for (int q : {1, 2, 4, 5}) {
                    check_long_adapter(backend, weights, adaptive, q, false, q);
                    check_long_adapter(backend, weights, adaptive, 1, false, q);
                }
        } else {
            for (uint32_t q : {2U,3U,4U,5U})
                for (uint32_t retained=0;retained<=q;++retained)
                    check_adapter(backend,weights,adaptive,int(retained),false,false,q);
            check_adapter(backend, weights, adaptive, 0, true);
            check_adapter(backend, weights, adaptive, 0, false, true);
        }
    }
    split.reset();
    deepseek4_release_runtime_graphs(weights);
    weights.shared_hc_mirrors.reset();
    ggml_backend_buffer_free(weights.buf);
    ggml_free(weights.ctx);
    ggml_backend_free(backend);
}
