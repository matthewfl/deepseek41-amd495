// Actual paged target verification and rollback, using bounded random weights.
#define DS41_COHORT_GRAPH_FIXTURE 1
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/deepseek4_paged_mtp.cpp"
#include "deepseek4/deepseek4_paged_observation.cpp"
#include "deepseek4/deepseek4_paged_target.cpp"
#include "common/concurrency/seq_slot_manager.cpp"
#include "common/concurrency/paged_kv_pool.cpp"
#include "prefill/random_dspark_fixture.h"
#include "prefill/adaptive_target_fixture.h"
#include "../../bench/synthetic_paged_seed.h"
#include "ggml-cuda/eager-replay-limits.h"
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
void compare_cohort_payload(const unsigned char *left,const unsigned char *right,size_t bytes,
                            ggml_type type,bool exact,const char *name,double limit=1.5e-3) {
    if(exact){assert(!std::memcmp(left,right,bytes));return;}
    assert(type==GGML_TYPE_F32||type==GGML_TYPE_F16);
    double error=0,signal=0,maxabs=0;
    const size_t step=ggml_type_size(type);
    for(size_t offset=0;offset<bytes;offset+=step){float a,b;
        if(type==GGML_TYPE_F32){std::memcpy(&a,left+offset,4);std::memcpy(&b,right+offset,4);}
        else {ggml_fp16_t ah,bh;std::memcpy(&ah,left+offset,2);std::memcpy(&bh,right+offset,2);a=ggml_fp16_to_fp32(ah);b=ggml_fp16_to_fp32(bh);}
        assert(std::isfinite(a)&&std::isfinite(b));error+=double(a-b)*(a-b);signal+=double(b)*b;maxabs=std::max(maxabs,double(std::abs(a-b)));
    }
    const double nmse=error/std::max(signal,1e-30);
    if(error)std::fprintf(stderr,"cohort payload %s nmse%.9g maxabs%.9g\n",name,nmse,maxabs);
    assert(nmse<=limit);
}
void check_cohort_resident_rows_gate() {
    DeepSeek4Weights w;DeepSeek4FusedDecodeGraph graph;ggml_tensor input{};graph.inp_embed=&input;
    for(int rows=1;rows<=5;++rows){input.ne[1]=rows;assert(ds4_fused_resident_rows_eligible(w,graph));}
    w.admitted_cohort_rows=12;
    for(int rows=6;rows<=13;++rows){input.ne[1]=rows;assert(!ds4_fused_resident_rows_eligible(w,graph));}
    for(int rows:{8,12}){
        input.ne[1]=rows;graph.typed_paged_cohort_rows=rows;
        assert(ds4_fused_resident_rows_eligible(w,graph));
        w.admitted_cohort_rows=rows-1;assert(!ds4_fused_resident_rows_eligible(w,graph));
        w.admitted_cohort_rows=0;assert(!ds4_fused_resident_rows_eligible(w,graph));
        w.admitted_cohort_rows=12;graph.typed_paged_cohort_rows=rows-1;
        assert(!ds4_fused_resident_rows_eligible(w,graph));
    }
    input.ne[1]=13;graph.typed_paged_cohort_rows=13;assert(!ds4_fused_resident_rows_eligible(w,graph));
    graph.reset_nodes();assert(!graph.typed_paged_cohort_rows&&!ds4_fused_resident_rows_eligible(w,graph));
    std::fprintf(stderr,"PASS fused resident rows: legacy<=5, authenticated/admitted q8/q12, malformed and reset rejected\n");
}
// Paired backend evidence, not a fabricated registry resident lease: this
// owner owns every payload/context used by the real tagged q8/q12 FFN graph.
struct CohortFfnReplayOwner {
    ggml_backend_t backend;
    std::shared_ptr<MandatoryWorkspaceCudaProvider> provider;
    ggml_context *ctx=ggml_init({32u<<20,nullptr,true});
    ggml_backend_buffer_t buffer=nullptr;ggml_cgraph *graph=nullptr;
    ggml_tensor *input,*ids,*routing,*shared,*pointers,*formats,*journal,*rows,*images,*output;
    CohortFfnReplayOwner(ggml_backend_t b,const DeepSeek4Weights&w,
        std::shared_ptr<MandatoryWorkspaceCudaProvider> p,int n,int view_nodes=0):backend(b),provider(std::move(p)) {
        const auto &layer=w.layers[0];
        auto *gate=ggml_dup_tensor(ctx,layer.ffn_gate_exps),*up=ggml_dup_tensor(ctx,layer.ffn_up_exps),*down=ggml_dup_tensor(ctx,layer.ffn_down_exps);
        input=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,5120,n);ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,6,n);
        routing=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,6,n);shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,5120,n);
        pointers=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,6,6);formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,6);
        const size_t words=12+sizeof(ds41_sample_tail)/8;
        journal=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,words);rows=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,GGML_DS41_SAMPLE_ROW_WORDS,n);
        images=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,words,n);
        auto *viewed=input;
        for(int i=0;i<view_nodes;++i)viewed=ggml_view_2d(ctx,viewed,5120,n,input->nb[1],0);
        output=ggml_ds41_adaptive_ffn_cohort(ctx,viewed,ids,routing,pointers,formats,shared,2304,10.f,journal,rows,images,0,n);
        graph=ggml_new_graph_custom(ctx,65536,false);ggml_build_forward_expand(graph,output);
        buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
        ggml_backend_tensor_copy(layer.ffn_gate_exps,gate);ggml_backend_tensor_copy(layer.ffn_up_exps,up);ggml_backend_tensor_copy(layer.ffn_down_exps,down);
        std::vector<uint64_t> table(36,0);for(int j=0;j<3;++j){auto *plane=j==0?gate:j==1?up:down;
            for(int e=0;e<6;++e)table[j*6+e]=reinterpret_cast<uintptr_t>(plane->data)+e*plane->nb[2];}
        ggml_backend_tensor_set(pointers,table.data(),0,table.size()*8);
        std::array<uint8_t,6> format;format.fill(16);ggml_backend_tensor_set(formats,format.data(),0,6);
        std::vector<float>x(5120*n),sh(x.size()),rw(6*n,1.f/6);std::vector<int32_t> selected(6*n);
        std::vector<ds41_sample_row> identities(n);
        for(int t=0;t<n;++t){identities[t]={uint64_t(700+t/3),uint64_t(1030+t%3),1,1};
            for(int e=0;e<6;++e)selected[t*6+e]=e;
            for(int d=0;d<5120;++d){x[t*5120+d]=float((d*13+t*7)%41-20)*.001f;sh[t*5120+d]=float((d+t)%17)*.002f;}}
        ggml_backend_tensor_set(input,x.data(),0,x.size()*4);ggml_backend_tensor_set(shared,sh.data(),0,sh.size()*4);
        ggml_backend_tensor_set(ids,selected.data(),0,selected.size()*4);ggml_backend_tensor_set(routing,rw.data(),0,rw.size()*4);
        ggml_backend_tensor_set(rows,identities.data(),0,identities.size()*sizeof(ds41_sample_row));
        assert(ggml_backend_supports_op(backend,output));
    }
    void reset_journal(){std::vector<uint64_t> values(ggml_nelements(journal));auto *tail=reinterpret_cast<ds41_sample_tail*>(values.data()+12);
        tail->magic=DS41_SAMPLE_MAGIC;tail->enabled=1;tail->cadence=1;tail->epoch=7;
        ggml_backend_tensor_set(journal,values.data(),0,values.size()*8);}
    ~CohortFfnReplayOwner(){ggml_backend_synchronize(backend);
        ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(ctx),ggml_get_mem_size(ctx));
        ggml_backend_buffer_free(buffer);ggml_free(ctx);}
};
void check_cohort_ffn_replay(ggml_backend_t backend,const DeepSeek4Weights&w,ds41_fixture::AdaptiveFixture &adaptive) {
    setenv("GGML_CUDA_EAGER_POOL_ARENA","1",1);
    auto budget=std::make_shared<ggml_cuda_eager_pool_budget>(adaptive.provider,32u<<20);
    assert(ggml_backend_cuda_set_eager_pool_budget(backend,budget));
    const bool wide_topology=std::getenv("DS41_COHORT_REPLAY_TOPOLOGY_TEST");
    static_assert(ggml_cuda_eager_topology_nodes_supported(32768));
    static_assert(!ggml_cuda_eager_topology_nodes_supported(32769));
    static_assert(ggml_cuda_eager_captured_nodes_fit(32768,0));
    static_assert(ggml_cuda_eager_captured_nodes_fit(8,32760));
    static_assert(!ggml_cuda_eager_captured_nodes_fit(9,32760));
    for(int test=0;test<(wide_topology?4:2);++test){
        const int n=test==0?8:12;
        const int views=!wide_topology?0:test==0?9000:test==1?19490:test==2?32767:32768;
        const bool reject=wide_topology&&test==3;
        auto owner=std::make_shared<CohortFfnReplayOwner>(backend,w,adaptive.provider,n,views);
        assert(owner->graph->n_nodes==views+1);
        std::vector<float> expected(5120*n),actual(expected.size());std::vector<uint64_t> images(ggml_nelements(owner->images)),replayed(images.size());
        ScopedCudaGraphOverrides overrides(true);
        setenv("GGML_CUDA_EAGER_REPLAY","0",1);owner->reset_journal();
        assert(ggml_backend_graph_compute(backend,owner->graph)==GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(owner->output,expected.data(),0,expected.size()*4);ggml_backend_tensor_get(owner->images,images.data(),0,images.size()*8);
        ggml_cuda_eager_replay_stats before{},after{};assert(ggml_backend_cuda_eager_replay_get_stats(backend,&before));
        setenv("GGML_CUDA_EAGER_REPLAY","1",1);
        for(int round=0;round<(reject?1:6);++round){owner->reset_journal();
            assert(ggml_backend_cuda_eager_replay_begin(backend,owner->graph,std::static_pointer_cast<const void>(owner)));
            assert(ggml_backend_graph_compute(backend,owner->graph)==GGML_STATUS_SUCCESS);ggml_backend_cuda_eager_replay_end(backend);
            ggml_backend_tensor_get(owner->output,actual.data(),0,actual.size()*4);ggml_backend_tensor_get(owner->images,replayed.data(),0,replayed.size()*8);
            assert(actual==expected&&replayed==images);}
        assert(ggml_backend_cuda_eager_replay_get_stats(backend,&after));
        std::fprintf(stderr,"COHORT_BACKEND_REPLAY q%d topology_nodes=%d captures=%llu replays=%llu fallbacks=%llu exact_output_allN_journal=1 signature_peak=%llu hip_peak=%llu last_fallback=%s\n",n,owner->graph->n_nodes,
            (unsigned long long)(after.captures-before.captures),(unsigned long long)(after.replays-before.replays),(unsigned long long)(after.fallbacks-before.fallbacks),(unsigned long long)after.signature_capacity_peak,
            (unsigned long long)after.hip_nodes_peak,after.last_fallback);
        if(reject){
            assert(after.captures==before.captures&&after.replays==before.replays&&after.fallbacks==before.fallbacks+1);
            assert(!std::strcmp(after.last_fallback,"unsupported_graph_or_arena"));
            std::vector<uint64_t> journal(ggml_nelements(owner->journal));ggml_backend_tensor_get(owner->journal,journal.data(),0,journal.size()*8);
            assert(reinterpret_cast<const ds41_sample_tail*>(journal.data()+12)->counter==uint64_t(n));
        } else assert(after.captures>before.captures&&after.replays>=before.replays+4&&after.fallbacks==before.fallbacks);
        assert(after.hip_nodes_current<=ggml_cuda_eager_max_total_hip_nodes&&after.signature_capacity_current<=ggml_cuda_eager_max_signature_bytes);
        ggml_backend_cuda_graph_invalidate_range(backend,ggml_get_mem_buffer(owner->ctx),ggml_get_mem_size(owner->ctx));
    }
    setenv("GGML_CUDA_EAGER_REPLAY","0",1);
}
void check_cohort_graph(ggml_backend_t backend,DeepSeek4Weights &weights,
                        ds41_fixture::AdaptiveFixture &adaptive) {
    check_cohort_resident_rows_gate();
    weights.admitted_cohort_rows=12;
    if(std::getenv("DS41_COHORT_REPLAY_TEST")) {
        check_cohort_ffn_replay(backend,weights,adaptive);
        // This selector owns a deliberately small replay arena. The full
        // numerical graph profiles run separately with their original pool.
        return;
    }
    const bool capture_boundaries=std::getenv("DS41_COHORT_CAPTURE_BOUNDARIES");
    weights.compress_ratios={1,2};for(auto &layer:weights.layers)layer.attn_compressor_ape=nullptr;
    const auto allocate=[&](size_t bytes){
        auto ticket=ggml_backend_cuda_reserve_workspace(backend,bytes,ggml_cuda_workspace_kind::HostGraphBuffer);
        return PinnedGraphMetadata::create(adaptive.registry->owner_metadata_pool(),bytes,std::move(ticket));
    };
    const auto ffn_values=[&](DeepSeek4PagedCache& cache,int source) {
        auto *runtime=static_cast<Ds4PagedGatheredRuntime*>(cache.gathered_runtime);
        DeepSeek4FusedDecodeGraph *latest=nullptr;
        for(auto &graph:runtime->model.fused_verify_graph_cache.slots)
            if(graph.built()&&(!latest||graph.last_use>latest->last_use))latest=&graph;
        std::vector<float> result;
        for(int node=0;node<latest->sg.gf->n_nodes;++node) {
            auto *op=latest->sg.gf->nodes[node];if(op->op!=GGML_OP_DS41_ADAPTIVE_FFN)continue;
            auto *tensor=source<0?op:op->src[source];size_t offset=result.size();result.resize(offset+ggml_nelements(tensor));
            ggml_backend_tensor_get(tensor,result.data()+offset,0,ggml_nbytes(tensor));
        }
        return result;
    };
    const auto named_values=[&](DeepSeek4PagedCache&cache,const char*name) {
        auto *runtime=static_cast<Ds4PagedGatheredRuntime*>(cache.gathered_runtime);DeepSeek4FusedDecodeGraph *latest=nullptr;
        for(auto &graph:runtime->model.fused_verify_graph_cache.slots)if(graph.built()&&(!latest||graph.last_use>latest->last_use))latest=&graph;
        auto*tensor=ggml_get_tensor(latest->sg.ctx,name);assert(tensor);
        std::vector<float>values(ggml_nelements(tensor));ggml_backend_tensor_get(tensor,values.data(),0,ggml_nbytes(tensor));return values;
    };
    for(const auto widths: {std::array<uint32_t,4>{2,2,2,2},std::array<uint32_t,4>{3,3,3,3},std::array<uint32_t,4>{3,2,1,3}}) {
        std::array<PagedMtpCohortSlot,4> sequences;
        for(int slot=0;slot<4;++slot)sequences[slot]={slot,1,uint64_t(700+slot),uint64_t(13+slot*3),widths[slot]};
        if(std::getenv("DS41_COHORT_PROFILE_TEST"))for(int slot=0;slot<4;++slot)
            sequences[slot].serving_profile=ServingProfile(widths[0]==3&&widths[3]==3&&widths[1]==3
                ?1+slot%2:slot%3);
        const auto manifest=PagedMtpCohortRows::make(sequences.data(),4,256);const size_t n=manifest.rows;
        DeepSeek4PagedCache reference,candidate;
        assert(create_deepseek4_paged_cache(backend,weights,4,256,8,reference));
        assert(create_deepseek4_paged_cache(backend,weights,4,256,8,candidate));
        std::vector<int32_t> tokens(n),slots(n),tables(n*2);std::vector<int64_t> positions(n);
        std::vector<float> embeddings(n*weights.n_embd),features(n*weights.n_embd*2),expected_features(features.size());
        std::vector<int32_t> expected_argmax;std::vector<float> expected_logits;
        std::array<std::vector<float>,3>expected_ffn;for(auto&v:expected_ffn)v.resize(2*n*weights.n_embd);
        std::array<std::vector<float>,4>expected_attention;expected_attention[0].resize(n*32768);expected_attention[1].resize(n*weights.n_embd);expected_attention[2].resize(n*8192);expected_attention[3].resize(n*32768);
        for(size_t row=0;row<n;++row){slots[row]=manifest.row_slots[row];positions[row]=manifest.identities[row].position;
            tokens[row]=int(row%8);tables[row*2]=(slots[row]*3)%8;tables[row*2+1]=(slots[row]*3+1)%8;
            for(int d=0;d<weights.n_embd;++d)embeddings[row*weights.n_embd+d]=float(int((row*17+d*13)%59)-29)*.002f;}
        // Explicit non-overlapping fragmented pages, including unused second pages.
        const int32_t pages[4][2]={{6,1},{3,7},{0,4},{5,2}};
        for(size_t row=0;row<n;++row)std::copy_n(pages[slots[row]],2,tables.data()+row*2);
        auto output=allocate(n*weights.n_vocab*sizeof(float));
        std::vector<uint64_t> initial_journal(ggml_nelements(adaptive.journal));
        ggml_backend_tensor_get(adaptive.journal,initial_journal.data(),0,initial_journal.size()*8);
        std::vector<int> captures{0,1};
        std::array<std::shared_ptr<PinnedGraphMetadata>,4> reference_owners,candidate_owners;
        std::array<DeepSeek4PagedMtpRollback,4> reference_rollbacks,candidate_rollbacks;
        DeepSeek4PagedCohortGraphInputs input;input.snapshots.manifest=manifest;
        std::array<DeepSeek4PagedPrefixSnapshots,4> reference_snapshots;
        for(size_t sequence=0;sequence<4;++sequence){
            const size_t first=manifest.offsets[sequence],width=widths[sequence];
            const size_t bytes=DeepSeek4PagedMtpRollback::required_bytes(candidate,width);
            for(int mode=0;mode<2;++mode){
                auto &owner=mode?candidate_owners[sequence]:reference_owners[sequence];owner=allocate(bytes);
                auto &rollback=mode?candidate_rollbacks[sequence]:reference_rollbacks[sequence];
                auto &cache=mode?candidate:reference;
                rollback.save(cache,sequence,positions[first],width,pages[sequence],2,owner->data(),owner->size());
                auto snapshot=rollback.snapshots(cache,width,owner);
                snapshot.device_data=static_cast<unsigned char*>(owner->mapped_device_data())+(snapshot.data-static_cast<unsigned char*>(owner->data()));
                if(mode)input.snapshots.slot_snapshots[sequence]=snapshot;else reference_snapshots[sequence]=snapshot;
            }
            std::vector<float> unused;std::vector<int32_t> argmax;std::vector<uint8_t>want(width,1);
            assert(deepseek4_paged_gathered_step(backend,0,weights,reference,embeddings.data()+first*weights.n_embd,
                tokens.data()+first,positions.data()+first,slots.data()+first,width,tables.data()+first*2,2,false,want.data(),
                unused,argmax,nullptr,nullptr,nullptr,reinterpret_cast<const uint64_t*>(manifest.identities.data()+first),
                static_cast<float*>(output->data())+first*weights.n_vocab,(n-first)*weights.n_vocab,
                &captures,expected_features.data()+first*weights.n_embd*2,(n-first)*weights.n_embd*2,
                nullptr,width>1?&reference_snapshots[sequence]:nullptr));
            if(capture_boundaries){auto values=named_values(reference,"cohort_debug_rotated");assert(values.size()==width*32768);std::copy_n(values.data(),width*32768,expected_attention[3].data()+first*32768);}
            if(capture_boundaries){auto values=named_values(reference,"cohort_debug_attnlow");for(size_t group=0;group<8;++group)for(size_t row=0;row<width;++row)
                std::copy_n(values.data()+(group*width+row)*1024,1024,expected_attention[2].data()+(first+row)*8192+group*1024);}
            if(capture_boundaries)for(int kind=0;kind<2;++kind){size_t dim=kind?weights.n_embd:32768;auto values=named_values(reference,kind?"cohort_debug_attnout_0":"cohort_debug_context_0");
                std::copy_n(values.data(),width*dim,expected_attention[kind].data()+first*dim);}
            if(capture_boundaries)for(int kind=0;kind<3;++kind){auto values=ffn_values(reference,kind==0?0:kind==1?6:-1);
                for(int layer=0;layer<2;++layer)std::copy_n(values.data()+layer*width*weights.n_embd,width*weights.n_embd,
                    expected_ffn[kind].data()+(layer*n+first)*weights.n_embd);}
            auto *logits=static_cast<float*>(output->data())+first*weights.n_vocab;
            expected_logits.insert(expected_logits.end(),logits,logits+width*weights.n_vocab);
            expected_argmax.insert(expected_argmax.end(),argmax.begin(),argmax.end());
        }
        ggml_backend_tensor_set(adaptive.journal,initial_journal.data(),0,initial_journal.size()*8);
        input.journal_layer_bytes=adaptive.stride*8;input.journal_bytes=2*n*input.journal_layer_bytes;
        auto images=allocate(input.journal_bytes);input.journal_owner=images;
        input.journal_host=static_cast<unsigned char*>(images->data());input.journal_device=static_cast<unsigned char*>(images->mapped_device_data());
        auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
        input.active_transaction=adaptive.registry->begin_paged_cohort(stream,manifest,adaptive.journal_backup,
            adaptive.journal_backup->data(),adaptive.journal_backup->size());
        std::vector<float> unused;std::vector<int32_t> argmax;std::vector<uint8_t>want(n,1);
        auto forged=input;forged.active_transaction=std::make_shared<int>(1);
        assert(!deepseek4_paged_cohort_step(backend,0,weights,candidate,embeddings.data(),tokens.data(),positions.data(),slots.data(),n,
            tables.data(),2,false,want.data(),unused,argmax,nullptr,nullptr,nullptr,static_cast<float*>(output->data()),n*weights.n_vocab,
            &captures,features.data(),features.size(),forged));
        assert(deepseek4_paged_cohort_step(backend,0,weights,candidate,embeddings.data(),tokens.data(),positions.data(),slots.data(),n,
            tables.data(),2,false,want.data(),unused,argmax,nullptr,nullptr,nullptr,static_cast<float*>(output->data()),n*weights.n_vocab,
            &captures,features.data(),features.size(),input));
        if(capture_boundaries){auto values=named_values(candidate,"cohort_debug_rotated");assert(values.size()==n*32768);for(size_t row=0;row<n;++row){size_t count=0;double maxabs=0;for(size_t k=row*32768;k<(row+1)*32768;++k){count+=values[k]!=expected_attention[3][k];maxabs=std::max(maxabs,double(std::abs(values[k]-expected_attention[3][k])));}std::fprintf(stderr,"cohort inverseRoPE row%zu mismatches%zu maxabs%.9g\n",row,count,maxabs);}}
        if(capture_boundaries){auto values=named_values(candidate,"cohort_debug_attnlow");for(size_t row=0;row<n;++row){size_t count=0;double maxabs=0;
            for(size_t group=0;group<8;++group)for(size_t d=0;d<1024;++d){float a=values[(group*n+row)*1024+d],b=expected_attention[2][row*8192+group*1024+d];count+=a!=b;maxabs=std::max(maxabs,double(std::abs(a-b)));}
            std::fprintf(stderr,"cohort outputA row%zu mismatches%zu maxabs%.9g\n",row,count,maxabs);}}
        if(capture_boundaries)for(int kind=0;kind<2;++kind){size_t dim=kind?weights.n_embd:32768;auto values=named_values(candidate,kind?"cohort_debug_attnout_0":"cohort_debug_context_0");
            for(size_t row=0;row<n;++row){size_t count=0;double maxabs=0;for(size_t k=row*dim;k<(row+1)*dim;++k){count+=values[k]!=expected_attention[kind][k];maxabs=std::max(maxabs,double(std::abs(values[k]-expected_attention[kind][k])));}
                std::fprintf(stderr,"cohort attention kind%d row%zu slot%d position%lld mismatches%zu maxabs%.9g\n",kind,row,slots[row],(long long)positions[row],count,maxabs);}}
        if(capture_boundaries)for(int kind=0;kind<3;++kind){auto values=ffn_values(candidate,kind==0?0:kind==1?6:-1);
            for(int layer=0;layer<2;++layer){double maxabs=0;size_t count=0;
                for(size_t k=layer*n*weights.n_embd;k<(layer+1)*n*weights.n_embd;++k){maxabs=std::max(maxabs,double(std::abs(values[k]-expected_ffn[kind][k])));count+=values[k]!=expected_ffn[kind][k];}
                std::fprintf(stderr,"cohort debug layer%d kind%d mismatches=%zu maxabs=%.9g\n",layer,kind,count,maxabs);}}
        for(size_t layer=0;layer<candidate.layers.size();++layer){
            auto &a=candidate.layers[layer],&b=reference.layers[layer];
            const std::initializer_list<ggml_tensor*> left{a.raw_kv,a.comp_kv,a.index_comp_kv,a.attn_compressor.state_kv,a.attn_compressor.state_score,a.indexer_compressor.state_kv,a.indexer_compressor.state_score};
            const std::initializer_list<ggml_tensor*> right{b.raw_kv,b.comp_kv,b.index_comp_kv,b.attn_compressor.state_kv,b.attn_compressor.state_score,b.indexer_compressor.state_kv,b.indexer_compressor.state_score};
            auto ri=right.begin();for(auto *plane:left){auto *peer=*ri++;if(!plane){assert(!peer);continue;}
                std::vector<unsigned char>x(ggml_nbytes(plane)),y(x.size());ggml_backend_tensor_get(plane,x.data(),0,x.size());ggml_backend_tensor_get(peer,y.data(),0,y.size());compare_cohort_payload(x.data(),y.data(),x.size(),plane->type,n==12,"cache");
                // Addressing is exact even when propagated floating payloads differ:
                // every untouched physical/state row must remain byte-identical.
                const size_t row_bytes=ggml_row_size(plane->type,plane->ne[0]);
                for(size_t offset=0;offset<y.size();offset+=row_bytes)
                    if(std::all_of(y.begin()+offset,y.begin()+offset+row_bytes,[](unsigned char v){return v==0;}))
                        assert(!std::memcmp(x.data()+offset,y.data()+offset,row_bytes));}
        }
        for(size_t sequence=0;sequence<4;++sequence){const auto&a=input.snapshots.slot_snapshots[sequence],&b=reference_snapshots[sequence];
            for(size_t prefix=0;prefix<a.prefixes;++prefix){
                assert(!std::memcmp(a.data+prefix*a.stride,b.data+prefix*b.stride,sizeof(DeepSeek4EngramTokens)));
                size_t offset=sizeof(DeepSeek4EngramTokens);
                for(const auto&layer:candidate.layers)for(auto*plane:{layer.raw_kv,layer.attn_compressor.state_kv,layer.attn_compressor.state_score,layer.indexer_compressor.state_kv,layer.indexer_compressor.state_score})
                    if(plane){compare_cohort_payload(a.data+prefix*a.stride+offset,b.data+prefix*b.stride+offset,plane->nb[2],plane->type,n==12,"snapshot");offset+=plane->nb[2];}
                assert(offset==a.state_bytes);
            }
        }
        compare(std::vector<float>(static_cast<float*>(output->data()),static_cast<float*>(output->data())+n*weights.n_vocab),expected_logits,"cohort logits",n==12);
        compare(features,expected_features,"cohort features",n==12);
        compare_cohort_payload(reinterpret_cast<const unsigned char*>(output->data()),reinterpret_cast<const unsigned char*>(expected_logits.data()),n*weights.n_vocab*4,GGML_TYPE_F32,n==12,"logits",1e-4);
        compare_cohort_payload(reinterpret_cast<const unsigned char*>(features.data()),reinterpret_cast<const unsigned char*>(expected_features.data()),features.size()*4,GGML_TYPE_F32,n==12,"features",5e-5);size_t argmax_mismatches=0;for(size_t row=0;row<n;++row)argmax_mismatches+=argmax[row]!=expected_argmax[row];
        std::fprintf(stderr,"cohort q%zu argmax mismatches=%zu\n",n,argmax_mismatches);assert(!argmax_mismatches);
        // Random nonzero Q8_0 vocabulary matrix: argmax evidence is not a zero-head tie.
        assert(*std::max_element(expected_logits.begin(),expected_logits.end())-*std::min_element(expected_logits.begin(),expected_logits.end())>.01f);
        std::vector<std::vector<DeepSeek4GatheredLaneRows>> prepared(weights.n_layer);
        for(int layer=0;layer<weights.n_layer;++layer)assert(prepare_deepseek4_gathered_lane_rows(slots.data(),positions.data(),n,tables.data(),2,8,weights.compress_ratios[layer],prepared[layer]));
        DeepSeek4VerificationSizingInputs sizing;sizing.backend_capabilities=luce::deepseek4::graph_backend_capabilities(ggml_backend_name(backend));
        sizing.adaptive=true;sizing.bucket_history=false;sizing.hash_routing_loaded={false,false};sizing.capture_layers=captures;sizing.cohort=&input;
        const auto metadata=ds4_build_metadata_verification(weights,candidate,prepared,ggml_backend_get_default_buffer_type(backend),sizing);
        assert(metadata->graph.typed_paged_cohort_rows==n);
        const auto &estimate=metadata->sizing.result;
        if(!estimate.kernel_scratch.complete){auto *node=metadata->graph.sg.gf->nodes[estimate.kernel_scratch.first_unsupported_node];
            std::fprintf(stderr,"cohort unsupported op=%s a=%s[%lld,%lld,%lld] b=%s[%lld,%lld,%lld]\n",ggml_op_name(node->op),ggml_type_name(node->src[0]->type),(long long)node->src[0]->ne[0],(long long)node->src[0]->ne[1],(long long)node->src[0]->ne[2],ggml_type_name(node->src[1]->type),(long long)node->src[1]->ne[0],(long long)node->src[1]->ne[1],(long long)node->src[1]->ne[2]);}
        std::fprintf(stderr,"cohort sizing q%zu arena=%zu metadata=%zu nodes=%zu kernel_complete=%d kernel_total=%zu largest=%zu reason=%s\n",n,estimate.arena_bytes,estimate.metadata_bytes,estimate.graph_nodes,estimate.kernel_scratch.complete,estimate.kernel_scratch.total_charge,estimate.kernel_scratch.largest_request,estimate.kernel_scratch.reason.c_str());
        // F16 HC matrices in this fixture remain diagnostic until backend pool coverage qualifies them.
        assert(estimate.adaptive_ffn_nodes==size_t(weights.n_layer));
        auto merged=allocate(initial_journal.size()*8);
        const auto before_commit=adaptive.registry->stats().steps;
        size_t full_rows=0;
        for(size_t row=0;row<manifest.rows;++row)full_rows+=manifest.identities[row].serving_profile==0;
        assert(adaptive.registry->commit_paged_cohort_journal(stream,manifest,widths.data(),4,
            reinterpret_cast<const uint64_t*>(input.journal_host),input.journal_bytes,
            static_cast<uint64_t*>(merged->data()),merged->size(),merged));
        input.active_transaction.reset(); // all images passed the production merge validator.
        assert(adaptive.registry->stats().steps==before_commit+full_rows);
        free_deepseek4_paged_cache(reference);free_deepseek4_paged_cache(candidate);
        std::fprintf(stderr,"PASS typed cohort q%zu exact_q12_or_bounded_q2_RoPE_drift; random_head_argmax_exact; forged freeze rejected; ALLN journal merge validated\n",n);
    }
}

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
static void check_gathered_profiles(ggml_backend_t backend,DeepSeek4Weights &w,
                                    ds41_fixture::AdaptiveFixture &adaptive) {
    constexpr int q=3;
    DeepSeek4PagedCache cache;assert(create_deepseek4_paged_cache(backend,w,4,256,8,cache));
    auto ticket=ggml_backend_cuda_reserve_workspace(backend,q*w.n_vocab*sizeof(float),ggml_cuda_workspace_kind::HostGraphBuffer);
    auto output=PinnedGraphMetadata::create(adaptive.registry->owner_metadata_pool(),q*w.n_vocab*sizeof(float),std::move(ticket));
    int32_t tokens[q]{0,1,2},slots[q]{0,1,2},tables[6]{0,1,2,3,4,5};
    int64_t positions[q]{};uint8_t want[q]{1,1,1};
    std::vector<float> embeddings(q*w.n_embd);assert(w.embedder.embed(tokens,q,embeddings.data()));
    std::vector<float> gold;
    const int policies[][3]={{0,0,0},{1,1,1},{2,2,2},{0,1,2},{0,0,0}};
    for(const auto &policy:policies) {
        for(int slot=0;slot<q;++slot)reset_deepseek4_paged_slot(cache,slot);
        ds41_sample_row rows[q];size_t observed=0;
        for(int row=0;row<q;++row) {
            rows[row]={uint64_t(950+row),0,1,1,uint64_t(policy[row])};observed+=policy[row]==0;
        }
        std::vector<uint64_t> before(ggml_nelements(adaptive.journal)),after(before.size());
        ggml_backend_tensor_get(adaptive.journal,before.data(),0,before.size()*8);
        const auto steps=adaptive.registry->stats().steps;
        std::vector<float> unused;std::vector<int32_t> argmax;
        assert(deepseek4_paged_gathered_step(backend,0,w,cache,embeddings.data(),tokens,
            positions,slots,q,tables,2,false,want,unused,argmax,nullptr,nullptr,nullptr,
            reinterpret_cast<const uint64_t*>(rows),static_cast<float*>(output->data()),q*w.n_vocab));
        assert(adaptive.registry->stats().steps==steps+observed);
        ggml_backend_tensor_get(adaptive.journal,after.data(),0,after.size()*8);
        if(!observed)assert(before==after);
        const auto *data=static_cast<const float*>(output->data());
        if(gold.empty())gold.assign(data,data+q*w.n_vocab);
        else for(size_t i=0;i<gold.size();++i)
            assert(std::isfinite(data[i]) && std::abs(data[i]-gold[i])<=1e-5f+1e-4f*std::abs(gold[i]));
        auto *runtime=static_cast<Ds4PagedGatheredRuntime*>(cache.gathered_runtime);
        DeepSeek4FusedDecodeGraph *latest=nullptr;
        for(auto &graph:runtime->model.fused_verify_graph_cache.slots)
            if(graph.built()&&(!latest||graph.last_use>latest->last_use))latest=&graph;
        assert(latest);size_t profiled=0;
        for(int i=0;i<latest->sg.gf->n_nodes;++i) {
            auto *op=latest->sg.gf->nodes[i];
            profiled+=op->op==GGML_OP_DS41_ADAPTIVE_FFN &&
                ggml_get_op_params_i32(op,GGML_DS41_FFN_PROFILE_EXPERTS_PARAM)!=0;
        }
        assert(bool(profiled)==(observed!=q));
    }
    free_deepseek4_paged_cache(cache);
    std::puts("PASS gathered full/Fast1/Fast2/mixed graph-cache switching, compact fallback logits and isolated full cadence");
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
    const bool cohort_test=std::getenv("DS41_COHORT_GRAPH_TEST");
    const bool synthetic_seed=std::getenv("DS41_SYNTHETIC_SEED_TEST");
    const bool profile_test=std::getenv("DS41_GATHERED_PROFILE_TEST");
    if (!long_position&&!shared_decode&&!synthetic_seed&&!cohort_test&&!profile_test)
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
            (split||shared_decode||std::getenv("DS41_COHORT_REPLAY_TEST"))?size_t(256)<<20:0);
        if(profile_test)check_gathered_profiles(backend,weights,adaptive);
        else if(cohort_test)check_cohort_graph(backend,weights,adaptive);
        else if(synthetic_seed)check_synthetic_seed(backend,weights,adaptive);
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
