#include "prefill/paged_engine_fixture.h"
#include "prefill/random_draft_artifact.h"
#include <unistd.h>
#include "common/pinned_graph_metadata.h"
#include "prefill/adaptive_target_fixture.h"
#include "deepseek4/deepseek4_paged_prefix.h"
#include "deepseek4/adaptive_paged_policy.h"
#include "deepseek4/paged_target_feature_layout.h"
#include "prefill/paged_engram_split_fixture.h"
#include "ggml-cuda.h"
#include "ggml-cuda-eager-replay.h"
#include <algorithm>
#include <cmath>
#include <random>
#include <set>
#include <array>
#include <memory>
#include <stdexcept>
#include <vector>
#include <cassert>
#include <cstdio>
#include <map>
#include <tuple>
using namespace luce::common;
using Access = ds41_fixture::PagedEngineFixtureAccess;
namespace {
using Samples = std::map<std::pair<uint64_t, int>, std::vector<unsigned char>>;
struct Outcome {
    std::vector<int32_t> tokens;
    std::vector<float> features;
    std::vector<unsigned char> cache;
    Samples samples;
    uint64_t accepted = 0, proposed = 0;
    int position = 0;
};
struct Request {
    int label, slot;
    uint64_t id, hash, generation;
    std::vector<int32_t> prompt;
    int pending = -1, prefilled = 0, prompt_rows = 0, decode_steps = 0, limit = 7;
    bool active = true, prefilling = true, sampled = false;
    Outcome outcome;
    ServingProfile profile=ServingProfile::full;
};
std::vector<int32_t> prompt_for(int label, int count = 4) {
    std::vector<int32_t> tokens(size_t(count), 0);
    const int start = label == 1 ? 8 : 0;
    for (int i = 0; i < count; ++i) tokens[size_t(i)] = (start + i) % 64;
    return tokens;
}
uint64_t request_id(int label, const std::vector<int32_t> &prompt) {
    const unsigned slot = label == 1 ? 1 : 0;
    const uint64_t generation = label == 2 ? 2 : 1;
    for (uint64_t id = 1000 * uint64_t(label + 1); ; ++id)
        if (ds41_adaptive_request_hash(id, generation, slot, prompt) % 32 == 5) return id;
}
struct Domain {
    DeepSeek4Backend & backend;
    DeepSeek4Weights & weights;
    DeepSeek4PagedCache & cache;
    ds41_fixture::AdaptiveFixture & adaptive;
    ggml_backend_t gpu;
    std::unique_ptr<DeepSeek4SeqEngine> engine;
    std::vector<std::unique_ptr<Request>> requests;
    std::array<uint64_t, 4> generations{};
    PrefixStoreRef checkpoint{1, 3};
    bool checkpoint_saved = false;
    int sampling_top_k = 0;
    bool bulk = false, observed_bulk_round = false;
    int stream_count = 2;
    bool exercise_wide_verify = false;
    uint32_t verified_widths = 0;
    bool audit_cohort_stats = false;
    SeqEngine::ResourceWait last_resource_wait = SeqEngine::ResourceWait::none;
    size_t sampled_verify_rows = 0, greedy_verify_rows = 0, mixed_rounds = 0;
    Domain(DeepSeek4Backend & b, ds41_fixture::AdaptiveFixture & a, ggml_backend_t g, int top_k = 0, bool use_bulk = false, int stream_count = 2,int physical_blocks=8)
        : backend(b), weights(Access::weights(b)), cache(Access::cache(b)), adaptive(a), gpu(g),
          sampling_top_k(top_k), bulk(use_bulk), stream_count(stream_count) {
        assert(create_deepseek4_paged_cache(gpu, weights, stream_count, 512, physical_blocks, cache));
        engine = std::make_unique<DeepSeek4SeqEngine>(backend, *cache.pool, 512, 4);
        if (bulk) {
            checkpoint.tokens = 128;
            Access::bind_bulk_component(*engine, backend, adaptive.provider);
        }
    }
    ~Domain() {
        engine.reset();
        requests.clear();
        free_deepseek4_paged_cache(cache);
    }
    void prime_generation() {
        const auto admitted = engine->admit(90001, {1}, SamplerCfg{});
        assert(admitted.status == SeqEngine::AdmitResult::Status::admitted && admitted.slot == 0);
        ++generations[0];
        engine->retire(0);
    }
    void hold_prefilling_dummy() {
        const auto admitted = engine->admit(90002, {1}, SamplerCfg{});
        assert(admitted.status == SeqEngine::AdmitResult::Status::admitted && admitted.slot == 0);
        ++generations[0];
    }
    Request & add(int label, bool restore = false, bool capture = false, int limit = 7, int prompt_count = 0, const std::vector<int32_t> *custom_prompt = nullptr, int request_top_k = -1,
                  ServingProfile profile=ServingProfile::full) {
        auto request = std::make_unique<Request>();
        request->label = label;request->profile=profile;
        request->prompt = custom_prompt ? *custom_prompt :
            prompt_for(label, prompt_count ? prompt_count : (bulk ? 257 : 4));
        request->id = request_id(label, request->prompt);
        request->limit = limit;
        SamplerCfg sampler;
        sampler.top_k = request_top_k<0?sampling_top_k:request_top_k;
        sampler.temp = sampler.top_k ? .8f : 0.f;
        request->sampled = sampler.top_k != 0;
        sampler.seed = request->id;
        PrefixStorePlan prefix;
        if (restore) prefix.restore = checkpoint;
        if (capture) prefix.capture = {101, checkpoint};
        const auto admitted = engine->admit_request(request->id,request->prompt,sampler,profile,{},&prefix);
        if(admitted.status != SeqEngine::AdmitResult::Status::admitted)
            std::fprintf(stderr,"ADMISSION ERROR label=%d prompt=%zu status=%d error=%s\n",
                label,request->prompt.size(),int(admitted.status),admitted.error.c_str());
        assert(admitted.status == SeqEngine::AdmitResult::Status::admitted);
        assert(Access::serving_profile(*engine,admitted.slot)==profile);
        if (restore) assert(admitted.prefix_store.restored == checkpoint);
        request->slot = admitted.slot;
        request->generation = ++generations[size_t(request->slot)];
        request->hash = ds41_adaptive_request_hash(request->id, request->generation,
                                                   unsigned(request->slot), request->prompt);
        request->prefilled = restore ? checkpoint.tokens : 0;
        requests.push_back(std::move(request));
        return *requests.back();
    }
    PagedKvSequenceSnapshot sequence(const Request & request) const {
        PagedKvSequenceSnapshot result;
        assert(cache.pool->sequence({uint32_t(request.slot), request.generation}, result) == PagedKvStatus::Ok);
        return result;
    }
    std::vector<unsigned char> snapshot(const Request & request) const {
        std::vector<unsigned char> result(deepseek4_paged_prefix_state_bytes(cache));
        deepseek4_paged_prefix_save(cache, request.slot, result.data(), result.size());
        for (const auto & layer : cache.layers) {
            if (!layer.ratio) continue;
            for (auto * plane : {layer.comp_kv, layer.index_comp_kv}) {
                if (!plane) continue;
                const size_t bytes = size_t(128 / layer.ratio) * plane->nb[1];
                for (auto block : sequence(request).block_table) {
                    const size_t start = result.size(); result.resize(start + bytes);
                    ggml_backend_tensor_get(plane, result.data() + start, size_t(block) * bytes, bytes);
                }
            }
        }
        return result;
    }
    std::vector<uint64_t> journal() const {
        std::vector<uint64_t> result(2 * adaptive.stride);
        ggml_backend_tensor_get(adaptive.journal, result.data(), 0, result.size() * 8);
        return result;
    }
    void collect(const std::vector<uint64_t> & before) {
        const auto after = journal();
        for (int layer = 0; layer < 2; ++layer) {
            const auto * old = reinterpret_cast<const ds41_sample_tail *>(before.data() + size_t(layer) * adaptive.stride + 12);
            const auto * tail = reinterpret_cast<const ds41_sample_tail *>(after.data() + size_t(layer) * adaptive.stride + 12);
            for (const auto & record : tail->records) {
                if (record.sequence <= old->counter || record.sequence > tail->counter) continue;
                Request * owner = nullptr;
                for (auto & request : requests)
                    if (request->active && request->hash == record.request_hash) owner = request.get();
                assert(owner && record.position < sequence(*owner).kv_seq_len);
                assert(owner->profile==ServingProfile::full);
                if (record.position < owner->prompt.size()) continue;
                std::vector<unsigned char> bytes;
                auto append = [&](const auto & values) {
                    const auto * first = reinterpret_cast<const unsigned char *>(&values);
                    bytes.insert(bytes.end(), first, first + sizeof(values));
                };
                append(record.ids); append(record.routing); append(record.formats); append(record.values);
                owner->outcome.samples[{record.position, layer}] = std::move(bytes);
            }
        }
    }
    void retire(Request & request) {
        request.outcome.position = int(sequence(request).kv_seq_len);
        request.outcome.cache = snapshot(request);
        const auto tail = engine->target_feature_tail(request.slot);
        assert(tail.owner && tail.data && tail.rows && tail.columns);
        request.outcome.features.assign(tail.data, tail.data + tail.rows * tail.columns);
        engine->retire(request.slot);
        request.active = false;
        PagedKvSequenceSnapshot stale;
        assert(cache.pool->sequence({uint32_t(request.slot), request.generation}, stale) == PagedKvStatus::StaleHandle);
    }
    void advance(bool speculative, bool fallback) {
        SeqEngine::StepPlan plan;
        for (auto & ptr : requests) {
            auto & request = *ptr;
            if (!request.active) continue;
            if (request.prefilling) plan.prefills.push_back({request.slot, 1});
            else {
                const int requested_cap = exercise_wide_verify
                    ? std::array<int, 5>{5, 4, 3, 2, 1}[size_t(request.decode_steps) % 5]
                    : std::array<int, 3>{2, 1, 3}[size_t(request.decode_steps) % 3];
                const int cap = std::min(request.limit - int(request.outcome.tokens.size()), requested_cap);
                assert(cap > 0);
                const bool allow = speculative && (!fallback || request.decode_steps % 3 != 1);
                plan.decode.push_back({request.slot, request.pending, allow, cap});
            }
        }
        assert(engine->reserve_decode(plan));
        std::map<int,std::vector<unsigned char>> cache_before;
        std::map<int,std::vector<float>> features_before;
        std::map<int,std::mt19937_64> rng_before;
        if(weights.admitted_cohort_phase_handoff)for(const auto &ptr:requests)if(ptr->active&&!ptr->prefilling) {
            cache_before[ptr->slot]=snapshot(*ptr);
            const auto tail=engine->target_feature_tail(ptr->slot);
            features_before[ptr->slot]=std::vector<float>(tail.data,tail.data+tail.rows*tail.columns);
            rng_before[ptr->slot]=Access::decoder_rng(*engine,ptr->slot);
        }
        const auto before = journal();
        auto result = engine->step(plan);
        last_resource_wait = result.resource_wait;
        if (!result.ok()) std::fprintf(stderr, "ENGINE ERROR %s\n", result.error.c_str());
        assert(result.ok());
        if(weights.admitted_cohort_phase_handoff && Access::phase_prefill_live(*engine))
            assert(cache.gathered_runtime==nullptr);
        observed_bulk_round |= bulk && Access::bulk_round_live(*engine);
        const auto error = validate_step_result(plan, result, stream_count);
        if (!error.empty()) std::fprintf(stderr, "PROTOCOL ERROR %s\n", error.c_str());
        assert(error.empty());
        auto request_for = [&](int slot) -> Request & {
            for (auto & request : requests) if (request->active && request->slot == slot) return *request;
            throw std::logic_error("unexpected engine output slot");
        };
        for (const auto & output : result.prefills) {
            auto & request = request_for(output.slot);
            if (output.status == SeqEngine::PrefillOutput::Status::failed)
                std::fprintf(stderr, "PREFILL ERROR %s\n", output.error.c_str());
            assert(output.status != SeqEngine::PrefillOutput::Status::failed);
            ++request.prefilled;
            request.prompt_rows += output.tokens_advanced;
            if (output.prefix_store.status == PrefixStoreEvent::Status::saved) checkpoint_saved = true;
            if (output.status == SeqEngine::PrefillOutput::Status::completed) {
                request.prefilling = false;
                request.pending = output.token;
                request.outcome.tokens.push_back(output.token);
            }
        }
        size_t retained_rows=0,sampled_rows=0,greedy_rows=0;
        for (const auto & output : result.decode) {
            auto & request = request_for(output.slot);
            assert(!output.failed);
            if(output.deferred) {
                assert(weights.admitted_cohort_phase_handoff &&
                    (result.resource_wait != SeqEngine::ResourceWait::none ||
                     std::any_of(result.decode.begin(),result.decode.end(),[](const auto &out){return !out.deferred;}) ||
                     Access::phase_prefill_live(*engine) ||
                     Access::workspace_reclaim_pending(*engine) ||
                     (!Access::bulk_round_live(*engine) && adaptive.bank->snapshot().stager_generation)));
                assert(output.token<0 && output.committed_tokens.empty() && !output.spec_accepted && !output.spec_proposed);
                assert(sequence(request).kv_seq_len==request.prompt.size()+request.outcome.tokens.size()-1);
                assert(snapshot(request)==cache_before.at(output.slot));
                const auto tail=engine->target_feature_tail(output.slot);
                assert(std::vector<float>(tail.data,tail.data+tail.rows*tail.columns)==features_before.at(output.slot));
                assert(Access::decoder_rng(*engine,output.slot)==rng_before.at(output.slot));
                continue;
            }
            if(audit_cohort_stats){
                assert(output.spec_accepted<=output.spec_proposed);
                assert(output.committed_tokens.size()==output.spec_accepted);
                retained_rows+=output.committed_tokens.size()+1;
                (request.sampled?sampled_rows:greedy_rows)+=output.spec_proposed+1;
                for(auto token:output.committed_tokens)assert(token>=0&&token<weights.n_vocab);
                assert(output.token>=0&&output.token<weights.n_vocab);
            }
            const int cap = request.limit - int(request.outcome.tokens.size());
            assert(output.committed_tokens.size() + 1 <= size_t(cap));
            request.outcome.tokens.insert(request.outcome.tokens.end(), output.committed_tokens.begin(), output.committed_tokens.end());
            request.outcome.tokens.push_back(output.token);
            request.pending = output.token;
            request.outcome.accepted += output.spec_accepted;
            request.outcome.proposed += output.spec_proposed;
            // Each successful target_step increments offered by q-1 only
            // after its real target verify finishes. Observe actual verified
            // width, rather than assuming the requested output cap was used.
            if (exercise_wide_verify && output.spec_proposed) {
                assert(output.spec_proposed < 5);
                verified_widths |= uint32_t(1) << (output.spec_proposed + 1);
            }
            ++request.decode_steps;
            assert(sequence(request).kv_seq_len == request.prompt.size() + request.outcome.tokens.size() - 1);
        }
        if(audit_cohort_stats&&!result.decode.empty()&&result.prefills.empty()){
            const auto after=journal();
            for(size_t layer=0;layer<2;++layer)for(size_t expert=0;expert<6;++expert)
                assert(after[layer*adaptive.stride+expert]-before[layer*adaptive.stride+expert]==retained_rows);
            sampled_verify_rows+=sampled_rows;greedy_verify_rows+=greedy_rows;
            mixed_rounds+=sampled_rows&&greedy_rows;
        }
        collect(before);
        adaptive.probe_arena();
    }
};
// Exercise the production scheduler/prepare/verify/complete bridge with four
// tiny streams. Component admission is deliberately fixture-sized; this is
// lifecycle correctness, never a full-model memory or throughput claim.
void check_serving_profiles(DeepSeek4Backend &backend,ds41_fixture::AdaptiveFixture &adaptive,
                            ggml_backend_t gpu) {
    const bool previous=Access::set_profile_admission(backend,false);
    assert(!backend.supports_serving_profile(ServingProfile::fast_1bit));
    Access::set_profile_admission(backend,true);
    assert(backend.supports_serving_profile(ServingProfile::fast_1bit));
    assert(backend.supports_serving_profile(ServingProfile::fast_2bit));
    assert(!backend.supports_serving_profile(ServingProfile(3)));
    for(bool bulk:{false,true})for(bool mixed:{false,true}) {
        Domain domain(backend,adaptive,gpu,0,bulk,3,12);
        const auto before=adaptive.registry->stats().steps;
        const auto hints_before=adaptive.registry->fast_stats().hints;
        for(int i=0;i<3;++i)domain.add(i,false,false,7,0,nullptr,-1,
            mixed?ServingProfile(i):ServingProfile(1+i%2));
        bool live=true;int rounds=0;
        while(live) {
            domain.advance(true,true);live=false;
            for(auto &request:domain.requests) {
                if(request->active && request->outcome.tokens.size()==size_t(request->limit))domain.retire(*request);
                live|=request->active;
            }
            assert(++rounds<512);
        }
        if(!mixed)assert(adaptive.registry->stats().steps==before);
        assert(adaptive.registry->fast_stats().hints>hints_before);
        assert(adaptive.registry->fast_stats().failures==0);
        for(const auto &request:domain.requests)assert(request->outcome.tokens.size()==7);
        if(bulk)assert(domain.observed_bulk_round);
    }
    {
        Domain domain(backend,adaptive,gpu,0,true);
        const auto before=adaptive.registry->stats().steps;
        const auto hints_before=adaptive.registry->fast_stats().hints;
        auto finish=[&](Request &request) {
            for(int round=0;request.active;++round) {
                assert(round<512);domain.advance(true,true);
                if(request.outcome.tokens.size()==size_t(request.limit))domain.retire(request);
            }
        };
        auto &first=domain.add(0,false,true,7,0,nullptr,-1,ServingProfile::fast_2bit);
        finish(first);assert(domain.checkpoint_saved);
        auto &continued=domain.add(2,true,false,7,0,nullptr,-1,ServingProfile::fast_2bit);
        finish(continued);
        assert(adaptive.registry->stats().steps==before);
        assert(adaptive.registry->fast_stats().hints==hints_before);
    }
    Access::set_profile_admission(backend,previous);
    std::puts("PASS native profile admission, mixed/all-fast short and bulk prompts, speculative decode and full-observation isolation");
}

void check_joint_cohort(DeepSeek4Backend &backend,
                        ds41_fixture::AdaptiveFixture &adaptive, ggml_backend_t gpu,
                        bool reject) {
    auto &weights=Access::weights(backend);
    weights.admitted_cohort_rows=12;
    weights.admitted_cohort_min_context=4;
    weights.admitted_cohort_context=10; // force live sessions across the AR fallback boundary
    Domain domain(backend,adaptive,gpu,0,false,4);
    std::array<Request *,4> requests{};
    for (int i=0;i<4;++i) requests[i]=&domain.add(i,false,false,12+i);
    int rounds=0;
    while (true) {
        domain.advance(true,true); // interleave q1 authority and widths2/3
        bool live=false;
        for (auto *request:requests) {
            if (request->active && request->outcome.tokens.size()==size_t(request->limit))
                domain.retire(*request);
            live|=request->active;
        }
        if (!live) break;
        assert(++rounds<64);
    }
    uint64_t accepted=0,proposed=0;
    for (auto *request:requests) {
        assert(request->outcome.tokens.size()==size_t(request->limit));
        assert(request->outcome.position==int(request->prompt.size())+request->limit-1);
        accepted+=request->outcome.accepted;proposed+=request->outcome.proposed;
    }
    assert(proposed>0);
    assert(reject?accepted==0:accepted>0);
    const void *scratch=Access::cohort_scratch_identity(*domain.engine);
    assert(scratch);
    // All streams were retired. Cached graphs still refer to the admitted
    // buffer bank, so a second request wave must reuse its exact owner.
    auto &again=domain.add(0,false,false,6);
    while (again.outcome.tokens.size()<size_t(again.limit)) domain.advance(true,false);
    assert(Access::cohort_scratch_identity(*domain.engine)==scratch);
    domain.retire(again);
    weights.admitted_cohort_rows=0;
    weights.admitted_cohort_min_context=0;
    weights.admitted_cohort_context=0;
    std::fprintf(stderr,"PASS production joint cohort four streams mixed widths/authority/drain/context fallback reject%d accepted%llu proposed%llu\n",
        reject,(unsigned long long)accepted,(unsigned long long)proposed);
}
void check_cache_pressure_restore(DeepSeek4Backend &backend,
        ds41_fixture::AdaptiveFixture &adaptive,ggml_backend_t gpu) {
    auto &w=Access::weights(backend);w.admitted_cohort_rows=12;
    w.admitted_cohort_min_context=4;w.admitted_cohort_context=510;
    Domain domain(backend,adaptive,gpu,0,false,4,16);
    const auto layout=paged_target_feature_layout(Access::feature_capture_plan(*domain.engine),w.n_layer,w.n_embd,w.n_hc,w.n_swa);
    w.admitted_paged_feature_headroom=layout.window_bytes*4;
    std::array<Request*,4> cold{};std::array<PrefixStoreRef,8> checkpoints{};
    std::array<std::vector<int32_t>,4> prompts;
    std::array<std::vector<unsigned char>,4> checkpoint_state;
    std::array<std::vector<float>,4> checkpoint_features;
    for(int slot=0;slot<4;++slot){
        checkpoints[slot]={uint64_t(slot+1),128};domain.checkpoint=checkpoints[slot];
        cold[slot]=&domain.add(slot,false,true,30+slot,129);prompts[slot]=cold[slot]->prompt;
    }
    int rounds=0;
    for(;;){
        domain.advance(true,false);bool live=false;
        for(int slot=0;slot<4;++slot){auto &request=*cold[slot];
            if(request.active&&domain.sequence(request).kv_seq_len==128){
                checkpoint_state[slot]=domain.snapshot(request);
                const auto tail=domain.engine->target_feature_tail(request.slot);
                checkpoint_features[slot].assign(tail.data,tail.data+tail.rows*tail.columns);
            }
            if(request.active&&request.outcome.tokens.size()==size_t(request.limit)){
                auto delivered=request.prompt;delivered.insert(delivered.end(),request.outcome.tokens.begin(),request.outcome.tokens.end());
                const int consumed=domain.engine->completion_prefix_tokens(request.slot,delivered);assert(consumed>128);
                checkpoints[4+slot]={uint64_t(5+slot),consumed};
                const auto saved=domain.engine->capture_completion_prefix(request.slot,{uint64_t(202+slot),checkpoints[4+slot]});
                assert(saved.status==PrefixStoreEvent::Status::saved);domain.retire(request);
            }
            live|=request.active;
        }
        auto state=adaptive.bank->snapshot();assert(state.used<=state.capacity&&state.physical<=state.used);
        if(!live)break;assert(++rounds<220);
    }
    assert(Access::prefix_count(*domain.engine)==8);
    const auto before=adaptive.bank->snapshot();
    std::array<Request*,4> restored{};
    for(int slot=0;slot<4;++slot){domain.checkpoint=checkpoints[slot];
        restored[slot]=&domain.add(slot,true,false,15+slot,0,&prompts[slot]);
        assert(domain.sequence(*restored[slot]).kv_seq_len==128);
        assert(!checkpoint_state[slot].empty()&&domain.snapshot(*restored[slot])==checkpoint_state[slot]);
        const auto restored_tail=domain.engine->target_feature_tail(restored[slot]->slot);
        assert(std::vector<float>(restored_tail.data,restored_tail.data+restored_tail.rows*restored_tail.columns)==checkpoint_features[slot]);
        const auto tail=domain.engine->target_feature_tail(restored[slot]->slot);
        assert(tail.owner&&tail.rows==128&&tail.columns==layout.columns);
    }
    assert(Access::prefix_count(*domain.engine)==8);
    size_t executed=0;
    for(;;){domain.advance(true,true);bool live=false;
        for(auto *request:restored){if(request->active&&request->outcome.tokens.size()==size_t(request->limit))domain.retire(*request);live|=request->active;}
        const auto state=adaptive.bank->snapshot();assert(state.used<=state.capacity&&state.physical<=state.used&&!state.poisoned);
        if(!live)break;assert(++executed<64);
    }
    for(auto *request:restored){assert(request->outcome.tokens.size()==size_t(request->limit));
        assert(request->outcome.position==int(request->prompt.size())+request->limit-1);
        for(float value:request->outcome.features)assert(std::isfinite(value));}
    assert(Access::prefix_count(*domain.engine)==8);
    const auto after=adaptive.bank->snapshot();ggml_cuda_eager_replay_stats replay{};
    assert(ggml_backend_cuda_eager_replay_get_stats(gpu,&replay));
    // Backend-owned replay is tested separately with an admitted FFN graph.
    // Synthetic draft context projections are outside its arena proof.
    assert(std::strcmp(replay.last_fallback,"signature_admission"));
    assert(replay.signature_capacity_current<=size_t(8)<<20);
    std::fprintf(stderr,"PASS cache pressure eight_prefix_owners four_restores window_bytes=%zu watermark=%llu cold_rounds=%d restore_rounds=%zu used=%zu->%zu peak=%zu cap=%zu captures=%llu replays=%llu fallbacks=%llu signature_capacity=%llu\n",
        layout.window_bytes,(unsigned long long)w.admitted_paged_feature_headroom,rounds,executed,before.used,after.used,after.peak,after.capacity,
        (unsigned long long)replay.captures,(unsigned long long)replay.replays,(unsigned long long)replay.fallbacks,(unsigned long long)replay.signature_capacity_current);
    for(auto checkpoint:checkpoints)domain.engine->discard_prefix_store(checkpoint);
    w.admitted_paged_feature_headroom=0;w.admitted_cohort_rows=0;w.admitted_cohort_min_context=0;w.admitted_cohort_context=0;
}
void check_sampled_cohort(DeepSeek4Backend &backend,
                          ds41_fixture::AdaptiveFixture &adaptive,ggml_backend_t gpu) {
    auto &weights=Access::weights(backend);
    weights.admitted_cohort_rows=12;weights.admitted_cohort_min_context=4;weights.admitted_cohort_context=64;
    // The baseline lifecycle fixture zeros its head. Restore valid random Q8_0
    // blocks here so sampling is driven by nonzero logits, not an all-zero tie.
    assert(weights.output->type==GGML_TYPE_Q8_0);
    std::mt19937 random(7741);std::vector<unsigned char> head(ggml_nbytes(weights.output));
    for(auto &byte:head)byte=static_cast<unsigned char>(random());
    const auto scale=ggml_fp32_to_fp16(.0002f);
    for(size_t offset=0;offset<head.size();offset+=ggml_type_size(weights.output->type))std::memcpy(head.data()+offset,&scale,2);
    ggml_backend_tensor_set(weights.output,head.data(),0,head.size());
    {
        Domain domain(backend,adaptive,gpu,0,false,4);domain.audit_cohort_stats=true;
        std::array<Request*,4> requests{};
        for(int i=0;i<4;++i)requests[i]=&domain.add(i,false,false,12+i,0,nullptr,i==1?8:0);
        size_t rounds=0;
        while(true){
            domain.advance(true,true);
            bool live=false;
            for(auto *request:requests){
                if(request->active&&request->outcome.tokens.size()==size_t(request->limit))domain.retire(*request);
                live|=request->active;
            }
            if(!live)break;assert(++rounds<64);
        }
        assert(domain.mixed_rounds>0&&domain.sampled_verify_rows>0&&domain.greedy_verify_rows>0);
        std::set<int32_t> sampled_tokens;
        uint64_t accepted=0,proposed=0;
        for(auto *request:requests){
            assert(request->outcome.tokens.size()==size_t(request->limit));
            assert(request->outcome.position==int(request->prompt.size())+request->limit-1);
            assert(request->outcome.accepted<=request->outcome.proposed);
            assert(std::all_of(request->outcome.features.begin(),request->outcome.features.end(),[](float x){return std::isfinite(x);}));
            if(request->sampled)sampled_tokens.insert(request->outcome.tokens.begin(),request->outcome.tokens.end());
            accepted+=request->outcome.accepted;proposed+=request->outcome.proposed;
        }
        assert(sampled_tokens.size()>1&&proposed>0);
        std::fprintf(stderr,"PASS mixed sampled/greedy cohort random_nonzero_head mixed_rounds=%zu sampled_rows=%zu greedy_rows=%zu accepted=%llu proposed=%llu sampled_distinct=%zu exact_retained_journal=1\n",
            domain.mixed_rounds,domain.sampled_verify_rows,domain.greedy_verify_rows,(unsigned long long)accepted,(unsigned long long)proposed,sampled_tokens.size());
    }
    std::fill(head.begin(),head.end(),0);ggml_backend_tensor_set(weights.output,head.data(),0,head.size());
    weights.admitted_cohort_rows=0;weights.admitted_cohort_min_context=0;weights.admitted_cohort_context=0;
}
void check_completion_reuse(DeepSeek4Backend &backend,
                            ds41_fixture::AdaptiveFixture &adaptive, ggml_backend_t gpu) {
    Domain domain(backend, adaptive, gpu, 0);
    auto &first = domain.add(0, false, false, 8);
    while (first.outcome.tokens.size() < 8) domain.advance(true, false);
    auto delivered = first.prompt;
    delivered.insert(delivered.end(), first.outcome.tokens.begin(), first.outcome.tokens.end());
    const int consumed = domain.engine->completion_prefix_tokens(first.slot, delivered);
    assert(consumed == int(delivered.size()) - 1); // pending bonus is not in KV
    auto stopped = delivered;
    stopped.resize(size_t(consumed - 1));
    assert(domain.engine->completion_prefix_tokens(first.slot, stopped) == 0);
    auto replaced = delivered;
    replaced[size_t(consumed - 1)] ^= 1;
    assert(domain.engine->completion_prefix_tokens(first.slot, replaced) == 0);
    domain.checkpoint = {3, consumed};
    const auto event = domain.engine->capture_completion_prefix(
        first.slot, {202, domain.checkpoint});
    assert(event.status == PrefixStoreEvent::Status::saved);
    const auto before = domain.snapshot(first);
    domain.retire(first);
    // A cancelled/retired slot cannot publish its previous generation.
    assert(domain.engine->completion_prefix_tokens(first.slot, delivered) == 0);
    delivered.push_back(33);
    delivered.push_back(34);
    auto &next = domain.add(2, true, false, 4, 0, &delivered);
    assert(domain.sequence(next).kv_seq_len == uint32_t(consumed));
    assert(domain.snapshot(next) == before);
    assert(next.prefilled == consumed);
    while (next.outcome.tokens.size() < 4) domain.advance(true, false);
    domain.retire(next);
    {
        Domain cold(backend, adaptive, gpu, 0);
        auto &reference = cold.add(0, false, false, 4, 0, &delivered);
        while (reference.outcome.tokens.size() < 4) cold.advance(false, false);
        cold.retire(reference);
        assert(reference.outcome.tokens == next.outcome.tokens);
        assert(reference.outcome.position == next.outcome.position);
        assert(reference.outcome.features == next.outcome.features);
        assert(reference.outcome.cache == next.outcome.cache);
    }
    domain.engine->discard_prefix_store(domain.checkpoint);
    std::fprintf(stderr, "PASS completion consumed-KV reuse; pending excluded; stop/replacement/cancel rejected; continuation q1 exact\n");
}
void compare(const Outcome & expected, const Outcome & actual) {
    assert(expected.tokens == actual.tokens && expected.position == actual.position);
    assert(expected.features == actual.features && expected.cache == actual.cache);
    assert(expected.samples == actual.samples);
}
Outcome reference(DeepSeek4Backend & backend, ds41_fixture::AdaptiveFixture & adaptive,
                  ggml_backend_t gpu, int label, int limit, int sampling_top_k, bool bulk = false) {
    Domain domain(backend, adaptive, gpu, sampling_top_k, bulk);
    if (label == 1) domain.hold_prefilling_dummy();
    if (label == 2) {
        if (bulk) {
            auto & seed = domain.add(0, false, true);
            while (seed.prefilling) domain.advance(false, false);
            assert(domain.checkpoint_saved);
            domain.retire(seed);
        } else domain.prime_generation();
    }
    auto & request = domain.add(label, bulk && label == 2, label == 0, limit);
    int iterations = 0;
    while (request.outcome.tokens.size() < size_t(limit)) {
        domain.advance(false, false);
        assert(++iterations < (bulk ? 300 : std::max(32, limit + 8)));
    }
    domain.retire(request);
    return request.outcome;
}
void check_request_workspace_isolation(DeepSeek4Backend &backend, ds41_fixture::AdaptiveFixture &adaptive,
                                       ggml_backend_t gpu) {
    Domain domain(backend,adaptive,gpu,0,true,4,16);
    auto &blocked_decoder=domain.add(0,false,false,100,385);
    auto &ready_decoder=domain.add(1,false,false,100,129);
    int turns=0;
    while(blocked_decoder.prefilling || ready_decoder.prefilling) {
        domain.advance(false,false);
        assert(++turns<500);
    }
    auto &blocked_prompt=domain.add(2,false,false,100,449);
    auto &short_prompt=domain.add(3,false,false,100,4);
    const auto blocked_tokens=blocked_decoder.outcome.tokens.size();
    const auto ready_tokens=ready_decoder.outcome.tokens.size();
    const auto controls_before=Access::workspace_control_attempts(*domain.engine);
    Access::force_workspace_shortfall(backend,true,adaptive.provider,256);
    for(int turn=0;turn<80 && (short_prompt.prefilling || ready_decoder.outcome.tokens.size()==ready_tokens);++turn)
        domain.advance(false,false);
    assert(blocked_decoder.outcome.tokens.size()==blocked_tokens);
    assert(ready_decoder.outcome.tokens.size()>ready_tokens);
    assert(blocked_prompt.prefilling && !short_prompt.prefilling);
    assert(Access::workspace_control_attempts(*domain.engine)>controls_before);
    // Domain checks every deferred row's canonical KV, target features and RNG.
    Access::force_workspace_shortfall(backend,false);
    domain.engine->retire(short_prompt.slot);
    short_prompt.active=false;
    Access::force_workspace_shortfall(backend,true,adaptive.provider,128);
    const auto before=ready_decoder.outcome.tokens.size();
    for(int turn=0;turn<3;++turn) {
        domain.advance(false,false);
        assert(domain.last_resource_wait==SeqEngine::ResourceWait::memory_capacity);
    }
    assert(ready_decoder.outcome.tokens.size()==before);
    // A newly committed profile makes the blocked rows ready. Full-model
    // admission/abort transactions have separate backend state tests; this
    // component fixture resumes real GPU execution after profile publication.
    Access::publish_committed_workspace_history(backend,512);
    const auto peer_before=ready_decoder.outcome.tokens.size();
    for(int turn=0;turn<60 && (blocked_decoder.outcome.tokens.size()==blocked_tokens ||
                              blocked_prompt.prompt_rows==0);++turn)
        domain.advance(false,false);
    assert(Access::workspace_history(backend)>=449);
    assert(blocked_decoder.outcome.tokens.size()>blocked_tokens);
    assert(blocked_prompt.prompt_rows>0);
    assert(ready_decoder.outcome.tokens.size()>peer_before);
    for(auto &request:domain.requests) if(request->active) {
        domain.engine->retire(request->slot);
        request->active=false;
    }
    Access::clear_committed_workspace_history(backend);
    std::puts("PASS ready peers and bounded growth control beside blocked rows; committed profile resumes GPU work; capacity waits preserve KV and RNG");
}

// Decode growth must remain visible at the same admission boundary as bulk
// growth, including when owner retirement becomes observable after step selection.
void check_decoder_growth_before_bulk_admission(DeepSeek4Backend &backend,
        ds41_fixture::AdaptiveFixture &adaptive, ggml_backend_t gpu) {
    Domain domain(backend,adaptive,gpu,0,true,3,16);
    auto &decoder=domain.add(0,false,false,100,129);
    Access::seed_blocked_decoder(*domain.engine,decoder.slot,129);
    auto &peer=domain.add(1,false,false,100,65);
    auto metadata=adaptive.registry->owner_metadata_pool();
    auto bank=MandatoryWorkspaceBank::create_pinned(metadata,size_t(2)<<20);
    auto provider=std::make_shared<MandatoryWorkspaceCudaProvider>(bank,size_t(1)<<20,metadata);
    Access::force_workspace_shortfall(backend,true,provider,128);
    Access::make_workspace_control_due(*domain.engine);
    const auto controls=Access::workspace_control_attempts(*domain.engine);
    // Invoke the production final admission boundary directly: an earlier
    // outer-plan check cannot substitute for this check after owner retirement.
    for(int i=0;i<40 && Access::workspace_control_attempts(*domain.engine)==controls;++i) {
        Access::advance_bulk(*domain.engine);
        if(Access::workspace_control_attempts(*domain.engine)==controls)
            assert(!Access::bulk_round_live(*domain.engine));
    }
    assert(Access::workspace_control_attempts(*domain.engine)>controls);
    assert(Access::workspace_growth_owner(*domain.engine)==decoder.slot);
    for(auto &request:domain.requests)if(request->active) {
        domain.engine->retire(request->slot);request->active=false;
    }
    Access::force_workspace_shortfall(backend,false);
    std::puts("PASS due decoder growth is arbitrated before fresh bulk ownership");
}

void check_bulk_growth_beside_fitting_prefills(DeepSeek4Backend &backend,
        ds41_fixture::AdaptiveFixture &adaptive, ggml_backend_t gpu, bool cohort_probe = false,
        bool failure_probe = false) {
    Domain domain(backend,adaptive,gpu,0,true,3,16);
    Access::service_quantum(*domain.engine,64);
    auto &long_request=domain.add(0,false,false,100,449);
    int turns=0;
    while(long_request.prompt_rows<256 || Access::bulk_round_live(*domain.engine)) {
        domain.advance(false,false);
        assert(++turns<200);
    }
    assert(long_request.prompt_rows==256);
    auto &peer_a=domain.add(1,false,false,100,257);
    auto &peer_b=domain.add(2,false,false,100,257);
    // Control admission is a separate component here: the tiny target cannot
    // qualify the full-model platform receipt. Its control-only bank never
    // admits physical growth, while GPU allocations retain the independently
    // audited fixture bank. Full-bank publication is tested by backend tests.
    const auto metadata=adaptive.registry->owner_metadata_pool();
    auto control_bank=MandatoryWorkspaceBank::create_pinned(metadata,size_t(2)<<20);
    auto control_provider=std::make_shared<MandatoryWorkspaceCudaProvider>(
        control_bank,size_t(1)<<20,metadata);
    Access::force_workspace_shortfall(backend,true,failure_probe ? adaptive.provider : control_provider,256);
    const auto controls=Access::workspace_control_attempts(*domain.engine);
    // A due opportunity must discover the blocked quantum even when a
    // fitting bulk peer appears first in round-robin order.
    Access::make_workspace_control_due(*domain.engine);
    if(failure_probe) {
        // Deliberately use the same bank: this tiny target cannot retain the
        // full-model scoped receipt after control qualification. The ordinary
        // mandatory guard therefore fails fitting bulk admission in this turn.
        SeqEngine::StepPlan plan;
        for(auto &request:domain.requests)plan.prefills.push_back({request->slot,1});
        assert(domain.engine->reserve_decode(plan));
        SeqEngine::StepResult result;
        for(int i=0;i<40 && Access::workspace_control_attempts(*domain.engine)==controls;++i) {
            result=domain.engine->step(plan);
            assert(result.ok());
        }
        assert(Access::workspace_control_attempts(*domain.engine)>controls);
        assert(std::any_of(result.prefills.begin(),result.prefills.end(),[](const auto &output) {
            return output.status==SeqEngine::PrefillOutput::Status::failed && output.tokens_advanced==0;
        }));
        assert(result.resource_wait==SeqEngine::ResourceWait::none);
        assert(validate_step_result(plan,result,domain.stream_count).empty());
        for(auto &request:domain.requests)if(request->active) {
            domain.engine->retire(request->slot);request->active=false;
        }
        Access::force_workspace_shortfall(backend,false);
        std::puts("PASS fitting bulk admission failure after growth wait emits a consumable failure without resource wait");
        return;
    }
    if(cohort_probe) {
        auto &weights=Access::weights(backend);
        weights.admitted_prefill_cohort_members=4;
        weights.admitted_prefill_cohort_history=131072;
        weights.admitted_prefill_cohort_member_rows=512;
        const auto peer_a_before=domain.sequence(peer_a);
        const auto peer_b_before=domain.sequence(peer_b);
        bool observed=false;
        Access::probe_cohort_admission(*domain.engine,backend,adaptive.provider,[&] {
            assert(Access::workspace_control_attempts(*domain.engine)>controls);
            observed=true;
            throw std::runtime_error("cohort arbitration probe complete");
        });
        for(int i=0;i<40 && !observed;++i)Access::advance_bulk(*domain.engine);
        assert(observed && long_request.prompt_rows==256);
        const auto peer_a_after=domain.sequence(peer_a);
        const auto peer_b_after=domain.sequence(peer_b);
        assert(peer_a_after.kv_seq_len==peer_a_before.kv_seq_len &&
               peer_a_after.block_table==peer_a_before.block_table);
        assert(peer_b_after.kv_seq_len==peer_b_before.kv_seq_len &&
               peer_b_after.block_table==peer_b_before.block_table);
        for(auto &request:domain.requests)if(request->active) {
            domain.engine->retire(request->slot);request->active=false;
        }
        weights.admitted_prefill_cohort_members=0;
        weights.admitted_prefill_cohort_history=0;
        weights.admitted_prefill_cohort_member_rows=0;
        Access::force_workspace_shortfall(backend,false);
        std::puts("PASS due growth control precedes real fresh cohort ownership callback without changing fitting peer KV");
        return;
    }
    while(Access::workspace_control_attempts(*domain.engine)==controls) {
        domain.advance(false,false);
        assert(++turns<240);
        assert(peer_a.prefilling && peer_b.prefilling);
        // Prefilling also covers the final gathered token: checking that flag
        // alone lets the old scheduler serve every fitting bulk quantum first.
        assert(peer_a.prompt_rows<256 && peer_b.prompt_rows<256);
    }
    assert(Access::workspace_growth_owner(*domain.engine)==long_request.slot);
    assert(long_request.prompt_rows==256);
    for(int i=0;i<20 && peer_a.prompt_rows+peer_b.prompt_rows==0;++i)
        domain.advance(false,false);
    assert(peer_a.prompt_rows+peer_b.prompt_rows>0);
    assert(long_request.prompt_rows==256);
    // Capacity waits preserve peers; publishing a sufficient committed
    // profile then resumes the blocked request through the production path.
    Access::publish_committed_workspace_history(backend,512);
    for(int i=0;i<80 && long_request.prompt_rows==256;++i)
        domain.advance(false,false);
    assert(long_request.prompt_rows>256);
    for(auto &request:domain.requests)if(request->active) {
        domain.engine->retire(request->slot);request->active=false;
    }
    Access::clear_committed_workspace_history(backend);
    std::puts("PASS blocked bulk growth receives due control beside fitting bulk peers; capacity waits retain peer progress and committed profile resumes long prompt");
}

void check_workspace_owner_cancellation(DeepSeek4Backend &backend, ds41_fixture::AdaptiveFixture &adaptive,
                                        ggml_backend_t gpu) {
    Domain domain(backend,adaptive,gpu,0,true,3,12);
    auto &decoder=domain.add(0,false,false,100,129);
    int turns=0;
    while(decoder.prefilling) {domain.advance(false,false);assert(++turns<300);}
    auto &cancelled=domain.add(1,false,false,100,449);
    Access::force_workspace_shortfall(backend,true,adaptive.provider,256);
    Access::make_workspace_control_due(*domain.engine);
    domain.advance(false,false);
    assert(Access::workspace_growth_owner(*domain.engine)==cancelled.slot);
    const auto peer_before=decoder.outcome.tokens.size();
    const int reused_slot=cancelled.slot;
    domain.engine->retire(cancelled.slot);
    cancelled.active=false;
    assert(Access::workspace_growth_owner(*domain.engine)==-1);
    assert(!Access::workspace_abort_pending(*domain.engine));
    Access::force_workspace_shortfall(backend,false);
    auto &short_request=domain.add(2,false,false,100,4);
    assert(short_request.slot==reused_slot); // New generation must not inherit cancellation.
    for(int turn=0;turn<30 && (short_request.prefilling || decoder.outcome.tokens.size()==peer_before);++turn)
        domain.advance(false,false);
    assert(!short_request.prefilling && decoder.outcome.tokens.size()>peer_before);
    for(auto &request:domain.requests) if(request->active) {
        domain.engine->retire(request->slot);request->active=false;
    }
    std::puts("PASS cancelling workspace producer releases growth ownership; reused slot and independent decoder advance");
}

void check_prefill_fairness(DeepSeek4Backend &backend, ds41_fixture::AdaptiveFixture &adaptive,
                            ggml_backend_t gpu, int short_prompt) {
    const auto gold=reference(backend,adaptive,gpu,0,7,0,true);
    Domain domain(backend,adaptive,gpu,0,true);
    Access::service_quantum(*domain.engine,64);
    auto &long_request=domain.add(0,false,true);
    domain.advance(false,false); // Long prompt already owns the stager.
    assert(long_request.prefilling && Access::bulk_round_live(*domain.engine));
    auto &short_request=domain.add(1,false,false,7,short_prompt);
    int iterations=0;
    while(short_request.prefilling) {
        domain.advance(false,false);
        assert(++iterations<200);
    }
    assert(long_request.prefilling); // Cannot wait for the whole long prompt.
    while(long_request.prefilling || long_request.outcome.tokens.size()<7 ||
          short_request.outcome.tokens.size()<7) {
        if(short_request.active && short_request.outcome.tokens.size()==7)domain.retire(short_request);
        if(long_request.active && long_request.outcome.tokens.size()==7)domain.retire(long_request);
        if(!long_request.active && !short_request.active)break;
        domain.advance(false,false);
        assert(++iterations<400);
    }
    if(long_request.active)domain.retire(long_request);
    if(short_request.active)domain.retire(short_request);
    assert(long_request.outcome.tokens==gold.tokens);
    assert(long_request.outcome.features==gold.features);
    assert(long_request.outcome.cache==gold.cache);
    assert(adaptive.bank->snapshot().stager_generation==0);
    domain.engine->discard_prefix_store(domain.checkpoint);
    puts("PASS late short prefill completes before long prompt; resumed tokens/features/KV match unsliced reference");
}
void check(DeepSeek4Backend & backend, ds41_fixture::AdaptiveFixture & adaptive,
           ggml_backend_t gpu, bool reject, bool fallback, bool cancel, int sampling_top_k = 0, bool bulk = false) {
    // A one-token sampled distribution has an exact q1 stream oracle despite
    // different speculative RNG consumption. Nondegenerate sampling below is
    // a lifecycle/ownership smoke, not an exact stochastic-stream claim.
    const bool exact_reference = sampling_top_k <= 1;
    Outcome ref_a, ref_b, ref_c;
    if (exact_reference) {
        ref_a = reference(backend, adaptive, gpu, 0, cancel ? 3 : 7, sampling_top_k, bulk);
        ref_b = reference(backend, adaptive, gpu, 1, 7, sampling_top_k, bulk);
        ref_c = reference(backend, adaptive, gpu, 2, 7, sampling_top_k, bulk);
    }
    Domain domain(backend, adaptive, gpu, sampling_top_k, bulk);
    auto & a = domain.add(0, false, true, cancel ? 3 : 7);
    if(Access::weights(backend).admitted_cohort_phase_handoff) {
        int warm=0;
        while(a.prefilling) {domain.advance(true,false);assert(++warm<300);}
        assert(Access::cache(backend).gathered_runtime!=nullptr);
    }
    auto & b = domain.add(1);
    if (Access::weights(backend).admitted_cohort_phase_handoff && !cancel) {
        // Reproduce a pending prefill whose physical admission is not ready.
        // Polling it must not retire/rebuild the live decoder's GPU phase.
        auto blocked = adaptive.bank->try_begin_stager();
        assert(blocked);
        const auto phases = Access::phase_counts(*domain.engine);
        const auto tokens = a.outcome.tokens.size();
        domain.advance(true, fallback);
        domain.advance(true, fallback);
        const auto after = Access::phase_counts(*domain.engine);
        assert(after[0] == phases[0] && after[1] == phases[1]);
        assert(a.outcome.tokens.size() > tokens && b.prefilling);
        assert(Access::cache(backend).gathered_runtime != nullptr);
        blocked = {};
        std::fprintf(stderr,"PASS blocked prefill admission preserves warm decoder phase and progress\n");
        const auto before_pressure=a.outcome.tokens.size();
        Access::force_workspace_shortfall(backend,true,adaptive.provider);
        domain.advance(true,fallback);
        assert(domain.engine->consume_prefix_reclaim_request());
        assert(!domain.engine->consume_prefix_reclaim_request());
        assert(a.outcome.tokens.size()==before_pressure && b.prefilling);
        Access::force_workspace_shortfall(backend,false);
        std::fprintf(stderr,"PASS actual workspace shortfall emits one consumable scheduler reclaim signal without mutating decoder\n");
    }
    Request * c = nullptr;
    int iterations = 0;
    while (true) {
        domain.advance(true, fallback);
        if (a.active && a.outcome.tokens.size() == size_t(a.limit)) {
            assert(domain.checkpoint_saved);
            const bool b_was_active = b.active;
            const auto other = b_was_active ? domain.snapshot(b) : std::vector<unsigned char>{};
            domain.retire(a); // Cancellation/retirement uses the real engine API.
            c = &domain.add(2, true);
            assert(c->slot == a.slot && c->generation != a.generation);
            if (b_was_active) assert(domain.snapshot(b) == other);
        }
        for (auto * request : {&b, c})
            if (request && request->active && request->outcome.tokens.size() == size_t(request->limit))
                domain.retire(*request);
        if (c && !a.active && !b.active && !c->active) break;
        assert(++iterations < (bulk ? 600 : 64));
    }
    if (exact_reference) {
        compare(ref_a, a.outcome); compare(ref_b, b.outcome); compare(ref_c, c->outcome);
    }
    for (const auto * request : {&a, &b, c}) {
        assert(request->outcome.tokens.size() == size_t(request->limit));
        for (const auto token : request->outcome.tokens)
            assert(token >= 0 && token < domain.weights.n_vocab);
        assert(request->outcome.position == int(request->prompt.size() + request->outcome.tokens.size() - 1));
    }
    assert(!a.outcome.samples.empty() && !b.outcome.samples.empty() && !c->outcome.samples.empty());
    assert(a.hash != b.hash && a.hash != c->hash);
    if (!sampling_top_k) assert(reject ? b.outcome.accepted == 0 : b.outcome.accepted > 0);
    assert(b.outcome.proposed && c->outcome.proposed);
    if (bulk) {
        assert(domain.observed_bulk_round);
        assert(adaptive.bank->snapshot().stager_generation == 0);
        assert(!Access::bulk_round_live(*domain.engine));
        if(Access::weights(backend).admitted_cohort_phase_handoff) {
            const auto phases=Access::phase_counts(*domain.engine);
            assert(phases[0]>0 && phases[1]>0 && phases[2]>0);
            assert(!Access::phase_prefill_live(*domain.engine));
            std::fprintf(stderr,"PASS exclusive physical prefill/decode handoffs=%llu/%llu deferred_rows=%llu outputs/cache/features exact\n",
                (unsigned long long)phases[0],(unsigned long long)phases[1],(unsigned long long)phases[2]);
        }
    }
    domain.engine->discard_prefix_store(domain.checkpoint);
    std::fprintf(stderr,
        "PASS actual paged SeqEngine reject%d fallback%d cancelA%d topk%d componentbulk%d reusedslot/prefix tokens%zu/%zu/%zu "
        "samples%zu/%zu/%zu %s\n", reject, fallback, cancel, sampling_top_k, bulk,
        a.outcome.tokens.size(), b.outcome.tokens.size(), c->outcome.tokens.size(),
        a.outcome.samples.size(), b.outcome.samples.size(), c->outcome.samples.size(),
        exact_reference ? "q1reference cache/features/samples exact" : "nondegenerate sampled lifecycle smoke");
}
// Synchronous calls execute on the same owner thread as actual request steps.
// No HTTP control route or test-only production switch is involved.
void check_draft_reload(DeepSeek4Backend &backend,
                        ds41_fixture::AdaptiveFixture &adaptive, ggml_backend_t gpu) {
    const auto path = std::filesystem::temp_directory_path() /
        ("ds41-lifecycle-draft-" + std::to_string(getpid()) + ".gguf");
    struct RemoveFile {
        std::filesystem::path path;
        ~RemoveFile() { std::error_code error; std::filesystem::remove(path, error); }
    } remove{path};
    ds41_fixture::write_random_draft_artifact(Access::draft(backend), path);
    Access::configure_draft_path(backend, path.string());
    const auto reference_c = reference(backend, adaptive, gpu, 2, 7, 0);
    Domain domain(backend, adaptive, gpu);
    auto &a = domain.add(0, false, true);
    while (a.outcome.tokens.size() < 2) domain.advance(true, false);
    assert(domain.checkpoint_saved);
    const auto before = domain.snapshot(a);
    const auto sequence = domain.sequence(a);
    auto *draft = &Access::draft(backend);
    assert(!Access::draft_control(backend, domain.engine, false));
    assert(&Access::draft(backend) == draft);
    assert(domain.snapshot(a) == before);
    assert(domain.sequence(a).block_table == sequence.block_table);
    while (a.outcome.tokens.size() < 7) domain.advance(true, false);
    domain.retire(a);
    assert(!domain.engine->has_active_requests());
    assert(Access::draft_control(backend, domain.engine, false));
    // A successful park followed by a real file-backed load is required; a
    // failed load must not be replaced by installing synthetic tensor aliases.
    assert(Access::draft_control(backend, domain.engine, true));
    auto &c = domain.add(2, true);
    while (c.outcome.tokens.size() < 7) domain.advance(true, false);
    domain.retire(c);
    compare(reference_c, c.outcome);
    assert(c.outcome.proposed > 0);
    domain.engine->discard_prefix_store(domain.checkpoint);
    Access::configure_draft_path(backend, "");
    std::fprintf(stderr, "PASS active draft unload refusal; drained real GGUF reload; retained prefix MTP q1-reference exact\n");
}
// Verify the mapped source/reader graph at every supported speculative
// width, comparing the real engine to independent one-token execution.
void check_wide_mapped_verify(DeepSeek4Backend & backend,
                             ds41_fixture::AdaptiveFixture & adaptive, ggml_backend_t gpu,
                             bool reject) {
    constexpr int limit = 24;
    const auto expected = reference(backend, adaptive, gpu, 0, limit, 0, true);
    Domain domain(backend, adaptive, gpu, 0, true);
    domain.exercise_wide_verify = true;
    // Match reference()'s checkpoint at128: changing the prefill partition
    // would compare different GEMM/reduction shapes before verification.
    auto & request = domain.add(0, false, true, limit);
    int rounds = 0;
    while (request.outcome.tokens.size() < size_t(limit)) {
        domain.advance(true, false);
        assert(++rounds < 600);
    }
    domain.retire(request);
    compare(expected, request.outcome);
    constexpr uint32_t required = (1u << 2) | (1u << 3) | (1u << 4) | (1u << 5);
    assert((domain.verified_widths & required) == required);
    assert(domain.observed_bulk_round);
    assert(reject ? request.outcome.accepted == 0 : request.outcome.accepted > 0);
    std::fprintf(stderr,
        "PASS actual bulk257 mapped source/reader verify reject%d widths2/3/4/5 "
        "mask0x%x tokens/KV/features/samples exact isolated q1\n", reject, domain.verified_widths);
}
// History length and lane topology change the real gathered graph shape.
// This intentionally small component bank cannot retain all those arenas.
void check_many_shape_pressure(DeepSeek4Backend & backend,
                               ds41_fixture::AdaptiveFixture & adaptive, ggml_backend_t gpu) {
    constexpr int limit = 40;
    const auto ref_a = reference(backend, adaptive, gpu, 0, limit, 0);
    const auto ref_b = reference(backend, adaptive, gpu, 1, limit, 0);
    Domain domain(backend, adaptive, gpu);
    auto &a = domain.add(0, false, true, limit);
    auto &b = domain.add(1, false, false, limit);
    int rounds = 0;
    while (a.outcome.tokens.size() < limit) {
        domain.advance(false, false);
        const auto snapshot = adaptive.bank->snapshot();
        assert(snapshot.used <= snapshot.capacity && snapshot.physical <= snapshot.used);
        assert(++rounds < 64);
    }
    assert(rounds > 31);
    domain.retire(a); domain.retire(b);
    compare(ref_a, a.outcome); compare(ref_b, b.outcome);
    const auto snapshot = adaptive.bank->snapshot();
    std::fprintf(stderr,
        "PASS constrained gathered LRU %d rounds capacity%zu peak%zu physical%zu; "
        "two-slot continuation tokens/KV/features/samples exact isolated q1\n",
        rounds, snapshot.capacity, snapshot.peak, snapshot.physical);
}
// Exercise a long-to-short handoff followed by enough greedy output steps to
// revisit the bounded gathered-graph cache. This fixture has no Engram tables.
void check_long_short_transition(DeepSeek4Backend & backend,
        ds41_fixture::AdaptiveFixture & adaptive, ggml_backend_t gpu) {
    constexpr int limit = 40;
    auto finish = [](Domain & domain, Request & request) {
        int rounds = 0;
        while (request.outcome.tokens.size() < limit) {
            domain.advance(false, false);
            assert(++rounds < 400);
        }
        domain.retire(request);
    };
    Outcome expected;
    {
        Domain isolated(backend, adaptive, gpu, 0, true);
        isolated.prime_generation();
        auto & request = isolated.add(2, false, false, limit, 112);
        finish(isolated, request);
        expected = request.outcome;
    }
    Domain reused(backend, adaptive, gpu, 0, true);
    auto & long_request = reused.add(0, false, false, limit, 257);
    finish(reused, long_request);
    auto & short_request = reused.add(2, false, false, limit, 112);
    finish(reused, short_request);
    assert(expected.tokens == short_request.outcome.tokens);
    assert(expected.features == short_request.outcome.features);
    assert(expected.samples == short_request.outcome.samples);
    // Outcome::cache includes unused compressed-page tails retained from the
    // longer request. Equality of that raw allocation is not a valid oracle.
    std::fprintf(stderr,
        "PASS same-engine cold257/40 -> fresh112/40 greedy tokens/features/samples "
        "exact isolated short; unused cache storage not compared\n");
}
// Derived gathered graphs may be retired between execution phases. Canonical
// KV, pool ownership and request feature tails must survive that retirement.
void check_gathered_retirement(DeepSeek4Backend & backend,
                              ds41_fixture::AdaptiveFixture & adaptive, ggml_backend_t gpu) {
    const auto ref_a = reference(backend, adaptive, gpu, 0, 7, 0);
    const auto ref_b = reference(backend, adaptive, gpu, 1, 7, 0);
    Domain domain(backend, adaptive, gpu);
    auto &a = domain.add(0, false, true);
    auto &b = domain.add(1);
    while (a.outcome.tokens.size() < 2) domain.advance(false, false);
    assert(domain.cache.gathered_runtime);
    const auto sequence_a = domain.sequence(a), sequence_b = domain.sequence(b);
    const auto kv_a = domain.snapshot(a), kv_b = domain.snapshot(b);
    auto features = [&](const Request &request) {
        const auto tail = domain.engine->target_feature_tail(request.slot);
        assert(tail.owner && tail.data && tail.rows && tail.columns);
        return std::vector<float>(tail.data, tail.data + tail.rows * tail.columns);
    };
    const auto features_a = features(a), features_b = features(b);
    const auto *runtime = domain.cache.gathered_runtime;
    const auto before = adaptive.bank->snapshot();
    assert(deepseek4_evict_paged_gathered_graphs(domain.cache));
    const auto after = adaptive.bank->snapshot();
    assert(domain.cache.gathered_runtime == runtime);
    assert(!deepseek4_evict_paged_gathered_graphs(domain.cache));
    const auto repeated = adaptive.bank->snapshot();
    assert(repeated.used == after.used && repeated.physical == after.physical);
    assert(after.used < before.used && after.physical < before.physical);
    assert(domain.snapshot(a) == kv_a && domain.snapshot(b) == kv_b);
    assert(features(a) == features_a && features(b) == features_b);
    for (const auto pair : {std::make_pair(&a, &sequence_a), std::make_pair(&b, &sequence_b)}) {
        const auto current = domain.sequence(*pair.first);
        assert(current.kv_seq_len == pair.second->kv_seq_len);
        assert(current.block_table == pair.second->block_table);
    }
    domain.advance(false, false);
    assert(domain.cache.gathered_runtime == runtime); // Same model owner, rebuilt graph only.
    while (a.outcome.tokens.size() < 7) domain.advance(false, false);
    domain.retire(a); domain.retire(b);
    compare(ref_a, a.outcome); compare(ref_b, b.outcome);
    std::fprintf(stderr,
        "PASS gathered retirement used %zu->%zu physical %zu->%zu; "
        "model runtime retained, no-op repeat refunded nothing, "
        "both slots KV/features/pool preserved, rebuilt q1 reference exact\n",
        before.used, after.used, before.physical, after.physical);
}
} // namespace
int main() {
    const std::string selected = std::getenv("DS41_ENGINE_FIXTURE_CASE") ? std::getenv("DS41_ENGINE_FIXTURE_CASE") : "baseline";
    assert(selected == "profiles" || selected == "cache-pressure" || selected == "baseline" || selected == "phase" || selected == "bulk" || selected == "lru" || selected == "lifecycle" || selected == "transition" || selected == "wide" || selected == "wmma" || selected == "completion" || selected == "cohort" || selected == "cohort-sampling");
    const bool wmma_only = selected == "wmma";
    if (wmma_only || selected == "wide") {
        setenv("GGML_CUDA_MLA_STREAM_TOPK", "1", 1);
        setenv("GGML_CUDA_MLA_STREAM_WMMA", "1", 1);
        const char * split_fixture = std::getenv("DS41_ENGINE_FIXTURE_WMMA_SPLITS");
        if (split_fixture) {
            assert(std::string(split_fixture) == "4" || std::string(split_fixture) == "5");
            setenv("GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS", "1", 1);
            setenv("GGML_CUDA_MLA_STREAM_WMMA_WAVES", "16", 1);
            setenv("GGML_CUDA_MLA_STREAM_WMMA_SPLITS", split_fixture, 1);
        } else setenv("GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS", "2", 1);
    }
    const size_t streaming_before = ggml_backend_cuda_get_mla_stream_topk_launch_count();
    const bool transition_only = selected == "transition";
    const bool wide_only = selected == "wide";
    const bool bulk_only = selected == "phase" || selected == "bulk" || selected == "profiles" || transition_only || wide_only, lru_only = selected == "lru";
    const bool lifecycle_only = selected == "lifecycle";
    if (wide_only) setenv("LUCE_DS4_SPEC_Q", "5", 1);
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    setenv("LUCE_DS4_FUSED_VERIFY", "1", 1);
    setenv("LUCE_DS4_ADAPTIVE_WIDTH", "0", 1);
    setenv("LUCE_DS4_DRAFT_CONTEXT_KV_CACHE", "1", 1);
    setenv("LUCE_DS41_MONOLITHIC_LAYER_MAJOR", "1", 1);
    setenv("LUCE_DS41_MONOLITHIC_PREFILL_GPU_HC", "1", 1);
    setenv("LUCE_DS4_LAYER_MAJOR_DEVICE_RESIDUAL", "1", 1);
    setenv("LUCE_DS41_MONOLITHIC_PREFILL_FLASH", "1", 1);
    setenv("LUCE_DS41_DEVICE_ONLY_PREFILL", "1", 1);
    setenv("LUCE_DS41_CAUSAL_DECODER_TAIL", "1", 1);
    DeepSeek4BackendConfig config;
    config.device.gpu = 0;
    config.paged_attention = true;
    config.max_concurrency = (selected == "cohort"||selected == "cohort-sampling"||selected == "cache-pressure") ? 4 : 2;
    config.max_ctx = 512;
    DeepSeek4Backend backend(config);
    auto gpu = ggml_backend_cuda_init(0);
    assert(gpu);
    std::vector<uint64_t> pointers;
    Access::initialize(backend, gpu, pointers);
    std::unique_ptr<PagedEngramSplitFixture> pressure_engram;
    if(selected=="cache-pressure") {
        setenv("GGML_CUDA_EAGER_REPLAY","1",1);setenv("GGML_CUDA_EAGER_POOL_ARENA","0",1);
        setenv("LUCE_DS4_TIMING","1",1);
        pressure_engram=std::make_unique<PagedEngramSplitFixture>(Access::weights(backend),pointers);
        // Retain its real resident catalog and admitted HC tensors; this
        // engine cache-pressure fixture does not exercise Engram I/O.
        auto &pw=Access::weights(backend);pw.engram_runtime.reset();pw.engram={};
        pw.layers[1].engram_wkv=pw.layers[1].engram_q=pw.layers[1].engram_k=nullptr;
    }
    Access::weights(backend).admitted_cohort_phase_handoff=selected=="phase";
    // Force several bands and nonzero slice offsets through shared index
    // source/follower layers while retaining exact serial references.
    if(selected=="phase")Access::weights(backend).admitted_prefill_max_rows=64;
    if (bulk_only) {
        // A valid causal cone has a real late decoder after its last KV source.
        auto &weights = Access::weights(backend);
        weights.kv_src = weights.idx_src = {0, 0};
        weights.kv_source_flags = weights.index_source_flags = {1, 0};
        weights.kv_source_layer_ids = weights.index_source_layer_ids = {0};
    }
    if (transition_only) {
        // Long request: 128..148 compressed rows use indexed paged attention.
        // Fresh short request: 56..76 stay entirely on the legacy gather path.
        Access::weights(backend).n_indexer_top_k = 96;
    }
    if (!lru_only) {
        ds41_fixture::AdaptiveFixture adaptive(gpu, Access::weights(backend), pointers, size_t(1) << 30, selected=="cache-pressure"?size_t(2)<<30:transition_only ? size_t(8) << 30 : size_t(4) << 30,
            selected=="cache-pressure"?size_t(256)<<20:0);
        if(pressure_engram)pressure_engram->bind(adaptive);
        const auto &layer = Access::weights(backend).layers[0];
        std::array<const void *, 3> bases{layer.ffn_gate_exps->data, layer.ffn_up_exps->data, layer.ffn_down_exps->data};
        for (auto *tensor : {layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps})
            assert(ggml_cuda_ds41_register_expert_pointers(tensor->data, tensor->nb[2], 6));
        for (int il = 0; il < 2; ++il)
            adaptive.registry->bind_prefill_publication(il, [bases](void *device, uint64_t epoch, hipStream_t stream) {
                const void *tables[3]{device, static_cast<uintptr_t *>(device) + 6, static_cast<uintptr_t *>(device) + 12};
                return ggml_cuda_ds41_publish_expert_triple(bases.data(), tables, 6, epoch, stream);
            });
        Access::bind_activity(backend);
        for (bool reject : {false, true}) {
            if ((lifecycle_only||selected=="cache-pressure") && reject) break;
            Access::install_draft(backend, gpu, reject);
            adaptive.attach(Access::draft(backend));
            if(selected=="phase" && !reject) {
                for(int short_prompt:{33,129})check_prefill_fairness(backend,adaptive,gpu,short_prompt);
                check_request_workspace_isolation(backend,adaptive,gpu);
                check_workspace_owner_cancellation(backend,adaptive,gpu);
                check_decoder_growth_before_bulk_admission(backend,adaptive,gpu);
                check_bulk_growth_beside_fitting_prefills(backend,adaptive,gpu);
                check_bulk_growth_beside_fitting_prefills(backend,adaptive,gpu,true);
                check_bulk_growth_beside_fitting_prefills(backend,adaptive,gpu,false,true);
            }
            if(selected=="profiles")check_serving_profiles(backend,adaptive,gpu);
            else if (selected == "cache-pressure")check_cache_pressure_restore(backend,adaptive,gpu);
            else if (selected == "cohort-sampling") check_sampled_cohort(backend,adaptive,gpu);
            else if (selected == "cohort") check_joint_cohort(backend, adaptive, gpu, reject);
            else if (selected == "completion") check_completion_reuse(backend, adaptive, gpu);
            else if (lifecycle_only) check_draft_reload(backend, adaptive, gpu);
            else if (!bulk_only) {
            if (!reject) check_gathered_retirement(backend, adaptive, gpu);
            for (bool fallback : {false, true}) check(backend, adaptive, gpu, reject, fallback, false);
            check(backend, adaptive, gpu, reject, true, true);
            check(backend, adaptive, gpu, reject, false, false, 1);
            check(backend, adaptive, gpu, reject, true, true, 1);
            check(backend, adaptive, gpu, reject, true, true, 8);
            } else if (transition_only) {
                if (!reject) check_long_short_transition(backend, adaptive, gpu);
            } else if (wide_only) {
                check_wide_mapped_verify(backend, adaptive, gpu, reject);
            } else check(backend, adaptive, gpu, reject, false, false, 0, true);
            Access::release_draft(backend);
        }
        for (auto *base : bases) ggml_cuda_ds41_unregister_expert_pointers(base);
    }
    if (lru_only) {
        ds41_fixture::AdaptiveFixture adaptive(gpu, Access::weights(backend), pointers,
                                               size_t(1) << 30, size_t(2) << 30);
        Access::bind_activity(backend);
        Access::install_draft(backend, gpu, false);
        adaptive.attach(Access::draft(backend));
        check_many_shape_pressure(backend, adaptive, gpu);
        Access::release_draft(backend);
    }
    if (wmma_only || wide_only) {
        assert(ggml_backend_cuda_get_mla_stream_topk_launch_count() > streaming_before);
        std::fprintf(stderr, "PASS mapped WMMA engine profile executed matrix attention\n");
    }

}
