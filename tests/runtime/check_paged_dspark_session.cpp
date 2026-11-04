// Public DSpark session + production paged bridge, using real random weights.
#include "deepseek4/deepseek4_internal.h"
#include "deepseek4/deepseek4_dspark_session.h"
#include "deepseek4/deepseek4_paged_dspark_target.h"
#include "deepseek4/deepseek4_paged_target.h"
#include "deepseek4/paged_mtp_cohort_journal.h"
#include "deepseek4/deepseek4_paged_prefix.h"
#include "deepseek4/paged_target_feature_storage.h"
#include "common/concurrency/seq_slot_manager.h"
#include "common/thinking_budget.h"
#include "prefill/random_dspark_fixture.h"
#include "prefill/adaptive_target_fixture.h"
#include "ggml-cuda.h"
#include <cassert>
#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <tuple>
#include <stdexcept>
#include <unistd.h>
using namespace luce::common;
namespace {
bool q4_fixture(){const char *raw=std::getenv("DS41_DRAFT_QCAP_VALIDATION");return raw&&std::string(raw)=="4";}
using SampleKey = std::tuple<uint64_t, uint64_t, int>;
using Samples = std::map<SampleKey, std::vector<unsigned char>>;
struct Outcome {
    std::vector<int32_t> tokens;
    std::vector<float> logits, features;
    std::vector<unsigned char> cache;
    Samples samples;
    uint64_t accepted = 0, proposed = 0;
    int position = -1;
    bool ready = false;
    float acceptance = -1;
};
// Observe the public hook around a real production bridge. The separate
// temporary-file CPU fixture qualifies actual Engram byte/hash semantics.
struct SeedHookTarget final:DSparkTargetOperations {
    std::shared_ptr<DeepSeek4PagedDSparkTarget> target;
    bool active=false;int32_t seed=-1;int seed_position=-1;
    size_t starts=0,drains=0,used=0;
    explicit SeedHookTarget(std::shared_ptr<DeepSeek4PagedDSparkTarget> t):target(std::move(t)){}
    void prefetch_seed(int32_t token,int p)override {
        assert(!active&&p==target->position());active=true;seed=token;seed_position=p;++starts;
        target->prefetch_seed(token,p);
    }
    void prefetch_cohort(const int32_t *tokens,size_t count,int p)override {target->prefetch_cohort(tokens,count,p);}
    void cancel_seed()noexcept override {if(active){++drains;active=false;}target->cancel_seed();}
    bool verify(const std::vector<int32_t>&tokens,int p,std::vector<int32_t>&ids,std::vector<float>*logits,std::vector<float>&features)override {
        if(active){assert(!tokens.empty()&&tokens[0]==seed&&p==seed_position);++used;}
        return target->verify(tokens,p,ids,logits,features);
    }
    bool verify_bounded(const std::vector<int32_t>&tokens,int p,std::vector<int32_t>&ids,DSparkSpan<float>logits,DSparkSpan<float>features)override {
        if(active){assert(!tokens.empty()&&tokens[0]==seed&&p==seed_position);++used;}
        return target->verify_bounded(tokens,p,ids,logits,features);
    }
    bool commit(int n)override{return target->commit(n);}
    void cancel()noexcept override {cancel_seed();target->cancel();}
    int position()const override{return target->position();}
    int max_context()const override{return target->max_context();}
    void set_telemetry(DeepSeek4StepTelemetry *value)override{target->set_telemetry(value);}
};
struct Request {
    uint64_t identity;
    int slot;
    bool cancelled = false;
    bool prepared = false;
    size_t rounds = 0;
    int output_budget = 8;
    ThinkingBudget budget;
    DeepSeek4PagedTargetFeatureWindow window;
    std::shared_ptr<DeepSeek4PagedDSparkTarget> target;
    std::shared_ptr<SeedHookTarget> seed_hooks;
    std::unique_ptr<DSparkTargetSession> session;
    Outcome result;
};
struct Domain {
    ggml_backend_t backend;
    DeepSeek4Weights & weights;
    DSparkDrafter & draft;
    ds41_fixture::AdaptiveFixture & adaptive;
    DeepSeek4PagedCache cache;
    std::unique_ptr<SeqSlotManager> slots;
    std::shared_ptr<PinnedGraphMetadata> scratch;
    std::vector<std::unique_ptr<Request>> requests;
    bool poisoned = false;
    bool bounded_request_scratch = false;
    bool staged_rounds = false;
    Domain(ggml_backend_t b, DeepSeek4Weights & w, DSparkDrafter & d,
           ds41_fixture::AdaptiveFixture & a, bool bounded = false)
        : backend(b), weights(w), draft(d), adaptive(a), bounded_request_scratch(bounded) {
        assert(create_deepseek4_paged_cache(backend, weights, 2, 64, 2, cache));
        slots = std::make_unique<SeqSlotManager>(*cache.pool, 64);
        scratch = allocate_paged_feature_owner(backend, adaptive.registry->owner_metadata_pool(),
            DeepSeek4PagedTargetRound::scratch_bytes(weights, cache, draft.capture_layer_ids.size()));
    }
    ~Domain() {
        requests.clear();
        ggml_backend_synchronize(backend);
        scratch.reset();
        slots.reset();
        free_deepseek4_paged_cache(cache);
    }
    std::vector<unsigned char> snapshot(int slot) const {
        std::vector<unsigned char> result(deepseek4_paged_prefix_state_bytes(cache));
        deepseek4_paged_prefix_save(cache, slot, result.data(), result.size());
        PagedKvSequenceSnapshot sequence;
        assert(cache.pool->sequence(slots->slot(slot).handle, sequence) == PagedKvStatus::Ok);
        for (const auto & layer : cache.layers) {
            if (!layer.ratio) continue;
            for (auto * plane : {layer.comp_kv, layer.index_comp_kv}) {
                if (!plane) continue;
                const size_t bytes = size_t(128 / layer.ratio) * plane->nb[1];
                for (auto block : sequence.block_table) {
                    const size_t start = result.size();
                    result.resize(start + bytes);
                    ggml_backend_tensor_get(plane, result.data() + start, size_t(block) * bytes, bytes);
                }
            }
        }
        return result;
    }
    Request & add(uint64_t identity, int prefix_offset, int outputs=8) {
        auto request = std::make_unique<Request>();
        request->identity = identity;request->output_budget=outputs;
        const std::vector<int32_t> prompt{prefix_offset, prefix_offset + 1,
                                          prefix_offset + 2, prefix_offset + 3};
        SamplerCfg sampler;
        sampler.temp = 0;
        const auto admitted = slots->admit(identity, prompt, sampler);
        assert(admitted.status == SeqEngine::AdmitResult::Status::admitted);
        request->slot = admitted.slot;
        assert(slots->append_prefill(request->slot, 4).ok);
        PagedKvSequenceSnapshot sequence;
        assert(cache.pool->sequence(slots->slot(request->slot).handle, sequence) == PagedKvStatus::Ok);
        std::vector<int32_t> blocks(sequence.block_table.begin(), sequence.block_table.end());
        assert(blocks.size() == 1);
        request->window = allocate_paged_target_feature_window(backend,
            adaptive.registry->owner_metadata_pool(), std::min(weights.n_swa, draft.core.n_swa),
            draft.capture_layer_ids.size() * size_t(weights.n_embd));
        auto output_owner = allocate_paged_feature_owner(backend,
            adaptive.registry->owner_metadata_pool(), size_t(weights.n_vocab) * sizeof(float));
        auto * output = static_cast<float *>(output_owner->data());
        std::vector<float> embedding(weights.n_embd), unused;
        adaptive.registry->begin_sample_request(identity, 0);
        for (int t = 0; t < 4; ++t) {
            assert(weights.embedder.embed(prompt.data() + t, 1, embedding.data()));
            const int32_t slot = request->slot;
            const int64_t position = t;
            const uint8_t want = 1;
            std::vector<int32_t> argmax;
            const auto * rows = adaptive.registry->verification_rows(t, 1);
            assert(deepseek4_paged_gathered_step(backend, 0, weights, cache, embedding.data(),
                prompt.data() + t, &position, &slot, 1, blocks.data(), 1, false, &want,
                unused, argmax, nullptr, nullptr, nullptr, reinterpret_cast<const uint64_t *>(rows),
                output, weights.n_vocab, &draft.capture_layer_ids,
                request->window.data + size_t(t) * request->window.columns, request->window.columns));
        }
        slots->commit_prefill(request->slot);
        request->target = std::make_shared<DeepSeek4PagedDSparkTarget>(backend, 0, weights,
            cache, *slots, request->slot, draft.capture_layer_ids, scratch, [this] { poisoned = true; });
        adaptive.registry->begin_sample_request(identity, 4);
        {
            // Exercise the production bridge's real pointer forwarding and
            // reset before the session installs its request-owned accumulator.
            DeepSeek4StepTelemetry measured{};
            request->target->set_telemetry(&measured);
            std::vector<int32_t> ids;std::vector<float> captured;
            assert(request->target->verify({0},4,ids,nullptr,captured));
            assert(measured.full_graph_compute_us>0);
            request->target->cancel();
            const auto compute=measured.full_graph_compute_us;
            const auto wait=measured.engram_wait_us;
            request->target->set_telemetry(nullptr);
            assert(request->target->verify({0},4,ids,nullptr,captured));
            request->target->cancel();
            assert(measured.full_graph_compute_us==compute && measured.engram_wait_us==wait);
        }
        DSparkHostScratch host_scratch;
        if (bounded_request_scratch) {
            const DSparkHostScratchGeometry geometry{size_t(weights.n_embd),size_t(draft.block_size),
                draft.capture_layer_ids.size(),size_t(weights.n_vocab)};
            auto owner=allocate_paged_feature_owner(backend,adaptive.registry->owner_metadata_pool(),geometry.bytes());
            host_scratch=geometry.bind(owner->data(),owner->size(),owner);
        }
        request->seed_hooks=std::make_shared<SeedHookTarget>(request->target);
        Request * stable = request.get();
        request->session = std::make_unique<DSparkTargetSession>(DSparkTargetSessionOptions{
            backend, 0, weights, draft, request->seed_hooks, 4, 0, outputs, request->budget,
            request->window, nullptr, [stable] { return stable->cancelled; }, std::move(host_scratch)});
        const DeepSeek4PagedTargetFeatures prefix{0, 4, request->window.columns,
                                                  request->window.data, request->window.owner};
        assert(request->session->initialize(prefix));
        requests.push_back(std::move(request));
        return *requests.back();
    }
    std::array<uint64_t, 2> counters() const {
        std::vector<uint64_t> journal(2 * adaptive.stride);
        ggml_backend_tensor_get(adaptive.journal, journal.data(), 0, journal.size() * 8);
        std::array<uint64_t, 2> result{};
        for (int layer = 0; layer < 2; ++layer) {
            const auto * tail = reinterpret_cast<const ds41_sample_tail *>(
                journal.data() + size_t(layer) * adaptive.stride + 12);
            result[layer] = tail->counter;
        }
        return result;
    }
    void collect(Request & request, const std::array<uint64_t, 2> & before) const {
        assert(adaptive.registry->sample_request_identity()[0] == request.identity);
        std::vector<uint64_t> journal(2 * adaptive.stride);
        ggml_backend_tensor_get(adaptive.journal, journal.data(), 0, journal.size() * 8);
        for (int layer = 0; layer < 2; ++layer) {
            const auto * tail = reinterpret_cast<const ds41_sample_tail *>(
                journal.data() + size_t(layer) * adaptive.stride + 12);
            for (const auto & record : tail->records) {
                if (record.sequence <= before[layer] || record.sequence > tail->counter) continue;
                assert(record.request_hash == request.identity && record.position >= 4 && record.position < uint64_t(5+request.output_budget));
                std::vector<unsigned char> bytes;
                auto append = [&](const auto & values) {
                    const auto * first = reinterpret_cast<const unsigned char *>(&values);
                    bytes.insert(bytes.end(), first, first + sizeof(values));
                };
                append(record.ids); append(record.routing); append(record.formats); append(record.values);
                request.result.samples[{record.request_hash, record.position, layer}] = std::move(bytes);
            }
        }
    }
    void step(Request & request, bool fallback, bool cancel_first) {
        if (cancel_first && request.rounds == 1) request.cancelled = true;
        const int cap = std::min(request.output_budget - int(request.result.tokens.size()),
                                 (q4_fixture()?std::array<int, 3>{4,1,3}:std::array<int, 3>{2,1,3})[request.rounds % 3]);
        assert(cap > 0);
        const bool allow = !fallback || request.rounds % 3 != 1;
        const auto before = counters();
        DSparkTargetSessionRound round;
        if (request.prepared) {
            request.prepared = false;
            round = request.session->complete();
        } else if (staged_rounds && !request.cancelled) {
            const auto state_before = snapshot(request.slot);
            const int position_before = slots->slot(request.slot).cur_pos;
            DSparkTargetProposal proposal;
            assert(request.session->prepare(cap, allow, proposal));
            assert(!proposal.tokens.empty() && proposal.tokens.size() <= size_t(cap));
            assert(proposal.position == position_before);
            assert(snapshot(request.slot) == state_before); // draft has not run target
            assert(slots->slot(request.slot).cur_pos == position_before);
            assert(!request.session->can_step());
            bool refused = false;
            try { request.session->step(cap, allow); } catch (const std::logic_error &) { refused = true; }
            assert(refused);
            round = request.session->complete();
        } else round = request.session->step(cap, allow);
        assert(round.progress.ok && round.emitted_tokens.size() <= size_t(cap));
        assert(!request.cancelled || round.emitted_tokens.empty());
        if (!allow) assert(round.proposed == 0);
        request.result.tokens.insert(request.result.tokens.end(), round.emitted_tokens.begin(), round.emitted_tokens.end());
        request.result.accepted += round.accepted;
        request.result.proposed += round.proposed;
        ++request.rounds;
        assert(request.rounds <= 16 && slots->slot(request.slot).cur_pos == round.position);
        collect(request, before);
        adaptive.probe_arena();
        assert(!poisoned && !request.target->poisoned());
    }
    Outcome finish(Request & request) {
        DSparkEndState state;
        const auto before = counters();
        const int position_before=slots->slot(request.slot).cur_pos;
        const size_t outputs_before=request.result.tokens.size();
        const bool ok = request.session->finish(&request.result.acceptance, &state);
        assert(ok);
        assert(request.result.tokens.size()==outputs_before);
        if (!request.cancelled) {
            assert(state.position==position_before+1);
            assert(state.logits.size()==size_t(weights.n_vocab));
            assert(std::all_of(state.logits.begin(),state.logits.end(),[](float value){return std::isfinite(value);}));
            assert(state.feature_view.first_position+int64_t(state.feature_view.rows)==state.position);
        }
        collect(request, before);
        request.result.ready = state.ready();
        request.result.position = slots->slot(request.slot).cur_pos;
        request.result.logits = state.logits;
        assert(state.feature_tail.empty());
        if (state.feature_view.rows)
            request.result.features.assign(state.feature_view.data,
                state.feature_view.data + state.feature_view.rows * state.feature_view.columns);
        request.result.cache = snapshot(request.slot);
        assert(request.cancelled || (request.result.tokens.size() == size_t(request.output_budget) && request.result.ready));
        assert(!request.seed_hooks->active && request.seed_hooks->starts==request.seed_hooks->drains);
        if(!request.seed_hooks->starts && !request.cancelled)assert(request.result.proposed==0);
        assert(request.seed_hooks->used<=request.seed_hooks->starts);
        return request.result;
    }
};
void compare(const Outcome & expected, const Outcome & actual) {
    assert(expected.tokens == actual.tokens && expected.logits == actual.logits);
    assert(expected.features == actual.features && expected.cache == actual.cache);
    assert(expected.accepted == actual.accepted && expected.proposed == actual.proposed);
    assert(expected.position == actual.position && expected.ready == actual.ready);
    assert(expected.acceptance == actual.acceptance && expected.samples == actual.samples);
}
Outcome isolated(ggml_backend_t backend, DeepSeek4Weights & weights, DSparkDrafter & draft,
                  ds41_fixture::AdaptiveFixture & adaptive, uint64_t identity, int offset,
                  bool fallback, bool cancel) {
    Domain domain(backend, weights, draft, adaptive);
    auto & request = domain.add(identity, offset);
    while (request.session->can_step()) domain.step(request, fallback, cancel);
    return domain.finish(request);
}
void check(ggml_backend_t backend, DeepSeek4Weights & weights, DSparkDrafter & draft,
           ds41_fixture::AdaptiveFixture & adaptive, bool reject, bool fallback, bool cancel, bool staged = false) {
    const auto a_reference = isolated(backend, weights, draft, adaptive, 69, 0, fallback, cancel);
    const auto b_reference = isolated(backend, weights, draft, adaptive, 102, 8, fallback, false);
    Domain domain(backend, weights, draft, adaptive, true);
    domain.staged_rounds = staged;
    auto & a = domain.add(69, 0);
    auto & b = domain.add(102, 8);
    assert(!std::equal(a.window.data, a.window.data + 4 * a.window.columns, b.window.data));
    while (a.session->can_step() || b.session->can_step()) {
        for (auto pair : {std::pair<Request *, Request *>{&a, &b}, {&b, &a}}) {
            if (!pair.first->session->can_step()) continue;
            const auto other = domain.snapshot(pair.second->slot);
            const int position = domain.slots->slot(pair.second->slot).cur_pos;
            const std::vector<float> window(pair.second->window.data,
                pair.second->window.data + pair.second->window.rows * pair.second->window.columns);
            domain.step(*pair.first, fallback, cancel && pair.first == &a);
            assert(domain.snapshot(pair.second->slot) == other);
            assert(domain.slots->slot(pair.second->slot).cur_pos == position);
            assert(std::equal(window.begin(), window.end(), pair.second->window.data));
        }
    }
    const auto other_before=domain.snapshot(b.slot);
    const int other_position=domain.slots->slot(b.slot).cur_pos;
    const auto a_actual=domain.finish(a);
    assert(domain.snapshot(b.slot)==other_before);
    assert(domain.slots->slot(b.slot).cur_pos==other_position);
    const auto b_actual=domain.finish(b);
    assert(domain.snapshot(a.slot)==a_actual.cache);
    compare(a_reference, a_actual);
    compare(b_reference, b_actual);
    if (!reject && !cancel) assert(!a_actual.samples.empty() && !b_actual.samples.empty());
    assert(reject ? b_actual.acceptance == 0 : b_actual.acceptance > 0);
    std::fprintf(stderr,
        "PASS two-slot bounded public DSpark sessions/finish reject%d q1fallback%d cancelA%d "
        "tokens%zu/%zu proposals%llu/%llu samples%zu/%zu isolated exact; other slot unchanged\n",
        reject, fallback, cancel, a_actual.tokens.size(), b_actual.tokens.size(),
        static_cast<unsigned long long>(a_actual.proposed), static_cast<unsigned long long>(b_actual.proposed),
        a_actual.samples.size(), b_actual.samples.size());
}
} // namespace
// Same immutable drafter identity across A/B/A cache shapes. Explicit output
// lengths prove the effective graph executed, rather than checking a flag only.
static void check_cohort_registry(ggml_backend_t backend, ds41_fixture::AdaptiveFixture &adaptive) {
    const std::array<PagedMtpCohortSlot,4> slots{{
        {0,1,301,64,3}, {1,2,302,65,3}, {2,3,303,66,3}, {3,4,304,67,3}}};
    const auto rows = PagedMtpCohortRows::make(slots.data(), slots.size(), 401408);
    const size_t bytes = adaptive.registry->owner_freeze_journal_bytes();
    auto arena = allocate_paged_feature_owner(backend, adaptive.registry->owner_metadata_pool(), bytes * 13);
    auto *images = static_cast<uint64_t *>(arena->data());
    auto *merged = images + bytes / 8 * 12;
    const auto stream = reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
    std::array<ds41_sample_row,DS41_SAMPLE_MAX_ROWS> legacy;
    std::copy_n(adaptive.registry->paged_rows(),legacy.size(),legacy.begin());
    auto begin = [&](const auto &manifest) {
        return adaptive.registry->begin_paged_cohort(stream, manifest, adaptive.journal_backup,
            adaptive.journal_backup->data(), adaptive.journal_backup->size());
    };
    auto malformed = rows; malformed.identities[11].position++;
    bool refused = false;
    try { begin(malformed); } catch (const std::invalid_argument &) { refused = true; }
    assert(refused);
    auto lease = begin(rows);
    assert(adaptive.registry->validate_paged_cohort_execution(stream,rows,lease));
    assert(!adaptive.registry->validate_paged_cohort_execution(stream,rows,arena));
    assert(!std::memcmp(legacy.data(),adaptive.registry->paged_rows(),sizeof(legacy)));
    refused = false;
    try { begin(rows); } catch (const std::invalid_argument &) { refused = true; }
    assert(refused);
    ggml_backend_synchronize(backend);
    const auto *base = static_cast<const uint64_t *>(adaptive.journal_backup->data());
    std::vector<uint64_t> expected(bytes / 8);
    for (size_t layer = 0; layer < 2; ++layer) {
        std::vector<uint64_t> current(base + layer * adaptive.stride, base + (layer + 1) * adaptive.stride);
        for (size_t row = 0; row < rows.rows; ++row) {
            auto &tail = *reinterpret_cast<ds41_sample_tail *>(current.data() + 12);
            for (size_t expert = 0; expert < 6; ++expert) ++current[expert];
            ++tail.counter;
            if (ds41_sample_row_due(rows.identities[row],tail.cadence)) {
                auto &record = tail.records[tail.records[0].sequence <= tail.records[1].sequence ? 0 : 1];
                record = {};
                record.sequence = tail.counter;
                record.request_hash = rows.identities[row].request_hash;
                record.position = rows.identities[row].position;
                record.precision_epoch = tail.epoch;
                for (int expert = 0; expert < 6; ++expert) record.ids[expert] = expert;
            }
            std::copy(current.begin(),current.end(),images + (layer * rows.rows + row) * adaptive.stride);
        }
        // Represent completed device capture without running an inference graph.
        ggml_backend_tensor_set(adaptive.journal,current.data(),layer * adaptive.stride * 8,adaptive.stride * 8);
    }
    auto different = rows;
    different.sequences[0].request++;
    different.identities[0].request_hash++;
    different.identities[1].request_hash++;
    different.identities[2].request_hash++;
    refused = false;
    try { adaptive.registry->after_paged_cohort_graph(stream,different); }
    catch (const std::logic_error &) { refused = true; }
    assert(refused);
    adaptive.registry->after_paged_cohort_graph(stream,rows);
    assert(!adaptive.registry->validate_paged_cohort_execution(stream,rows,lease));
    refused = false;
    try { adaptive.registry->after_paged_cohort_graph(stream,rows); }
    catch (const std::logic_error &) { refused = true; }
    assert(refused);
    const uint32_t prefixes[]{1,2,3,0};
    merge_paged_mtp_cohort_journal(rows,rows.retained_mask(prefixes,4),base,bytes,
        images,bytes * 12,2,6,expected.data(),bytes);
    assert(adaptive.registry->commit_paged_cohort_journal(stream,rows,prefixes,4,
        images,bytes * 12,merged,bytes,arena));
    lease.reset();
    std::vector<uint64_t> actual(bytes / 8);
    ggml_backend_tensor_get(adaptive.journal,actual.data(),0,bytes);
    assert(actual == expected);
    assert(!std::memcmp(legacy.data(),adaptive.registry->paged_rows(),sizeof(legacy)));
    // An uncommitted cohort restores the exact transaction backup on release.
    lease = begin(rows);
    ggml_backend_synchronize(backend);
    expected.assign(base,base + bytes / 8);
    uint64_t mutation = expected[0] + 99;
    ggml_backend_tensor_set(adaptive.journal,&mutation,0,8);
    lease.reset();
    ggml_backend_tensor_get(adaptive.journal,actual.data(),0,bytes);
    assert(actual == expected);
    std::puts("PASS actual registry twelve-row begin/merge/commit/cancel; legacy five-row staging unchanged");
}

void check_prepared_pair(ggml_backend_t backend, DeepSeek4Weights &weights,
                         DSparkDrafter &draft, ds41_fixture::AdaptiveFixture &adaptive) {
    const auto ar = isolated(backend, weights, draft, adaptive, 501, 0, false, false);
    const auto br = isolated(backend, weights, draft, adaptive, 502, 8, false, false);
    Domain domain(backend, weights, draft, adaptive, true);
    domain.staged_rounds = true;
    auto &a = domain.add(501, 0);
    auto &b = domain.add(502, 8);
    const auto a_before = domain.snapshot(a.slot), b_before = domain.snapshot(b.slot);
    DSparkTargetProposal pa, pb;
    assert(a.session->prepare(2, true, pa));
    assert(b.session->prepare(2, true, pb)); // overwrites common draft graph scratch
    assert(pa.position == 4 && pb.position == 4 && !pa.tokens.empty() && !pb.tokens.empty());
    assert(domain.snapshot(a.slot) == a_before && domain.snapshot(b.slot) == b_before);
    a.prepared = b.prepared = true;
    while (a.prepared || b.prepared || a.session->can_step() || b.session->can_step()) {
        if (a.prepared || a.session->can_step()) domain.step(a, false, false);
        if (b.prepared || b.session->can_step()) domain.step(b, false, false);
    }
    compare(ar, domain.finish(a));
    compare(br, domain.finish(b));
    std::puts("PASS two proposals coexist across shared draft scratch; outputs/cache/features/journal exact");
}
void check_prepared_cancel(ggml_backend_t backend, DeepSeek4Weights &weights,
                           DSparkDrafter &draft, ds41_fixture::AdaptiveFixture &adaptive) {
    Domain domain(backend, weights, draft, adaptive, true);
    auto &request = domain.add(503, 0);
    const auto before = domain.snapshot(request.slot);
    DSparkTargetProposal proposal;
    assert(request.session->prepare(2, true, proposal));
    request.session->cancel_prepared();
    request.session->cancel_prepared();
    assert(!request.session->can_step() && request.result.tokens.empty());
    assert(domain.snapshot(request.slot) == before && domain.slots->slot(request.slot).cur_pos == 4);
    bool refused = false;
    try { request.session->complete(); } catch (const std::logic_error &) { refused = true; }
    assert(refused && !request.seed_hooks->active);
    std::puts("PASS prepared cancellation is idempotent, emits nothing and leaves KV unchanged");
}

void check_effective_block_cache(ggml_backend_t backend,DSparkDrafter &draft) {
    const int checkpoint=draft.block_size,dim=draft.core.n_embd;
    std::vector<float> noise(size_t(checkpoint)*dim,.01f);
    std::vector<float> features(size_t(4)*draft.n_target_layers*dim,.02f),first;
    for(int block:{2,3,4,5,2}) {
        std::vector<float> hidden,confidence;
        assert(deepseek4_dspark_draft_forward(backend,draft,noise.data(),features.data(),4,4,hidden,&confidence,block));
        assert(hidden.size()==size_t(block)*dim&&confidence.size()==hidden.size());
        assert(std::all_of(hidden.begin(),hidden.end(),[](float v){return std::isfinite(v);}));
        if(block==2){if(first.empty())first=hidden;else assert(hidden==first);}
        assert(draft.block_size==checkpoint);
    }
    reset_deepseek4_dspark_runtime_cache();
}
int main() {
    // Exercise the same RAII merge used by the production bridge on exception,
    // then a fresh invocation. Previously the exception skipped this merge.
    DeepSeek4StepTelemetry accumulated{};
    try { DeepSeek4StepTelemetryInvocation invocation(&accumulated);
        invocation.value.engram_read_us=7000;invocation.value.engram_wait_us=2000;
        throw std::runtime_error("telemetry scope failure");
    } catch (const std::runtime_error &) {}
    assert(accumulated.engram_read_us==7000 && accumulated.engram_wait_us==2000);
    { DeepSeek4StepTelemetryInvocation invocation(&accumulated);
      assert(invocation.value.engram_read_us==0 && invocation.value.engram_wait_us==0);
      invocation.value.engram_read_us=3000;invocation.value.engram_wait_us=1000; }
    assert(accumulated.engram_read_us==10000 && accumulated.engram_wait_us==3000);
    setenv("LUCE_DS4_TIMING", "1", 1);
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    setenv("LUCE_DS4_FUSED_VERIFY", "1", 1);
    const bool paired_confidence = std::getenv("LUCE_DS4_ADAPTIVE_WIDTH") &&
        std::string(std::getenv("LUCE_DS4_ADAPTIVE_WIDTH")) == "1" &&
        std::getenv("LUCE_DS4_CONFIDENCE_WIDTH") &&
        std::string(std::getenv("LUCE_DS4_CONFIDENCE_WIDTH")) == "1";
    setenv("LUCE_DS4_ADAPTIVE_WIDTH", paired_confidence ? "1" : "0", 1);
    setenv("LUCE_DS4_CONFIDENCE_WIDTH", paired_confidence ? "1" : "0", 1);
    setenv("LUCE_DS4_DRAFT_CONTEXT_KV_CACHE", "1", 1);
    setenv("LUCE_DS41_ENGRAM_SEED_READ_AHEAD", "1", 1);
    const bool draft_block_test=std::getenv("LUCE_DS41_DRAFT_BLOCK_SIZE")!=nullptr;
    if(draft_block_test){
        setenv("LUCE_DS4_SPEC_Q",q4_fixture()?"4":"3",1);
        if(q4_fixture())assert(std::string(std::getenv("LUCE_DS41_DRAFT_BLOCK_SIZE"))=="3");
        setenv("LUCE_DS41_DSPARK_REFERENCE_LINEAR","1",1);
        setenv("LUCE_DS41_DSPARK_REFERENCE_QAT","0",1);
        setenv("LUCE_DS41_DSPARK_INPUT_RMS","0",1);
    }
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    DeepSeek4Weights weights;
    std::vector<uint64_t> pointers;
    ds41_fixture::initialize_random_target(weights, backend, 2, 0, pointers);
    weights.layers[1] = weights.layers[0];
    ds41_fixture::initialize_embeddings(weights);
    std::vector<unsigned char> zero(ggml_nbytes(weights.output));
    ggml_backend_tensor_set(weights.output, zero.data(), 0, zero.size());
    {
        ds41_fixture::AdaptiveFixture adaptive(backend, weights, pointers);
        check_cohort_registry(backend,adaptive);
        for (bool reject : {false, true}) {
            DSparkDrafter draft;
            ds41_fixture::initialize_random_drafter(draft, weights, backend, reject);
            adaptive.attach(draft);
            if(draft_block_test)check_effective_block_cache(backend,draft);
            check_prepared_pair(backend, weights, draft, adaptive);
            check_prepared_cancel(backend, weights, draft, adaptive);
            for (bool fallback : {false, true}) check(backend, weights, draft, adaptive, reject, fallback, false);
            check(backend, weights, draft, adaptive, reject, true, true);
            // Identical serial reference versus two-phase proposal/acceptance.
            for (bool fallback : {false, true})
                check(backend, weights, draft, adaptive, reject, fallback, false, true);
            if (!reject) for(bool legacy_finish:{false,true}) {
                // Normal HTTP retires without the legacy finish handoff.
                // Capture the actual owner log and require one summary with
                // the new dependency metrics, not merely a source pattern.
                FILE *log=std::tmpfile();assert(log);
                std::fflush(stderr);const int saved=dup(fileno(stderr));assert(saved>=0);
                assert(dup2(fileno(log),fileno(stderr))>=0);
                {
                    Domain domain(backend,weights,draft,adaptive,true);
                    auto &request=domain.add(legacy_finish?404:403,0,q4_fixture()?40:8);
                    // Five actual q4 observations pass the controller's four
                    // cold samples, without changing its learning thresholds.
                    for(int step=0;step<(q4_fixture()?15:3);++step)
                        domain.step(request,false,false);
                    if(legacy_finish) {
                        float rate=0.f;DSparkEndState state;
                        assert(request.session->finish(&rate,&state));
                    }
                    request.session.reset(); // HTTP path deliberately omits finish()
                }
                std::fflush(stderr);assert(dup2(saved,fileno(stderr))>=0);close(saved);
                assert(std::fseek(log,0,SEEK_END)==0);const auto bytes=std::ftell(log);assert(bytes>0);
                assert(std::fseek(log,0,SEEK_SET)==0);std::string text(size_t(bytes),'\0');
                assert(std::fread(text.data(),1,text.size(),log)==text.size());std::fclose(log);
                const auto summary=text.find("[ds4-spec-summary]");assert(summary!=std::string::npos);
                assert(text.find("[ds4-spec-summary]",summary+1)==std::string::npos);
                const auto replay=text.find("[ds4-spec-replay]");assert(replay>summary&&replay!=std::string::npos);
                assert(text.find("[ds4-spec-replay]",replay+1)==std::string::npos);
                assert(text.find("available=",replay)!=std::string::npos);
                const auto widths=text.find("[ds4-spec-widths]");assert(widths>summary&&widths!=std::string::npos);
                assert(text.find("[ds4-spec-widths]",widths+1)==std::string::npos);
                assert(text.find(q4_fixture()?"q1=5 q2=0 q3=5 q4=5 q5=0":"q1=1 q2=1 q3=1 q4=0 q5=0",widths)!=std::string::npos);
                const auto costs=text.find("[ds4-spec-width-costs]",widths);assert(costs!=std::string::npos);
                assert(text.find("[ds4-spec-width-costs]",costs+1)==std::string::npos);
                if(q4_fixture()&&paired_confidence){assert(text.find("q4_ms=unknown",costs)==std::string::npos);assert(text.find("q5_ms=unknown",costs)!=std::string::npos);}
                else assert(text.find("q4_ms=unknown q5_ms=unknown",costs)!=std::string::npos);
                assert(text.find("adaptive widths")==std::string::npos); // retired finish-only report
                assert(text.find("engram_wait_ms_per_round=",summary)!=std::string::npos);
                assert(text.find("full_set_ex_wait_ms_per_round=",summary)!=std::string::npos);
                if (draft_block_test) {
                    const std::string proof = "checkpoint=5 effective=" +
                        std::string(std::getenv("LUCE_DS41_DRAFT_BLOCK_SIZE")) + " q_cap="+(q4_fixture()?"4":"3")+" forwards=";
                    const auto at=text.find(proof);assert(at!=std::string::npos);
                    assert(std::strtoull(text.c_str()+at+proof.size(),nullptr,10)>0);
                    if(paired_confidence)assert(text.find("confidence (acceptance fallback)")!=std::string::npos);
                }
                std::fputs(text.c_str(),stderr);
                std::puts("PASS production bridge telemetry and once-only width/cost retirement report (HTTP/legacy)");
            }
            deepseek4_release_runtime_graphs(draft.core);
            free_deepseek4_dspark_drafter(draft);
        }
    }
    deepseek4_release_runtime_graphs(weights);
    weights.shared_hc_mirrors.reset();
    ggml_backend_buffer_free(weights.buf);
    ggml_free(weights.ctx);
    ggml_backend_free(backend);
}
