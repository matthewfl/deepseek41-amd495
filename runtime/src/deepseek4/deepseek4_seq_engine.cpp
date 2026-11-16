#include "adaptive_prefill_policy.h"
#include "request_workspace_readiness.h"
#include "paged_target_feature_storage.h"
#include "paged_workspace_admission.h"
#include "deepseek4_seq_engine.h"

#include "deepseek4_backend.h"
#include "deepseek4_dspark.h"
#include "deepseek4_dspark_session.h"
#include "deepseek4_paged_dspark_target.h"
#include "deepseek4_paged_target.h"
#include "deepseek4_paged_mtp_cohort.h"
#include "deepseek4_paged_mtp.h"
#include "paged_mtp_cohort_graph_inputs.h"
#include "deepseek4_roctx.h"
#include "common/thinking_budget.h"
#include "deepseek4_page_layout.h"
#include "adaptive_paged_policy.h"
#include "adaptive_prefill_stager.h"
#include "common/sampler.h"
#include "common/pinned_graph_metadata.h"
#include "common/host_heap.h"
#if defined(GGML_USE_HIP)
#include "adaptive_mixed_registry.h"
#include "ggml-cuda-eager-replay.h"
#endif

#include <algorithm>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <cstring>

namespace luce::common {

namespace {
std::vector<PagedKvTensor> ds4_paged_kv_planes(const DeepSeek4PagedCache & cache) {
    std::vector<PagedKvTensor> planes;
    for (const auto & layer : cache.layers) {
        if (!layer.ratio) continue;
        for (ggml_tensor * tensor : {layer.comp_kv, layer.index_comp_kv}) {
            if (tensor) planes.push_back({tensor, 0,
                (DS4_PAGE_TOKENS / layer.ratio) * tensor->nb[1]});
        }
    }
    return planes;
}
} // namespace

struct DeepSeek4SeqEngine::MtpSlot {
    ThinkingBudget budget;
    std::optional<DSparkSpecSampling> sampler;
    std::shared_ptr<DeepSeek4PagedDSparkTarget> target;
    std::shared_ptr<DeepSeek4PagedMtpCohortTarget> cohort_target;
    std::unique_ptr<DSparkTargetSession> session;
    int32_t pending = -1;
};

void DeepSeek4SeqEngine::reclaim_feature_headroom(size_t allocation_bytes) {
    const auto watermark=b_.w_.admitted_paged_feature_headroom;
    if (!adaptive_paged_ || !watermark) return;
    if(!deepseek4_make_room_paged_gathered(
            b_.w_,b_.paged_cache_,allocation_bytes)) throw std::bad_alloc();
}

bool DeepSeek4SeqEngine::mtp_configured() const {
    return adaptive_paged_ && b_.spec_enabled_ && bool(b_.spec_drafter_);
}

DeepSeek4SeqEngine::MtpSlot &DeepSeek4SeqEngine::ensure_mtp_slot(const StepInput &input, bool cohort) {
    auto & state = mtp_slots_.at(size_t(input.slot));
    auto & slot = slots_.slot(input.slot);
    const auto capture = paged_target_capture_plan();
    if (!state) {
        reclaim_feature_headroom(paged_feature_product(paged_feature_product(
            capture.window_rows,capture.layer_ids.size()*size_t(b_.w_.n_embd)),sizeof(float)));
        if (!cohort && !mtp_round_scratch_)
            mtp_round_scratch_ = allocate_paged_feature_owner(b_.backend_,
                b_.w_.adaptive_runtime->owner_metadata_pool(),
                DeepSeek4PagedTargetRound::scratch_bytes(b_.w_, b_.paged_cache_, capture.layer_ids.size()));
        state = std::make_unique<MtpSlot>();
        if (cohort)
            state->cohort_target = std::make_shared<DeepSeek4PagedMtpCohortTarget>(slots_, input.slot);
        else
            state->target = std::make_shared<DeepSeek4PagedDSparkTarget>(b_.backend_, b_.cfg_.device.gpu,
                b_.w_, b_.paged_cache_, slots_, input.slot, capture.layer_ids, mtp_round_scratch_,
                [runtime = b_.w_.adaptive_runtime] { runtime->poison_inference(); });
        if (!target_windows_.at(size_t(input.slot)).owner)
            target_windows_.at(size_t(input.slot)) = allocate_paged_target_feature_window(
                b_.backend_, b_.w_.adaptive_runtime->owner_metadata_pool(), capture.window_rows,
                capture.layer_ids.size() * size_t(b_.w_.n_embd));
        b_.w_.adaptive_runtime->begin_sample_request(adaptive_request_hash_.at(size_t(input.slot)),
                                                    uint64_t(slot.original_prompt_len));
        if (slot.sampler.needs_logit_processing()) {
            state->sampler.emplace();
            state->sampler->cfg = slot.sampler;
            state->sampler->rng = &slot.rng;
        }
        const DSparkHostScratchGeometry scratch_geometry{size_t(b_.w_.n_embd),
                                                       size_t(b_.spec_drafter_->block_size),
                                                       capture.layer_ids.size(), size_t(b_.w_.n_vocab),
                                                       size_t(slots_.max_context()), bool(state->sampler)};
        auto scratch_owner = allocate_paged_feature_owner(b_.backend_,
            b_.w_.adaptive_runtime->owner_metadata_pool(), scratch_geometry.bytes());
        auto host_scratch = scratch_geometry.bind(scratch_owner->data(), scratch_owner->size(), scratch_owner);
        if (state->sampler) {
            state->sampler->bind_history(host_scratch.history,
                {slot.sample_history.data(),slot.sample_history.size()});
            state->sampler->append_history(input.token);
        }
        state->session = std::make_unique<DSparkTargetSession>(DSparkTargetSessionOptions{
            b_.backend_, b_.cfg_.device.gpu, b_.w_, *b_.spec_drafter_,
            cohort ? std::static_pointer_cast<DSparkTargetOperations>(state->cohort_target)
                   : std::static_pointer_cast<DSparkTargetOperations>(state->target),
            // Session lifetime follows its remaining context. The scheduler's
            // iteration cap is applied by step(), and can change next round.
            slot.cur_pos, input.token, slots_.max_context() - slot.cur_pos, state->budget,
            target_windows_.at(size_t(input.slot)), state->sampler ? &*state->sampler : nullptr, {}, std::move(host_scratch)});
        if (!state->session->initialize(target_features_.at(size_t(input.slot))))
            throw std::runtime_error("DeepSeek4 MTP feature initialization failed");
        // The session copied or adopted its writable mapping. Release an old
        // immutable prefix alias and publish current interval metadata.
        target_features_.at(size_t(input.slot)) = state->session->feature_tail();
        state->pending = input.token;
    }
    if (bool(state->cohort_target) != cohort)
        throw std::logic_error("DeepSeek4 MTP target protocol changed during a request");
    return *state;
}

SeqEngine::DecodeOutput DeepSeek4SeqEngine::step_mtp(const StepInput &input) {
    auto &state = ensure_mtp_slot(input, false);
    auto &slot = slots_.slot(input.slot);
    if (state.pending != input.token || !state.session->can_step())
        throw std::logic_error("DeepSeek4 MTP pending token/session lifecycle mismatch");
    const auto round = state.session->step(input.max_new_tokens, input.allow_speculation);
    if (!round.progress.ok || round.emitted_tokens.empty() || !state.target || state.target->poisoned())
        throw std::runtime_error("DeepSeek4 MTP target round failed");
    state.pending = round.pending_token;
    target_features_.at(size_t(input.slot)) = state.session->feature_tail();
    // TargetRound may have appended a new private page. Keep the ordinary AR
    // mirror current for a later q1 fallback without replaying target work.
    PagedKvSequenceSnapshot snapshot;
    if (pool_.sequence(slot.handle, snapshot) != PagedKvStatus::Ok)
        throw std::logic_error("DeepSeek4 MTP lost slot page table");
    std::fill_n(host_tables_.data() + size_t(input.slot) * stride_, stride_, -1);
    for (size_t i = 0; i < snapshot.block_table.size(); ++i)
        if (!set_block(input.slot, int(i), int32_t(snapshot.block_table[i])))
            throw std::logic_error("DeepSeek4 MTP page table exceeds context stride");
    DecodeOutput output;
    output.slot = input.slot;
    output.token = round.emitted_tokens.back();
    output.committed_tokens.assign(round.emitted_tokens.begin(), round.emitted_tokens.end() - 1);
    output.spec_accepted = round.accepted;
    output.spec_proposed = round.proposed;
    return output;
}

struct DeepSeek4SeqEngine::MtpCohortScratch {
    std::array<std::shared_ptr<PinnedGraphMetadata>,4> rollback;
    std::shared_ptr<PinnedGraphMetadata> lanes, journal;
};

bool DeepSeek4SeqEngine::cohort_mtp_configured() const {
    return mtp_configured() && slots_.slot_count()==4 &&
        b_.w_.admitted_cohort_rows>=12 && b_.w_.admitted_cohort_context>0;
}
bool DeepSeek4SeqEngine::cohort_mtp_eligible(const std::vector<StepInput> &inputs) const {
    if (!cohort_mtp_configured() || inputs.empty() || inputs.size()>4) return false;
    for (const auto &input:inputs) {
        if (input.slot<0 || input.slot>=slots_.slot_count() || input.max_new_tokens<1 ||
            slot_has_images_.at(size_t(input.slot))) return false;
        const int position=slots_.slot(input.slot).cur_pos;
        const int width=input.allow_speculation?std::min(3,input.max_new_tokens):1;
        if (position<0 || uint64_t(position)<b_.w_.admitted_cohort_min_context ||
            uint64_t(position)+width>b_.w_.admitted_cohort_context) return false;
    }
    return true;
}

std::vector<SeqEngine::DecodeOutput> DeepSeek4SeqEngine::step_mtp_cohort(
        const std::vector<StepInput> &inputs) {
    using Clock=std::chrono::steady_clock;
    const auto started=Clock::now();
    if (!cohort_mtp_eligible(inputs)) throw std::logic_error("unadmitted DeepSeek4 MTP cohort");
    const DeepSeek4ProfilerRegion profile(slots_.slot(inputs.front().slot).cur_pos);
    const DeepSeek4RoctxRange range("ds41.mtp.cohort",
        {InferencePhase::Batched,int(inputs.size()),0,b_.w_.n_layer,b_.cfg_.device.gpu});
    const auto capture=paged_target_capture_plan();
    const size_t columns=capture.layer_ids.size()*size_t(b_.w_.n_embd);
    auto runtime=b_.w_.adaptive_runtime;
    const auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(b_.backend_));
    const auto journal_bytes=runtime->owner_freeze_journal_bytes();
    if (capture.layer_ids.empty() || !journal_bytes || b_.w_.n_layer<1 ||
        journal_bytes%size_t(b_.w_.n_layer)) throw std::logic_error("cohort capture/journal geometry");
    const PagedMtpCohortLaneLayout lane_layout(b_.w_.n_embd,b_.w_.n_vocab,columns,stride_);
    const PagedMtpCohortJournalLayout journal_layout(journal_bytes);
    std::shared_ptr<DeepSeek4PagedMtpCohort> cohort;
    try {
        if (!mtp_cohort_scratch_) {
            auto scratch=std::make_unique<MtpCohortScratch>();
            const auto pool=runtime->owner_metadata_pool();
            for (auto &arena:scratch->rollback) arena=allocate_paged_feature_owner(b_.backend_,pool,
                DeepSeek4PagedMtpRollback::required_bytes(b_.paged_cache_,3));
            scratch->lanes=allocate_paged_feature_owner(b_.backend_,pool,lane_layout.bytes);
            scratch->journal=allocate_paged_feature_owner(b_.backend_,pool,journal_layout.bytes);
            mtp_cohort_scratch_=std::move(scratch);
        }
        const auto arena=[](const std::shared_ptr<PinnedGraphMetadata> &owner) {
            return PagedMtpCohortArena{owner->data(),owner->mapped_device_data(),owner->size(),owner};
        };
        DeepSeek4PagedMtpCohort::Options options;
        options.backend=b_.backend_;options.cache=&b_.paged_cache_;options.slots=&slots_;
        options.embedding=b_.w_.n_embd;options.vocabulary=b_.w_.n_vocab;options.feature_columns=columns;
        options.embed=[this](const int32_t *tokens,int count,float *out) {return b_.w_.embedder.embed(tokens,count,out);};
        for (size_t i=0;i<4;++i) options.rollback_arenas[i]=arena(mtp_cohort_scratch_->rollback[i]);
        options.lane_arena=arena(mtp_cohort_scratch_->lanes);
        options.journal_arena=arena(mtp_cohort_scratch_->journal);
        options.journal_bytes=journal_bytes;
        options.begin_observations=[runtime,stream](const auto &manifest,void *backup,size_t bytes,std::shared_ptr<void> owner) {
            return runtime->begin_paged_cohort(stream,manifest,std::move(owner),backup,bytes);
        };
        auto journal_owner=mtp_cohort_scratch_->journal;
        options.commit_observations=[runtime,stream,journal_owner,journal_layout,journal_bytes](const auto &manifest,const auto &prefixes) {
            auto *base=static_cast<unsigned char *>(journal_owner->data());
            return runtime->commit_paged_cohort_journal(stream,manifest,prefixes.data(),manifest.slots,
                reinterpret_cast<uint64_t *>(base+journal_layout.images),journal_bytes*manifest.rows,
                reinterpret_cast<uint64_t *>(base+journal_layout.merged),journal_bytes,journal_owner);
        };
        options.discard_observations=[] {}; // The owning lease restores its backup after the KV fence.
        options.poison=[runtime] {runtime->poison_inference();};
        cohort=std::make_shared<DeepSeek4PagedMtpCohort>(std::move(options));
        std::array<PagedMtpCohortSlot,4> members{};
        std::array<std::vector<int32_t>,4> proposals;
        std::array<uint8_t,12> want_logits{};
        bool full_logits=false;
        size_t total_rows=0;
        for (size_t i=0;i<inputs.size();++i) {
            const auto &input=inputs[i];
            if (!input.allow_speculation) mtp_slots_.at(size_t(input.slot)).reset();
            auto &state=ensure_mtp_slot(input,true);
            if (state.pending!=input.token || !state.session->can_step())
                throw std::logic_error("cohort pending token/session mismatch");
            DSparkTargetProposal proposal;
            if (!state.session->prepare(std::min(3,input.max_new_tokens),input.allow_speculation,proposal))
                throw std::runtime_error("cohort proposal failed");
            const auto &slot=slots_.slot(input.slot);
            if (proposal.position!=slot.cur_pos || proposal.tokens.empty() || proposal.tokens.size()>3)
                throw std::logic_error("cohort proposal interval mismatch");
            members[i]={input.slot,slot.handle.generation,adaptive_request_hash_.at(size_t(input.slot)),
                uint64_t(proposal.position),uint32_t(proposal.tokens.size()),slot.serving_profile};
            std::fill_n(want_logits.begin()+total_rows,proposal.tokens.size(),uint8_t(proposal.want_full_logits));
            total_rows+=proposal.tokens.size();full_logits|=proposal.want_full_logits;
            proposals[i]=std::move(proposal.tokens);
        }
        const auto manifest=PagedMtpCohortRows::make(members.data(),inputs.size(),slots_.max_context());
        if (!cohort->begin(manifest,proposals)) throw std::runtime_error("cohort reservation failed");
        for (const auto &input:inputs)
            if (!mtp_slots_.at(size_t(input.slot))->cohort_target->bind(cohort))
                throw std::runtime_error("cohort request binding failed");
        DeepSeek4PagedCohortGraphInputs graph;
        graph.snapshots=cohort->state_snapshots();graph.active_transaction=cohort->observation_lease();
        graph.journal_owner=journal_owner;
        graph.journal_host=reinterpret_cast<unsigned char *>(cohort->journal_images());
        graph.journal_device=static_cast<unsigned char *>(journal_owner->mapped_device_data())+journal_layout.images;
        graph.journal_bytes=journal_bytes*manifest.rows;graph.journal_layer_bytes=journal_bytes/size_t(b_.w_.n_layer);
        std::vector<float> unused;std::vector<int32_t> argmax;
        DeepSeek4StepTelemetry telemetry;
        if (!deepseek4_paged_cohort_step(b_.backend_,b_.cfg_.device.gpu,b_.w_,b_.paged_cache_,
            cohort->embeddings(),cohort->tokens(),cohort->positions(),cohort->slots(),uint32_t(cohort->rows()),
            cohort->block_tables(),stride_,false,want_logits.data(),unused,argmax,nullptr,nullptr,&telemetry,
            cohort->verification_logits(),size_t(12)*b_.w_.n_vocab,&capture.layer_ids,
            cohort->verification_features(),size_t(12)*columns,graph) ||
            !cohort->publish_evaluated(argmax.data(),argmax.size(),full_logits))
            throw std::runtime_error("cohort target evaluation failed");
        std::vector<DecodeOutput> outputs;
        outputs.reserve(inputs.size());
        std::vector<DSparkTargetSessionRound> rounds;
        rounds.reserve(inputs.size());
        for (const auto &input:inputs) {
            auto &state=*mtp_slots_.at(size_t(input.slot));
            auto round=state.session->complete();
            if (!round.progress.ok || round.emitted_tokens.empty() || round.emitted_tokens.size()>size_t(input.max_new_tokens))
                throw std::runtime_error("cohort acceptance failed");
            rounds.push_back(std::move(round));
        }
        if (!cohort->finalize() || cohort->poisoned()) throw std::runtime_error("cohort publication failed");
        for (size_t i=0;i<inputs.size();++i) {
            const auto &input=inputs[i];const auto &round=rounds[i];
            auto &state=*mtp_slots_.at(size_t(input.slot));
            state.pending=round.pending_token;
            target_features_.at(size_t(input.slot))=state.session->feature_tail();
            PagedKvSequenceSnapshot snapshot;
            if (pool_.sequence(slots_.slot(input.slot).handle,snapshot)!=PagedKvStatus::Ok)
                throw std::logic_error("cohort lost committed page table");
            std::fill_n(host_tables_.data()+size_t(input.slot)*stride_,stride_,-1);
            for (size_t block=0;block<snapshot.block_table.size();++block)
                if (!set_block(input.slot,int(block),int32_t(snapshot.block_table[block])))
                    throw std::logic_error("cohort committed table exceeds stride");
            DecodeOutput output;output.slot=input.slot;output.token=round.emitted_tokens.back();
            output.committed_tokens.assign(round.emitted_tokens.begin(),round.emitted_tokens.end()-1);
            output.spec_accepted=round.accepted;output.spec_proposed=round.proposed;
            outputs.push_back(std::move(output));
        }
        const char *timing=std::getenv("LUCE_DS4_TIMING");
        if (timing && *timing && std::strcmp(timing,"0")) {
            log_deepseek4_step_telemetry("paged-mtp-cohort",int(manifest.rows),1,
                std::chrono::duration<double>(Clock::now()-started).count(),telemetry);
            size_t emitted=0,accepted=0,proposed=0;
            for (const auto &round:rounds) {
                emitted+=round.emitted_tokens.size();accepted+=round.accepted;proposed+=round.proposed;
            }
            std::fprintf(stderr,"[ds41-mtp-cohort] streams=%zu verify_rows=%zu emitted=%zu proposed=%zu accepted=%zu wall_ms=%.3f\n",
                inputs.size(),manifest.rows,emitted,proposed,accepted,
                std::chrono::duration<double,std::milli>(Clock::now()-started).count());
            if (++timed_steps_%32==1) {
                ggml_cuda_eager_replay_stats replay{};
                const bool available=ggml_backend_cuda_eager_replay_get_stats(b_.backend_,&replay);
                std::fprintf(stderr,"[ds41-mtp-cohort-execution] replay_available=%d captures=%llu replays=%llu fallbacks=%llu last_fallback=%s\n",
                    int(available),(unsigned long long)replay.captures,(unsigned long long)replay.replays,
                    (unsigned long long)replay.fallbacks,replay.last_fallback);
            }
        }
        return outputs;
    } catch (...) {
        if (cohort) cohort->cancel();
        // complete() may already have advanced request-local CPU state. Retire
        // every affected session; no failed cohort returns scheduler outputs.
        for (const auto &input:inputs) mtp_slots_.at(size_t(input.slot)).reset();
        throw;
    }
}

DeepSeek4SeqEngine::DeepSeek4SeqEngine(
        DeepSeek4Backend & backend, PagedKvPool & pool, int max_ctx,
        uint32_t table_stride)
    : prefix_store_(backend.w_.adaptive_runtime?backend.w_.adaptive_runtime->owner_metadata_pool()->resource():std::pmr::get_default_resource()),
      displaced_prefix_store_(backend.w_.adaptive_runtime?backend.w_.adaptive_runtime->owner_metadata_pool()->resource():std::pmr::get_default_resource()),
      b_(backend), pool_(pool), slots_(pool, max_ctx),
      // Adaptive cache migration invalidates tensor addresses. Its legacy
      // pageable offloader is disabled and must not retain stale plane pointers.
      offload_(slots_, pool, backend.backend_, backend.w_.adaptive_runtime
          ? std::vector<PagedKvTensor>{} : ds4_paged_kv_planes(backend.paged_cache_)),
      stride_(table_stride),
      host_tables_((size_t)pool.max_sequences() * table_stride, -1),
      reserve_growth_((size_t)pool.max_sequences(), 0),
      slot_has_images_((size_t)pool.max_sequences(), 0) {
    adaptive_paged_=bool(b_.w_.adaptive_runtime);
    if(adaptive_paged_) {
        if (!plan_deepseek4_paged_pool_blocks(uint32_t(max_ctx),pool.max_sequences(),
                b_.cfg_.kv_pool_tokens>0?uint64_t(b_.cfg_.kv_pool_tokens):0,paged_block_limit_))
            throw std::invalid_argument("invalid dynamic paged capacity limit");
        if(pool.max_sequences()>4 || b_.moe_hybrid_)
            throw std::invalid_argument("adaptive paged profile supports local 1..4 slots");
#if defined(GGML_USE_HIP)
        b_.w_.adaptive_runtime->initialize_paged_journal();
        // One reusable numerical transport mapping for the entire admitted
        // five-row gathered profile. Book actual physical pages before mmap.
        if(b_.w_.n_vocab<=0||b_.w_.n_embd<=0||
           size_t(b_.w_.n_vocab)>size_t(-1)/20||size_t(stride_)>size_t(-1)/20)
            throw std::invalid_argument("adaptive gathered transport geometry");
        const size_t embed_bytes=size_t(b_.w_.n_embd)*5*sizeof(float);
        const size_t logit_bytes=size_t(b_.w_.n_vocab)*5*sizeof(float);
        const size_t table_bytes=size_t(stride_)*5*sizeof(int32_t);
        const long native_page=::sysconf(_SC_PAGESIZE);
        if(native_page<=0)throw std::runtime_error("adaptive transport page geometry unavailable");
        const size_t page=size_t(native_page);
        if(table_bytes>size_t(-1)-(page-1)||embed_bytes>size_t(-1)-logit_bytes||
           embed_bytes+logit_bytes>size_t(-1)-table_bytes-(page-1))throw std::bad_alloc();
        const size_t bytes=(embed_bytes+logit_bytes+table_bytes+page-1)/page*page;
        auto ticket=ggml_backend_cuda_reserve_workspace(b_.backend_,bytes,ggml_cuda_workspace_kind::HostGraphBuffer);
        adaptive_transport_=PinnedGraphMetadata::create(b_.w_.adaptive_runtime->owner_metadata_pool(),bytes,std::move(ticket));
        auto*data=static_cast<char*>(adaptive_transport_->data());
        adaptive_embeddings_=reinterpret_cast<float*>(data);
        adaptive_logits_=reinterpret_cast<float*>(data+embed_bytes);
        adaptive_tables_=reinterpret_cast<int32_t*>(data+embed_bytes+logit_bytes);
        adaptive_logits_capacity_=logit_bytes/sizeof(float);
        // Select bulk staging from admitted physical workspace capabilities;
        // dense serving must not silently process large prompts one row at a time.
        auto bank=b_.mandatory_workspace_bank();
        constexpr unsigned prerequisites=MandatoryWorkspaceBank::PoolPhysical|
            MandatoryWorkspaceBank::GraphPhysical|MandatoryWorkspaceBank::ReceiptLoans|
            MandatoryWorkspaceBank::OpaquePlatform;
        adaptive_bulk_prefill_=bank && adaptive_transport_ && b_.cfg_.paged_attention &&
            ds41_adaptive_context_supported(max_ctx) &&
            (bank->snapshot().coverage&prerequisites)==prerequisites;
        if (!adaptive_bulk_prefill_ && b_.cfg_.prefill_mode == PrefillAttentionMode::Dense) {
            throw std::runtime_error(std::string(
                "adaptive dense serving requires admitted bulk-prefill workspace; "
                "refusing silent token-at-a-time prompt processing: ") +
                (bank ? b_.qualified_workspace_profile().reason : "no workspace bank"));
        }
        if(adaptive_bulk_prefill_){
            bank->set_coverage(bank->snapshot().coverage|
                MandatoryWorkspaceBank::StagerPhysical|MandatoryWorkspaceBank::DecodePhysical);
            if(!bank->ready_for_staging())
                throw std::runtime_error(bank->staging_block_reason());
            // The admitted ceiling is a memory bound, not a replacement for
            // the user's --chunk limit. Smaller chunks remain within the
            // already admitted workspace and are needed at long contexts.
            if (b_.cfg_.chunk > 0)
                b_.w_.admitted_prefill_max_rows = std::min(
                    b_.w_.admitted_prefill_max_rows, b_.cfg_.chunk);
            adaptive_stager_ = AdaptivePrefillStager::create(
                b_.w_.adaptive_runtime->owner_metadata_pool(), bank, b_.backend_,
                b_.cfg_.device.gpu, b_.w_, max_ctx,
                [this] { enter_prefill_phase(); });
            if (b_.w_.admitted_prefill_cohort_members >= 4 &&
                b_.w_.admitted_prefill_cohort_history >= 131072 &&
                adaptive_prefill_cohort_rows_supported(b_.w_.admitted_prefill_cohort_member_rows) && max_ctx == 401408) {
                auto metadata=b_.w_.adaptive_runtime->owner_metadata_pool();
                adaptive_prefill_cohort_=pinned_shared_owner<AdaptivePrefillCohortCoordinator>(
                    metadata,metadata,bank,b_.backend_,b_.cfg_.device.gpu,b_.w_,
                    [this]{deepseek4_evict_paged_gathered_graphs(b_.paged_cache_);});
            }
        }

#else
        throw std::invalid_argument("adaptive paged profile requires HIP");
#endif
    }
}
bool DeepSeek4SeqEngine::ensure_paged_capacity(uint64_t required_blocks,int producer_slot,uint64_t producer_request) {
    if (!adaptive_paged_ || required_blocks<=pool_.physical_block_count()) return true;
    if (required_blocks>paged_block_limit_) return false;
    // Geometric growth amortizes migration. Context capacity and all existing
    // page IDs stay fixed; only graph borrowers and backing buffers change.
    const uint32_t target=uint32_t(std::min<uint64_t>(paged_block_limit_,
        std::max<uint64_t>(required_blocks,uint64_t(pool_.physical_block_count())*2)));
    if(b_.w_.admitted_paged_pool_bytes) {
        if(!workspace_control_boundary() || service_workspace_abort()!=WorkspaceReadiness::ready)return false;
        if(!b_.workspace_growth_pending()) {
            workspace_growth_owner_slot_=producer_slot;
            workspace_growth_owner_generation_=producer_slot>=0?adaptive_slot_generation_[size_t(producer_slot)]:0;
            workspace_growth_owner_request_=producer_request;
        }
        workspace_wait_=b_.resize_paged_workspace(target);
        if(!b_.workspace_growth_pending()) {
            workspace_growth_owner_slot_=-1;workspace_growth_owner_generation_=0;workspace_growth_owner_request_=0;
        }
        if(workspace_wait_!=WorkspaceReadiness::ready)return false;
    } else {
        ggml_backend_synchronize(b_.backend_);
        deepseek4_release_runtime_graphs(b_.w_);
        try {if(!resize_deepseek4_paged_cache(b_.backend_,b_.w_,target,b_.paged_cache_))return false;}
        catch(const std::bad_alloc &){return false;}
    }
    std::fprintf(stderr,"[ds41-kv-growth] physical_blocks=%u limit_blocks=%u bytes=%llu\n",
        target,paged_block_limit_,(unsigned long long)b_.paged_cache_.plan.total_persistent_bytes);
    return true;
}

void DeepSeek4SeqEngine::trim_idle_paged_capacity() {
    if (!adaptive_paged_ || has_active_requests()) return;
    if(b_.workspace_growth_pending())return;
    // Never move live page IDs. Retained prefix leases determine the physical
    // high-water mark; dropping a cold lease makes its tail reclaimable.
    constexpr uint64_t quantum=64; // 8192-token allocation chunks
    const uint64_t minimum=pool_.minimum_physical_blocks();
    const uint32_t target=uint32_t(std::min<uint64_t>(paged_block_limit_,
        std::max<uint64_t>(quantum,(minimum+quantum-1)/quantum*quantum)));
    if (uint64_t(target)*2>pool_.physical_block_count()) return;
    try {
        ggml_backend_synchronize(b_.backend_);
        deepseek4_release_runtime_graphs(b_.w_);
        // Demand-funded KV never starts a new asynchronous transaction from
        // cleanup. Idle compaction may be retried at a normal control boundary.
        if(b_.w_.admitted_paged_pool_bytes)return;
        if(resize_deepseek4_paged_cache(b_.backend_,b_.w_,target,b_.paged_cache_))
            std::fprintf(stderr,"[ds41-kv-shrink] physical_blocks=%u retained_page_floor=%llu bytes=%llu\n",
                target,(unsigned long long)minimum,(unsigned long long)b_.paged_cache_.plan.total_persistent_bytes);
    } catch (const std::exception &error) {
        // Idle retirement also runs from admission-scope cleanup: optional
        // shrinking must not throw through a destructor on metadata OOM.
        std::fprintf(stderr,"[ds41-kv-shrink] deferred=%s\n",error.what());
    }
}

bool DeepSeek4SeqEngine::has_active_requests() const {
    // A cancelled slot can leave a child owning GPU buffers until its fence retires.
    if (staged_pass_ || (adaptive_stager_ && adaptive_stager_->waiting_for_retired_payloads())) return true;
    for (int slot = 0; slot < slots_.slot_count(); ++slot)
        if (slots_.is_active(slot)) return true;
    return false;
}

DeepSeek4SeqEngine::~DeepSeek4SeqEngine() {
    // The backend still owns streams/weights here. Destruction must fence
    // even if a direct caller abandoned active slots without retiring them.
    if(adaptive_paged_) {
        for(int i=0;i<slots_.slot_count();++i)if(slots_.is_active(i))retire(i);
        release_adaptive_activity_if_idle();
        // Drop all checkpoint page/state owners while the backend's pool and
        // workspace provider are still alive. Backend teardown resets this
        // engine before free_deepseek4_paged_cache() or any cache reallocation.
        ggml_backend_synchronize(b_.backend_);
        prefix_store_.clear();
        displaced_prefix_store_.clear();
        for(auto &event:prefix_events_)event={};
    }
}
void DeepSeek4SeqEngine::release_adaptive_activity_if_idle() {
    if(!adaptive_paged_)return;
    bool active=false;
    for(int i=0;i<slots_.slot_count();++i)active|=slots_.is_active(i);
    adaptive_activity_.release_if_idle(active,[this]{
        ggml_backend_synchronize(b_.backend_);
        mtp_round_scratch_.reset();
        trim_idle_paged_capacity();
        // Cached cohort graphs retain slices of this one admitted owner bank.
        // Reuse it across idle periods rather than allocating a second bank
        // while those graph references still keep the first one pinned.
    });
}
size_t DeepSeek4SeqEngine::kv_offload_capacity() const {
    // Pageable offload is not admitted in the adaptive profile. Pressure
    // cancellation/reload retains its explicit failure semantics instead.
    return adaptive_paged_?0:offload_.capacity();
}

bool DeepSeek4SeqEngine::token_is_eos(int32_t token) const {
    return deepseek4_is_eos_tok(token, b_.w_);
}

StepPlanLimits DeepSeek4SeqEngine::step_plan_limits(
        int decode_rows) const {
    if(adaptive_paged_)return ds41_adaptive_paged_limits(slots_.slot_count(),decode_rows);
    // The gathered graph accepts at most six independent sequences. A live
    // decoder owns one row. Concurrent prompts advance four rows per turn;
    // a lone prompt can use all sixteen rows without delaying another request.
    // Each gathered lane reads earlier rows in graph order.
    // Heterogeneous execution keeps one prompt token per lane.
    const int available = std::max(
        0, DEEPSEEK4_MAX_PAGED_SEQUENCES - decode_rows);
    if (b_.moe_hybrid_) return {available, 1, available, 1};
    const int rows = std::max(0, DEEPSEEK4_MAX_GATHERED_ROWS - decode_rows);
    const int sequences = std::min(available, rows);
    int prompt_rows = 4;
    if (decode_rows == 0) {
        int prompts = 0;
        for (int slot = 0; slot < slots_.slot_count(); ++slot) {
            prompts += slots_.is_prefilling(slot);
        }
        if (prompts == 1) prompt_rows = rows;
    }
    return {sequences, prompt_rows, rows, /*prefill_allocation_quantum=*/4};
}

SeqEngine::AdmitResult DeepSeek4SeqEngine::admit(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler) {
    return admit_text_profile(request_id,prompt,sampler,ServingProfile::full);
}

SeqEngine::AdmitResult DeepSeek4SeqEngine::admit_request(uint64_t request,
        const std::vector<int32_t> &prompt,const SamplerCfg &sampler,ServingProfile profile,
        const ImagePromptHandle &images,const PrefixStorePlan *prefix) {
    if(uint64_t(profile)>2 || (profile!=ServingProfile::full && !adaptive_paged_)) {
        AdmitResult result;result.error="unsupported DeepSeek4 serving profile";return result;
    }
    if(images)return admit_images_profile(request,prompt,sampler,images,profile);
    if(prefix && supports_prefix_store())return admit_prefix_profile(request,prompt,sampler,*prefix,profile);
    return admit_text_profile(request,prompt,sampler,profile);
}

SeqEngine::AdmitResult DeepSeek4SeqEngine::admit_text_profile(uint64_t request_id,
        const std::vector<int32_t> &prompt,const SamplerCfg &sampler,ServingProfile profile) {
    AdmitResult result = admit_slot(request_id, prompt, sampler,nullptr,nullptr,profile);
    if (result.status == AdmitResult::Status::admitted &&
        !stage_text_prompt(request_id, result.slot, prompt) &&
        !slots_.is_active(result.slot)) {
        result.status = AdmitResult::Status::failed;
        result.slot = -1;
        result.error = "text prompt could not be staged";
    }
    return result;
}

bool DeepSeek4SeqEngine::stage_text_prompt(
        uint64_t request_id, int slot, const std::vector<int32_t> & prompt) {
    if(adaptive_paged_){
        const int restored = slots_.slot(slot).cur_pos;
        if (!adaptive_bulk_prefill_ || int(prompt.size())-restored < 64) return false;
        int prefix=int(prompt.size())-1;
        const auto ticket=slots_.slot(slot).pending_capture;
        if(ticket.valid()&&ticket.checkpoint.tokens>=6&&prefix-ticket.checkpoint.tokens<6)
            prefix=std::min(prefix,ticket.checkpoint.tokens);
        if(ticket.valid()&&ticket.checkpoint.tokens-restored<6){
            // Skip an optional tiny checkpoint rather than forcing a huge
            // remaining prompt through token-wise gathered prefill.
            auto &event=prefix_events_.at(size_t(slot));
            event.status=PrefixStoreEvent::Status::failed;event.ticket=ticket;
            event.error="bulk prefix checkpoint needs at least six tokens";
            slots_.slot(slot).pending_capture={};
        }
        if(prefix<6||prefix>max_context())return false;
        PendingImage pending;pending.slot=slot;pending.adaptive_bulk=true;
        pending.staged.request_id=request_id;pending.staged.prompt=prompt;pending.staged.prefix=prefix;
        pending.resume_tokens = pending.imported_tokens = pending.staged.done = restored;
        pending.resume_features = target_features_.at(size_t(slot));
        auto seeded = restored ? slots_.append_prefill(slot,prefix-restored)
                               : slots_.seed_restored_prefix(slot,prefix);
        bool ok=seeded.ok&&seeded.rows.size()==size_t(prefix-restored);
        for(size_t i=0;ok&&i<seeded.new_blocks.size();++i)
            ok=set_block(slot,seeded.first_new_block+int(i),seeded.new_blocks[i]);
        if(!ok){retire(slot);return false;}
        try{pending_images_.push_back(std::move(pending));}
        catch(...){retire(slot);throw;}
        return true;
    }
    // Short prompts prefill in the gathered batch; staging pays off once a
    // prompt spans many sixteen-row (one-row on the hybrid path) steps.
    constexpr int kMinStagedTextTokens = 64;
    const int prefix = int(prompt.size()) - 1;
    if (!b_.text_staging_available() || int(prompt.size()) < kMinStagedTextTokens ||
        prompt.size() > size_t(b_.cache_.max_ctx) || staging_in_flight(slot)) {
        return false;
    }
    PendingImage pending;
    pending.slot = slot;
    pending.staged.request_id = request_id;
    pending.staged.prompt = prompt;
    pending.staged.prefix = prefix;
    pending.staged.staging = b_.image_staging_cache(slot);
    if (!pending.staged.staging || !b_.begin_staged_prefill(pending.staged)) {
        return false;  // nothing seeded yet: the gathered prefill still works
    }
    SeqSlotManager::PrefillChunk seeded = slots_.seed_restored_prefix(slot, prefix);
    bool ok = seeded.ok && seeded.rows.size() == size_t(prefix);
    for (size_t i = 0; ok && i < seeded.new_blocks.size(); ++i) {
        ok = set_block(slot, seeded.first_new_block + int(i), seeded.new_blocks[i]);
    }
    if (!ok) {
        retire(slot);  // partially seeded: the request cannot continue
        return false;
    }
    pending_images_.push_back(std::move(pending));
    return true;
}

SeqEngine::AdmitResult DeepSeek4SeqEngine::admit_slot(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler,const PagedKvPrefix *prefix,PagedKvPrefixCopy *copy,ServingProfile profile) {
    using AdmitStatus = AdmitResult::Status;
    if (adaptive_paged_) {
        if (service_workspace_abort()!=WorkspaceReadiness::ready) {
            AdmitResult refused;refused.status=AdmitStatus::busy;
            refused.error="cancelled workspace growth is releasing owners";
            return refused;
        }
        // Preserve an admission opportunity for the queued image that owns a
        // physical transition. Fitting resident work can continue, but another
        // request must not take the final free slot and stop its owner retries.
        if (b_.workspace_growth_pending() && workspace_growth_owner_slot_<0 &&
                workspace_growth_owner_request_ && workspace_growth_owner_request_!=request_id) {
            AdmitResult refused;refused.status=AdmitStatus::busy;
            refused.error="pending image owns workspace admission";
            return refused;
        }
    }
    // Initial admitted bulk profile proves GPU argmax only. Temperature alone
    // is insufficient: penalties/constraints also allocate host sampler work.
    if(adaptive_bulk_prefill_&&sampler.needs_logit_processing()) {
        AdmitResult refused;refused.status=AdmitStatus::failed;
        refused.error="adaptive bulk serving currently supports GPU-argmax sampling without penalties or constraints";
        return refused;
    }
    if(adaptive_paged_)adaptive_activity_.ensure([this]{return b_.acquire_foreground_activity();});
    // Covers rejected/throwing first admissions too; a successful slot keeps
    // the ONE cohort guard until the final retirement has completed on GPU.
    struct AdmissionScope {
        DeepSeek4SeqEngine&engine;
        ~AdmissionScope(){engine.release_adaptive_activity_if_idle();}
    } admission_scope{*this};
#if defined(GGML_USE_HIP)
    if(adaptive_paged_ && service_workspace_abort()!=WorkspaceReadiness::ready) {
        AdmitResult refused;refused.status=AdmitStatus::busy;return refused;
    }
    if(adaptive_paged_ && b_.paged_workspace_growth_blocks_ && workspace_control_boundary()) {
        if(b_.resize_paged_workspace(b_.paged_workspace_growth_blocks_)==WorkspaceReadiness::ready) {
            workspace_growth_owner_slot_=-1;workspace_growth_owner_generation_=0;workspace_growth_owner_request_=0;
        }
    }
    if(adaptive_paged_ && !b_.w_.adaptive_runtime->execution_ready()) {
        // Scheduler admission must remain nonblocking so it can process
        // disconnect/shutdown and retire the cohort that permits reclamation.
        AdmitResult refused;refused.status=AdmitStatus::busy;
        refused.error="expert memory reclamation is draining; admission queued";
        return refused;
    }
#endif
    if(adaptive_paged_ && !prompt.empty() && prompt.size()<=size_t(slots_.max_context()) &&
            pool_.active_sequence_count()<pool_.max_sequences()) {
        const uint64_t page=pool_.block_size();
        const uint64_t prompt_capacity=std::min<uint64_t>(slots_.max_context(),prompt.size()+page);
        uint64_t additional=(prompt_capacity+page-1)/page;
        if(prefix && prefix->valid())additional-=std::min<uint64_t>(additional,prefix->tokens()/page);
        const uint64_t used=pool_.physical_block_count()-pool_.free_block_count();
        // Existing decoders get first claim on next-page reserves. A retained
        // prefix's private tail and checkpoint publication need spare pages too.
        // Include the arriving writer exactly as the following step does.
        // Otherwise a prompt can fit admission but immediately force a second
        // whole-pool migration before its first scheduler step.
        const uint64_t required=luce::deepseek4::paged_writer_capacity(
            used,additional,pool_.active_sequence_count()+1);
        if (!ensure_paged_capacity(std::min<uint64_t>(required,paged_block_limit_),-1,request_id)) {
            AdmitResult refused;refused.status=AdmitStatus::busy;
            refused.error="KV growth awaits physical workspace headroom";
            return refused;
        }
    }
    AdmitResult result = slots_.admit(
        request_id, prompt, sampler,prefix,copy,profile);
    if (result.status != AdmitStatus::admitted) return result;
    if (result.slot < 0 || result.slot >= slots_.slot_count()) {
        result.status = AdmitStatus::failed;
        result.error = "invalid DeepSeek4 serving slot";
        return result;
    }
    if(adaptive_paged_) {
        auto &generation=adaptive_slot_generation_.at(size_t(result.slot));
        if(++generation==0)throw std::overflow_error("adaptive slot generation exhausted");
        adaptive_request_hash_[size_t(result.slot)]=ds41_adaptive_request_hash(
            request_id,generation,unsigned(result.slot),prompt);
    }
    std::fill_n(host_tables_.data() + (size_t)result.slot * stride_,
                stride_, -1);
    if(prefix){
        for(size_t i=0;i<prefix->pages().size();++i){
            const auto page=copy->required()&&i+1==prefix->pages().size()?copy->destination:prefix->pages()[i];
            if(!set_block(result.slot,int(i),int32_t(page))){retire(result.slot);throw std::logic_error("prefix block table bounds");}
        }
    }
    reset_deepseek4_paged_slot(b_.paged_cache_, (uint32_t)result.slot);
    return result;
}

bool DeepSeek4SeqEngine::supports_images() const {
    return b_.image_capable_ && (adaptive_paged_ ? adaptive_bulk_prefill_ : (b_.vision_ && b_.cache_.buf));
}

SeqEngine::AdmitResult DeepSeek4SeqEngine::admit_images(
        uint64_t request_id, const std::vector<int32_t> & prompt,
        const SamplerCfg & sampler, const ImagePromptHandle & images) {
    return admit_images_profile(request_id,prompt,sampler,images,ServingProfile::full);
}
SeqEngine::AdmitResult DeepSeek4SeqEngine::admit_images_profile(uint64_t request_id,
        const std::vector<int32_t> &prompt,const SamplerCfg &sampler,
        const ImagePromptHandle &images,ServingProfile profile) {
    AdmitResult refused;
    refused.status = AdmitResult::Status::failed;
    // Keep image blocks atomic in the image-aware layer-major prefill path.
    // V4.1 attention remains causal. Admission claims a slot, starts the
    // image encode and seeds the slot with every prompt token but the last;
    // later steps prefill that prefix into the slot's staging cache one shared
    // layer-major pass at a time, copy it into the paged slot, and the last
    // (text) token then prefills in the batch, yielding the first sampled
    // token as usual.
    const int prefix = int(prompt.size()) - 1;
    if (!supports_images() || prefix < DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS ||
        prompt.size() > size_t(adaptive_paged_ ? max_context() : b_.cache_.max_ctx)) {
        refused.error = "image support or prompt length is invalid";
        return refused;
    }
    const auto spans=b_.image_spans(images);
    if (!images || !images->matches(prompt) || !vision::valid_image_spans(spans,prompt.size()) ||
        !spans.size || spans.data[spans.size-1].block_end>uint64_t(prefix)) {
        refused.error="image prompt needs whole image blocks followed by a text token";
        return refused;
    }
    if (adaptive_paged_) {
        Ds41WorkspaceDemand encoder;
        encoder.images = true;
        if (!workspace_execution_ready(encoder)) {
            // Encoding materializes vision owners before the bulk stager.
            // Bounded control turns keep a queued image from starving behind
            // a long decoder, while ordinary turns preserve its workspace.
            if (!workspace_control_boundary() ||
                    (has_ready_decoder() && !workspace_growth_service_due_)) {
                refused.status = AdmitResult::Status::busy;
                return refused;
            }
            if (prepare_step_workspace(encoder,false,-1,request_id)!=WorkspaceReadiness::ready) {
                // The scheduler retains this request's stable pending identity.
                // Keep its transition across busy retries; explicit withdrawal
                // invokes cancel_pending_admission before that identity leaves.
                refused.status = AdmitResult::Status::busy;
                return refused;
            }
        }
    }
    // Claim the slot before encoding: a busy pool defers the request and
    // retries it, and encoding first would rerun the encoder on every retry.
    AdmitResult result = admit_slot(request_id, prompt, sampler,nullptr,nullptr,profile);
    if (result.status != AdmitResult::Status::admitted) return result;
    if (staging_in_flight(result.slot)) {
        // The slot's staging cache still belongs to a pass in flight (its
        // previous request retired mid-pass): retry after the pass.
        retire(result.slot);
        result.status = AdmitResult::Status::busy;
        result.slot = -1;
        result.error = "image staging cache is still in use";
        return result;
    }
    PendingImage pending;
    pending.slot = result.slot;
    pending.staged.images = images;
    pending.staged.request_id = request_id;
    pending.staged.prompt = prompt;
    pending.staged.prefix = prefix;
    pending.adaptive_bulk = adaptive_paged_;
    pending.staged.staging = adaptive_paged_ ? nullptr : b_.image_staging_cache(result.slot);
    std::string error;
    bool ok = b_.encode_image_request(prompt, images, error) &&
              (adaptive_paged_ || (pending.staged.staging && b_.begin_staged_prefill(pending.staged)));
    SeqSlotManager::PrefillChunk seeded;
    if (ok) {
        seeded = slots_.seed_restored_prefix(result.slot, prefix);
        ok = seeded.ok && seeded.rows.size() == size_t(prefix);
    }
    for (size_t i = 0; ok && i < seeded.new_blocks.size(); ++i) {
        ok = set_block(result.slot, seeded.first_new_block + int(i), seeded.new_blocks[i]);
    }
    if (!ok) {
        b_.cancel_image_encode(*images);
        retire(result.slot);
        refused.error = !error.empty() ? error : !pending.staged.error.empty() ? pending.staged.error
            : "image request could not be staged";
        return refused;
    }
    slot_has_images_[size_t(result.slot)] = 1;
    pending_images_.push_back(std::move(pending));
    return result;
}

DeepSeek4SeqEngine::PendingImage * DeepSeek4SeqEngine::pending_image(int slot) {
    for (auto & pending : pending_images_) {
        if (pending.slot == slot) return &pending;
    }
    return nullptr;
}

bool DeepSeek4SeqEngine::staging_in_flight(int slot) const {
    if (!staged_pass_) return false;
    for (const auto & member : staged_pass_->members) {
        if (member.slot == slot) return true;
    }
    return false;
}

namespace {
constexpr int kHybridStagedRowsWithDecode = 1024;
constexpr int kHybridStagedRowsWithoutDecode = 2048;
}  // namespace

const DeepSeek4SeqEngine::PendingImage * DeepSeek4SeqEngine::pending_image(int slot) const {
    for (const auto &pending : pending_images_)
        if (pending.slot == slot) return &pending;
    return nullptr;
}

void DeepSeek4SeqEngine::advance_pending_images(bool decoding, bool idle) {
    if(adaptive_bulk_prefill_){advance_adaptive_bulk(decoding);return;}
    if (b_.staged_text_uses_chunks()) {
        // Heterogeneous placement: stage one bounded chunk of the oldest
        // pending text prompt per step, so live decoders wait for at most
        // one chunk rather than the whole prompt.
        for (auto & pending : pending_images_) {
            DeepSeek4StagedPrefill & staged = pending.staged;
            if (staged.images || staged.finished() || !staged.staging) continue;
            std::string error;
            const auto t0 = std::chrono::steady_clock::now();
            const int before = staged.done;
            // Each heterogeneous chunk pays a large fixed cost (every cold
            // expert's weights are read once per call), so chunks stay wide:
            // measured 306 rows in 3.2 s against 1842 rows in 7.7 s.
            if (!b_.run_staged_text_chunk(
                    staged, decoding ? kHybridStagedRowsWithDecode
                                     : kHybridStagedRowsWithoutDecode, error)) {
                // Intentionally terminal: the slot already holds the prompt
                // as seeded rows, and a failure of this path (scratch or
                // expert allocation) would most likely recur in the gathered
                // prefill of the same rows. The request fails cleanly and its
                // slot is released.
                staged.error = error.empty() ? "staged text prefill failed" : error;
            } else if (staged.done >= staged.prefix) {
                std::fprintf(stderr, "[deepseek4] staged text prefill slot %d: %d rows, last chunk %d rows %.0f ms\n",
                             pending.slot, staged.prefix, staged.done - before,
                             std::chrono::duration<double, std::milli>(
                                 std::chrono::steady_clock::now() - t0).count());
            }
            prefill_service_us_ += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
                std::chrono::steady_clock::now()-t0).count());
            break;
        }
    }
    if (!staged_pass_ && !pending_images_.empty()) {
        std::vector<DeepSeek4StagedPrefill *> items;
        std::vector<int> slots;
        // Image blocks take the budget first: a long text prompt must not
        // hold co-pending image staging back for its whole prefill.
        for (int text = 0; text < 2; ++text) {
            for (auto & pending : pending_images_) {
                if (pending.staged.finished() || bool(pending.staged.images) == bool(text)) continue;
                if (text && b_.staged_text_uses_chunks()) continue;
                items.push_back(&pending.staged);
                slots.push_back(pending.slot);
            }
        }
        auto staged = std::make_unique<StagedPass>();
        std::vector<int> rows;
        if (items.empty()) {
            // Nothing for the shared pass this step.
        } else if (b_.begin_staged_pass(items, decoding ? DS4_STAGED_PREFILL_ROWS_PER_STEP
                                                        : DS4_STAGED_PREFILL_ROWS_WITHOUT_DECODE,
                                        staged->pass, rows)) {
            for (size_t k = 0; k < items.size(); ++k) {
                if (rows[k] > 0) staged->members.push_back(
                    {slots[k], items[k]->images, items[k]->request_id, rows[k]});
            }
            staged->started = std::chrono::steady_clock::now();
            staged_pass_ = std::move(staged);
        } else if (idle) {
            // Nothing ready and nothing else to run: wait briefly for the
            // encoder instead of spinning the scheduler.
            b_.wait_staged_ready(*items.front(), DS4_STAGED_PREFILL_ROWS_PER_STEP, 20);
        }
    }
    if (staged_pass_) {
        // With live decoders, only a slice of the pass's layers: they then
        // decode after each slice instead of waiting for the whole pass.
        StagedPass & staged = *staged_pass_;
        std::string error;
        const auto service_start=std::chrono::steady_clock::now();
        const bool ok = staged.pass.run_layers(
            decoding ? DS4_STAGED_PREFILL_LAYERS_PER_STEP : b_.w_.n_layer, error);
        prefill_service_us_ += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
            std::chrono::steady_clock::now()-service_start).count());
        ++staged.slices;
        if (!ok || staged.pass.done()) {
            int rows = 0;
            for (const auto & member : staged.members) {
                rows += member.rows;
                PendingImage * pending = pending_image(member.slot);
                // A member that retired (or whose slot now holds another
                // request) is skipped.
                if (!pending || pending->staged.request_id != member.request_id) continue;
                if (ok) pending->staged.done += member.rows;
                else pending->staged.error = error.empty() ? "staged prefill failed" : error;
            }
            std::fprintf(stderr, "[deepseek4] staged prefill pass: %zu requests, %d rows, %d slices, %.0f ms\n",
                         staged.members.size(), rows, staged.slices,
                         std::chrono::duration<double, std::milli>(
                             std::chrono::steady_clock::now() - staged.started).count());
            staged_pass_.reset();
        }
    }
    for (auto & pending : pending_images_) {
        DeepSeek4StagedPrefill & staged = pending.staged;
        if (!staged.error.empty() || staged.done < staged.prefix || !staged.staging) continue;
        if (!import_deepseek4_paged_slot(
                *staged.staging, staged.prefix, b_.paged_cache_, uint32_t(pending.slot),
                host_tables_.data() + size_t(pending.slot) * stride_, stride_, staged.error) &&
            staged.error.empty()) {
            staged.error = "staged image prefill could not be copied into the paged slot";
        }
        // Copied (or failed): the staging cache is free for the next request.
        staged.staging = nullptr;
    }
}

DeepSeek4PagedTargetCapturePlan DeepSeek4SeqEngine::paged_target_capture_plan() const {
    if (!b_.spec_enabled_ || !b_.spec_drafter_)
        return {};
    const int window = b_.spec_drafter_->core.n_swa;
    if (window < 1 || window > b_.w_.n_swa)
        throw std::invalid_argument("draft feature window exceeds retained target SWA");
    return {b_.spec_drafter_->capture_layer_ids, size_t(window)};
}
Ds41WorkspaceDemand DeepSeek4SeqEngine::decode_workspace_demand(const StepInput &input) const {
    Ds41WorkspaceDemand demand;
    demand.include(uint32_t(std::min<int64_t>(int64_t(slots_.slot(input.slot).cur_pos)+16,
                                             b_.cfg_.max_ctx)), false);
    return demand;
}

Ds41WorkspaceDemand DeepSeek4SeqEngine::prefill_workspace_demand(const PrefillSlice &slice) const {
    Ds41WorkspaceDemand demand;
    // An unfinished stager does not enter the gathered graph. Its next quantum
    // is admitted separately, after selecting that request.
    const auto *pending = pending_image(slice.slot);
    if (pending) {
        if (pending->staged.error.empty() && pending->staged.done >= pending->staged.prefix &&
                !pending->staged.staging)
            demand.include(uint32_t(pending->staged.prefix+1), false);
    } else {
        demand.include(uint32_t(std::min<int64_t>(
            int64_t(slots_.slot(slice.slot).cur_pos)+slice.max_tokens, b_.cfg_.max_ctx)), false);
    }
    return demand;
}

Ds41WorkspaceDemand DeepSeek4SeqEngine::live_workspace_demand() const {
    Ds41WorkspaceDemand demand;
    const auto limits=step_plan_limits(slots_.decoding_count());
    for(int slot=0;slot<slots_.slot_count();++slot) {
        if(slots_.slot(slot).decoding()) {
            const auto next=decode_workspace_demand({slot});
            demand.include(next.history,next.images);
        } else if(slots_.is_prefilling(slot)) {
            // Unfinished bulk staging owns a separate cache and readmits its
            // next quantum. Canonical gathered rows/tails remain live demands.
            const auto next=prefill_workspace_demand({slot,limits.max_prefill_tokens_per_sequence});
            demand.include(next.history,next.images);
        }
    }
    return demand;
}

bool DeepSeek4SeqEngine::workspace_execution_ready(const Ds41WorkspaceDemand &demand) const {
    return b_.workspace_execution_ready(demand.history, demand.images);
}

bool DeepSeek4SeqEngine::has_ready_decoder() const {
    for (int slot=0; slot<slots_.slot_count(); ++slot)
        if (slots_.slot(slot).decoding() && workspace_execution_ready(decode_workspace_demand({slot})))
            return true;
    return false;
}

bool DeepSeek4SeqEngine::workspace_control_boundary() const {
    return !adaptive_stager_ || (adaptive_stager_slot_<0 &&
        !adaptive_stager_->waiting_for_retired_payloads() &&
        (!adaptive_prefill_cohort_ || !adaptive_prefill_cohort_->active()));
}

// Re-read request/generation ownership on each call: control can finish or
// cancel an owner transaction, so no pending_images_ pointer crosses it.
void DeepSeek4SeqEngine::refresh_workspace_forecast() {
    // One request-owned forecast, not the union/max-context of all slots.
    // Full prompt length is known even though execution admits short quanta.
    const PendingImage *forecast=nullptr;
    for (const auto &pending:pending_images_)
        if (pending.adaptive_bulk && pending.staged.error.empty() &&
                pending.staged.done<pending.staged.prefix && !pending.staged.images) {
            forecast=&pending;break;
        }
    const int next_slot=forecast?forecast->slot:-1;
    const uint64_t next_generation=next_slot>=0?adaptive_slot_generation_[size_t(next_slot)]:0;
    if (workspace_forecast_owner_.select(next_slot,next_generation))
        b_.forecast_prefill_workspace(0,false);
    b_.forecast_prefill_workspace(forecast ? uint32_t(std::min<int64_t>(
        int64_t(forecast->staged.prefix)+1,b_.cfg_.max_ctx)) : 0,false);
}

// Common arbitration at every fresh execution-ownership boundary. Candidate
// discovery must not depend on which executor happens to observe retirement.
void DeepSeek4SeqEngine::service_workspace_control(const StepPlan *plan, bool peers_ready) {
    if(!workspace_control_boundary())return;
    if(b_.interval_workspace_active_) {
        const auto owner=b_.interval_workspace_owner_;
        if(owner.slot<0 || !slots_.is_active(owner.slot) ||
                adaptive_slot_generation_[size_t(owner.slot)]!=owner.generation)
            workspace_abort_pending_=true;
        if(service_workspace_abort()!=WorkspaceReadiness::ready)return;
        workspace_wait_=b_.service_prefill_interval();
        if(workspace_wait_!=WorkspaceReadiness::ready)return;
        if(!b_.workspace_growth_pending()) {
            workspace_growth_owner_slot_=-1;workspace_growth_owner_generation_=0;workspace_growth_owner_request_=0;
        }
    }
    if(b_.paged_workspace_growth_blocks_) {
        if(workspace_growth_owner_slot_>=0 &&
                (!slots_.is_active(workspace_growth_owner_slot_) ||
                 adaptive_slot_generation_[size_t(workspace_growth_owner_slot_)]!=workspace_growth_owner_generation_))
            workspace_abort_pending_=true;
        if(service_workspace_abort()!=WorkspaceReadiness::ready)return;
        if(b_.paged_workspace_growth_blocks_) {
            workspace_wait_=b_.resize_paged_workspace(b_.paged_workspace_growth_blocks_);
            if(b_.paged_workspace_growth_blocks_)return;
            workspace_growth_owner_slot_=-1;workspace_growth_owner_generation_=0;workspace_growth_owner_request_=0;
        }
    }
    refresh_workspace_forecast();
    Ds41BulkWorkspaceSelection candidates;
    auto consider=[&](int slot,const Ds41WorkspaceDemand &demand,bool bulk) {
        candidates.consider(slot,demand,workspace_execution_ready(demand),bulk);
    };
    for(int slot=0;slot<slots_.slot_count();++slot)
        if(slots_.slot(slot).decoding())consider(slot,decode_workspace_demand({slot}),false);
    if(plan)for(const auto &slice:plan->prefills)
        consider(slice.slot,prefill_workspace_demand(slice),false);
    const size_t waiting=std::count_if(pending_images_.begin(),pending_images_.end(),[](const auto &p) {
        return p.adaptive_bulk && p.staged.error.empty() && p.staged.done<p.staged.prefix;
    });
    const int quantum=waiting>1?std::min(adaptive_prefill_quantum_rows_,1024):adaptive_prefill_quantum_rows_;
    for(const auto &pending:pending_images_) {
        if(!pending.adaptive_bulk || !pending.staged.error.empty() || pending.staged.done>=pending.staged.prefix)continue;
        const auto checkpoint=slots_.slot(pending.slot).pending_capture;
        const int endpoint=pending.staged.images?pending.staged.prefix:
            ds4_prefill_checkpoint_scheduling_stop(pending.resume_tokens,pending.staged.prefix,
                ds41_prefill_quantum_endpoint(pending.resume_tokens,pending.staged.prefix,quantum),
                checkpoint.valid()?checkpoint.checkpoint.tokens:0);
        Ds41WorkspaceDemand demand;demand.include(uint32_t(endpoint+1),bool(pending.staged.images));
        candidates.consider_upgrade(pending.slot,demand,
            b_.discover_prefill_workspace_rows(demand.history,demand.images));
        consider(pending.slot,demand,true);
    }
    if(candidates.service_growth(peers_ready,workspace_growth_service_due_))
        prepare_step_workspace(candidates.growth,candidates.growth_bulk,candidates.growth_slot);
    else if(candidates.service_upgrade(peers_ready,workspace_growth_service_due_))
        prepare_step_workspace(candidates.upgrade,true,candidates.upgrade_slot,0,true);
    // Required admission deliberately clears an optional forecast. If its
    // transition completed here, re-establish the still-owned promise before
    // the next ready quantum runs. In-flight transitions remain higher priority.
    refresh_workspace_forecast();
}

void DeepSeek4SeqEngine::cancel_pending_admission(uint64_t request_id) {
    // Admitted requests have a slot/generation owner and retire through that
    // lifecycle. An unrelated queued request cannot cancel their transaction.
    if (!request_id || workspace_growth_owner_slot_>=0 ||
            workspace_growth_owner_request_!=request_id) return;
    workspace_abort_pending_=true;
    service_workspace_abort();
}

WorkspaceReadiness DeepSeek4SeqEngine::service_workspace_abort() {
    if (!workspace_abort_pending_) return WorkspaceReadiness::ready;
    // Metadata-only jobs own no execution resources and may finish into the
    // immutable proof cache. Physical transactions abort only at a canonical
    // boundary, after the retiring producer's stager and stream owners leave.
    const auto readiness = b_.workspace_growth_pending() && !workspace_control_boundary()
        ? WorkspaceReadiness::owner_draining : b_.abort_workspace_growth();
    workspace_wait_=readiness;
    if (readiness==WorkspaceReadiness::ready) {
        workspace_abort_pending_=false;
        workspace_growth_owner_slot_=-1;
        workspace_growth_owner_generation_=0;
        workspace_growth_owner_request_=0;
        workspace_wait_history_=0;
        workspace_service_turns_=0;
        workspace_growth_service_due_=false;
    }
    return readiness;
}

WorkspaceReadiness DeepSeek4SeqEngine::prepare_step_workspace(const Ds41WorkspaceDemand &demand,
        bool recover_rows, int producer_slot, uint64_t producer_request, bool existing_bank_only) {
    if (workspace_growth_owner_slot_>=0 &&
            (!slots_.is_active(workspace_growth_owner_slot_) ||
             adaptive_slot_generation_[size_t(workspace_growth_owner_slot_)]!=workspace_growth_owner_generation_))
        workspace_abort_pending_=true;
    if (service_workspace_abort()!=WorkspaceReadiness::ready) return workspace_wait_;
    if (!b_.workspace_growth_pending()) {
        workspace_growth_owner_slot_=producer_slot;
        workspace_growth_owner_generation_=producer_slot>=0
            ? adaptive_slot_generation_[size_t(producer_slot)] : 0;
        workspace_growth_owner_request_=producer_request;
    }
    workspace_service_turns_ = 0;
    workspace_growth_service_due_ = false;
    ++workspace_control_attempts_;
    const auto readiness = b_.ensure_workspace_history(demand.history,demand.images,recover_rows,existing_bank_only);
    workspace_wait_ = readiness;
    workspace_wait_history_ = demand.history;
    if (readiness==WorkspaceReadiness::ready && !b_.workspace_growth_pending()) {
        workspace_growth_owner_slot_=-1;
        workspace_growth_owner_generation_=0;
        workspace_growth_owner_request_=0;
    }
    prefix_reclaim_requested_ = prefix_reclaim_requested_ ||
        readiness == WorkspaceReadiness::memory_pressure || readiness == WorkspaceReadiness::profile_exhausted;
    return readiness;
}

void DeepSeek4SeqEngine::report_workspace_wait(StepResult &result) const {
    result.required_history = workspace_wait_history_;
    switch (workspace_wait_) {
        case WorkspaceReadiness::ready: result.required_history = 0; break;
        case WorkspaceReadiness::proof_pending: result.resource_wait = ResourceWait::workspace_sizing; break;
        case WorkspaceReadiness::owner_draining: result.resource_wait = ResourceWait::owner_release; break;
        case WorkspaceReadiness::memory_pressure:
        case WorkspaceReadiness::profile_exhausted: result.resource_wait = ResourceWait::memory_capacity; break;
    }
}

void DeepSeek4SeqEngine::advance_adaptive_bulk(bool decoding){
    if(!adaptive_stager_)throw std::logic_error("adaptive bulk stager is not configured");
    if(adaptive_prefill_cohort_ && adaptive_prefill_cohort_->active()) {
        advance_adaptive_cohort();
        return;
    }
    PendingImage*pending=nullptr;
    if(adaptive_stager_slot_>=0)pending=pending_image(adaptive_stager_slot_);
    if(!pending){
        if(adaptive_stager_slot_>=0)adaptive_stager_->reset();
        adaptive_stager_slot_=-1;
        if(adaptive_stager_->waiting_for_retired_payloads())return;
        const size_t waiting=std::count_if(pending_images_.begin(),pending_images_.end(),[](const auto &p) {
            return p.adaptive_bulk && p.staged.error.empty() && p.staged.done<p.staged.prefix;
        });
        const int quantum=waiting>1?std::min(adaptive_prefill_quantum_rows_,1024):adaptive_prefill_quantum_rows_;
        auto endpoint_for = [&](const PendingImage &candidate) {
            const auto checkpoint=slots_.slot(candidate.slot).pending_capture;
            return candidate.staged.images ? candidate.staged.prefix :
                ds4_prefill_checkpoint_scheduling_stop(candidate.resume_tokens,candidate.staged.prefix,
                    ds41_prefill_quantum_endpoint(candidate.resume_tokens,candidate.staged.prefix,quantum),
                    checkpoint.valid()?checkpoint.checkpoint.tokens:0);
        };
        auto demand_for = [&](const PendingImage &candidate) {
            Ds41WorkspaceDemand demand;
            demand.include(uint32_t(endpoint_for(candidate)+1), bool(candidate.staged.images));
            return demand;
        };
        Ds41BulkWorkspaceSelection selected;
        // Keep round-robin execution order, but inspect every candidate for
        // control work even after finding a fitting quantum.
        for (int offset=1; offset<=slots_.slot_count(); ++offset) {
            const int slot=(adaptive_prefill_last_slot_+offset)%slots_.slot_count();
            for(const auto &candidate:pending_images_) {
                if(candidate.slot!=slot || !candidate.adaptive_bulk || !candidate.staged.error.empty() ||
                        candidate.staged.done>=candidate.staged.prefix)continue;
                const auto demand=demand_for(candidate);
                selected.consider(slot,demand,workspace_execution_ready(demand));
            }
        }
        // This branch owns no stager/cohort or retired payload. Give blocked
        // growth its bounded control opportunity before starting another peer.
        // Proof/capacity waits can still execute the committed fitting quantum;
        // physical transitions must revalidate it after the control attempt.
        const bool peers_ready=decoding || gathered_work_ready_ || has_ready_decoder();
        service_workspace_control(nullptr,peers_ready);
        // Control may have published a different profile. The serial/cohort
        // executor gets no authority from eligibility before that transition.
        if(selected.growth_slot>=0 && workspace_execution_ready(selected.growth))
            pending=pending_image(selected.growth_slot);
        if(!pending && selected.ready_slot>=0) {
            auto *ready=pending_image(selected.ready_slot);
            if(ready && workspace_execution_ready(demand_for(*ready))) {
                // New cohort ownership follows the same control opportunity
                // as a new serial quantum. Active cohorts drained above.
                if(advance_adaptive_cohort())return;
                pending=ready;
            }
        }
        if(!pending)return;
        const int endpoint=endpoint_for(*pending);
        std::string error;
        const auto capture = paged_target_capture_plan();
        if (!capture.layer_ids.empty()) {
            store_target_feature_tail(pending->slot, {});
            target_windows_.at(size_t(pending->slot)) = {};
        }
        AdaptivePrefillImages image_input;
        if (pending->staged.images) {
            auto handle=pending->staged.images;
            if (!b_.image_chunk_ready(handle,0,pending->staged.prefix,error)) {
                if (!error.empty()) pending->staged.error=error;
                return;
            }
            image_input.owner=handle; image_input.spans=b_.image_spans(handle);
            image_input.ready=[this,handle](size_t pos,size_t count,std::string &e){return b_.image_chunk_ready(handle,pos,count,e);};
            image_input.embed=[this,handle](size_t pos,size_t count,float *out,std::string &e){return b_.embed_image_chunk(handle,pos,count,out,e);};
        }
        const auto requested_checkpoint=slots_.slot(pending->slot).pending_capture;
        const int checkpoint=requested_checkpoint.valid() &&
            requested_checkpoint.checkpoint.tokens>pending->resume_tokens &&
            requested_checkpoint.checkpoint.tokens<=endpoint-6 ? requested_checkpoint.checkpoint.tokens : 0;
        // Ordinary fairness yields do not promise a reusable model state.
        // Preserve explicit endpoint checkpoint requests and final completion.
        const auto required_endpoint=ds4_prefill_next_required_endpoint(endpoint,pending->staged.prefix,
            requested_checkpoint.valid()?requested_checkpoint.checkpoint.tokens:0,pending->resume_tokens);
        const int dependency_end=required_endpoint.tokens;
        std::shared_ptr<const DeepSeek4PrefillOwnerPlan> interval_receipt;
        if(!pending->staged.images && !decoding &&
                slots_.slot(pending->slot).serving_profile==ServingProfile::full &&
                endpoint-pending->resume_tokens>=6) {
            luce::deepseek4::PrefillIntervalOwner owner{pending->slot,
                adaptive_slot_generation_.at(size_t(pending->slot)),
                adaptive_request_hash_.at(size_t(pending->slot))};
            luce::deepseek4::PrefillIntervalKey key;
            key.start=uint32_t(pending->resume_tokens);key.end=uint32_t(endpoint);
            key.prompt_tokens=uint32_t(pending->staged.prefix);key.rows=8192;
            key.physical_blocks=b_.paged_cache_.plan.physical_blocks;key.slots=uint32_t(b_.cfg_.max_concurrency);
            key.allocator_policy=deepseek4_serial_prefill_arena_chunk_bytes();
            // A new peer within the committed broad ceiling may arrive while
            // resumable interval cache/transport owners survive a decode yield.
            key.execution_history=std::max(b_.w_.admitted_history_ceiling,
                b_.workspace_transition_demand(uint32_t(endpoint+1),false).history);
            key.checkpoint=uint32_t(checkpoint);key.decoders_present=decoding;
            key.dependency_tokens=uint32_t(dependency_end);
            const auto readiness=b_.prepare_prefill_interval(owner,key);
            if(b_.interval_workspace_active_) {
                workspace_growth_owner_slot_=owner.slot;workspace_growth_owner_generation_=owner.generation;
                workspace_growth_owner_request_=0;
            }
            if(readiness==WorkspaceReadiness::proof_pending || readiness==WorkspaceReadiness::owner_draining) {
                workspace_wait_=readiness;workspace_wait_history_=key.execution_history;return;
            }
            if(readiness==WorkspaceReadiness::ready)interval_receipt=b_.prefill_interval_receipt(owner,key);
            if(!b_.workspace_growth_pending()) {
                workspace_growth_owner_slot_=-1;workspace_growth_owner_generation_=0;workspace_growth_owner_request_=0;
            }
            // Unsupported or unfunded exact receipts retain the existing broad
            // execution profile and its original row cap.
        }
        if (!adaptive_stager_->begin(
                adaptive_request_hash_.at(size_t(pending->slot)), pending->staged.prompt.data(),
                endpoint, decoding, error, checkpoint,
                capture.layer_ids.empty() ? nullptr : &capture, std::move(image_input),
                {pending->resume_tokens ? &b_.paged_cache_ : nullptr,uint32_t(pending->slot),
                 host_tables_.data()+size_t(pending->slot)*stride_,stride_,pending->resume_tokens,
                 pending->resume_features},slots_.slot(pending->slot).serving_profile,std::move(interval_receipt),
                required_endpoint)) {
            pending->staged.error=error.empty()?"adaptive bulk prefill admission failed":error;return;
        }
        std::fprintf(stderr,"[ds41-bulk-prefill] restored_tokens=%d new_tokens=%d rows=%d quantum_end=%d prompt_prefix=%d slot=%d\n",
            pending->resume_tokens,endpoint-pending->resume_tokens,
            b_.w_.admitted_prefill_max_rows,endpoint,pending->staged.prefix,pending->slot);
        pending->resume_features = {};
        adaptive_stager_slot_=pending->slot;
    }
    std::string error;
    const auto service_start=std::chrono::steady_clock::now();
    const auto progress=adaptive_stager_->step(decoding,error);
    prefill_service_us_ += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now()-service_start).count());
    if(progress==AdaptivePrefillStager::Progress::Yielded)return;
    if(progress==AdaptivePrefillStager::Progress::Checkpoint||progress==AdaptivePrefillStager::Progress::Complete){
        const bool checkpoint=progress==AdaptivePrefillStager::Progress::Checkpoint;
        const auto resume_features=adaptive_stager_->continuation_features();
        if(!publish_adaptive_prefix(*pending,*adaptive_stager_,checkpoint,error))
            pending->staged.error=error;
        else if(checkpoint)return;
        else if(pending->staged.done<pending->staged.prefix) {
            pending->resume_tokens=pending->staged.done;
            pending->resume_features=resume_features;
        }
    }else pending->staged.error=error.empty()?"adaptive staged prefix failed":error;
    // Fence/import/captured-graph retirement precede payload/ticket release.
    adaptive_prefill_last_slot_=pending->slot;
    adaptive_stager_->reset();adaptive_stager_slot_=-1;
}

bool DeepSeek4SeqEngine::publish_adaptive_prefix(PendingImage &pending,
        AdaptivePrefillStager &stager,bool checkpoint,std::string &error) {
    const int completed=stager.completed_tokens();
    auto *source=checkpoint?stager.checkpoint_cache():stager.completed_cache();
    if(!source || !import_deepseek4_paged_slot_range(*source,pending.imported_tokens,completed,
            b_.paged_cache_,uint32_t(pending.slot),host_tables_.data()+size_t(pending.slot)*stride_,
            stride_,error,true)) {
        if(error.empty())error="adaptive staged prefix import failed";
        return false;
    }
    pending.imported_tokens=completed;pending.staged.done=completed;
    // Source KV is valid for this still-prefilling slot, but a scheduling
    // continuation is not a reusable prefix and must never enter public cache.
    if(!checkpoint && stager.completion_scope()==AdaptivePrefillCompletionScope::InternalContinuation)
        return true;
    const auto features=stager.target_features();
    if(!checkpoint) {
        store_target_feature_tail(pending.slot,features);
        target_windows_.at(size_t(pending.slot))=stager.take_completed_feature_window();
    }
    auto &event=prefix_events_.at(size_t(pending.slot));
    if(!pending.staged.images && !event.attempted())event=capture_prefix(pending.slot,completed,&features);
    return true;
}
bool DeepSeek4SeqEngine::advance_adaptive_cohort() {
    if(!adaptive_prefill_cohort_ || adaptive_stager_slot_>=0)return false;
    auto &cohort=*adaptive_prefill_cohort_;
    std::string error;
    if(!cohort.active()) {
        // Existing scheduler drains admission (bounded20ms idle coalescing)
        // before step. Admit the actual ready count without waiting for four.
        if(adaptive_stager_->waiting_for_retired_payloads())return true;
        std::array<AdaptivePrefillCohortRequest,4> requests{};size_t count=0;
        for(auto &pending:pending_images_)if(pending.adaptive_bulk && !pending.resume_tokens && !pending.staged.images && pending.staged.error.empty() &&
                pending.staged.done<pending.staged.prefix) {
            if(count==4)break;
            const size_t slot=size_t(pending.slot);
            const auto capture=slots_.slot(pending.slot).pending_capture;
            requests[count++]={adaptive_request_hash_.at(slot),adaptive_slot_generation_.at(slot),
                pending.slot,pending.staged.prefix,capture.valid()?capture.checkpoint.tokens:0,
                pending.staged.prompt.data(),slots_.slot(pending.slot).serving_profile};
        }
        if(!cohort.eligible(requests.data(),count)) {
            if(count)std::fprintf(stderr,"[ds41-prefill-cohort] formed=0 members=%zu fallback=serial_no_wait\n",count);
            return false;
        }
        const auto capture=paged_target_capture_plan();
        if(!capture.layer_ids.empty())for(size_t i=0;i<count;++i) {
            const auto &r=requests[i];
            store_target_feature_tail(r.slot,{});target_windows_.at(size_t(r.slot))={};
        }
        bool declined_to_serial=false;
        if(!cohort.begin(requests.data(),count,error,capture.layer_ids.empty()?nullptr:&capture,&declined_to_serial)) {
            if(declined_to_serial){std::fprintf(stderr,"[ds41-prefill-cohort] formed=0 members=%zu fallback=preflight_ordinary512\n",count);return false;}
            for(size_t i=0;i<count;++i)if(auto *pending=pending_image(requests[i].slot))pending->staged.error=error;
            return true;
        }
        std::fprintf(stderr,"[ds41-prefill-cohort] formed=1 members=%zu prefixes=%d,%d,%d,%d member_rows=%u history=131072\n",
            count,requests[0].prefix,requests[1].prefix,requests[2].prefix,requests[3].prefix,unsigned(cohort.selected_member_rows()));
    }
    // Cancellation and slot reuse never bind old payloads to a new request.
    for(size_t i=0;i<cohort.member_count() && cohort.active();++i) {
        const auto &r=cohort.request(i);auto *pending=pending_image(r.slot);
        if(!pending || adaptive_request_hash_.at(size_t(r.slot))!=r.request_hash ||
                adaptive_slot_generation_.at(size_t(r.slot))!=r.slot_generation)
            cohort.cancel(i);
    }
    if(!cohort.active())return true;
    const size_t member_count=cohort.member_count();
    std::array<AdaptivePrefillCohortRequest,4> evaluated_requests{};
    for(size_t i=0;i<member_count;++i)evaluated_requests[i]=cohort.request(i);
    const auto service_start=std::chrono::steady_clock::now();
    const auto progress=cohort.step(error);
    prefill_service_us_ += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
        std::chrono::steady_clock::now()-service_start).count());
    if(progress==AdaptivePrefillStager::Progress::Yielded)return true;
    for(size_t i=0;i<member_count;++i) {
        // Failure may already have retired the cohort and cleared its requests.
        const auto &r=evaluated_requests[i];auto *pending=pending_image(r.slot);
        if(!pending || adaptive_request_hash_.at(size_t(r.slot))!=r.request_hash ||
                adaptive_slot_generation_.at(size_t(r.slot))!=r.slot_generation)continue;
        if(progress==AdaptivePrefillStager::Progress::Failed)pending->staged.error=error;
        else if(auto *member=cohort.member(i);member && member->completed_cache()) {
            if(!publish_adaptive_prefix(*pending,*member,false,error))pending->staged.error=error;
        }
    }
    cohort.reset(); // mode switch waits for all remaining async child tickets
    return true;
}

bool DeepSeek4SeqEngine::set_block(int slot, int logical, int32_t physical) {
    if (slot < 0 || slot >= slots_.slot_count() || logical < 0 ||
        (uint32_t) logical >= stride_) return false;
    host_tables_[(size_t)slot * stride_ + (size_t)logical] = physical;
    return true;
}

void DeepSeek4SeqEngine::fail_prefill(
        int slot, std::vector<PrefillOutput> & outputs,
        const std::string & error) {
    std::fprintf(stderr, "[deepseek4-parallel] prefill slot %d: %s\n",
                 slot, error.c_str());
    PrefillOutput out;
    out.slot = slot;
    out.status = PrefillOutput::Status::failed;
    out.error = error;
    outputs.push_back(std::move(out));
}

void DeepSeek4SeqEngine::enter_prefill_phase() {
    if (!b_.w_.admitted_cohort_phase_handoff) {
        deepseek4_evict_paged_gathered_graphs(b_.paged_cache_);
        return;
    }
    if (phase_prefill_active_) return;
    ggml_backend_synchronize(b_.backend_);
    deepseek4_release_paged_gathered_runtime(b_.paged_cache_);
    release_unused_host_heap();
    phase_prefill_active_=true;
    ++phase_prefill_entries_;
    std::fprintf(stderr,"[ds41-phase-handoff] phase=prefill gathered_runtime_retired=1\n");
}

SeqEngine::StepResult DeepSeek4SeqEngine::step(const StepPlan & planned) {
    StepPlan plan = planned;
    workspace_wait_ = WorkspaceReadiness::ready;
    workspace_wait_history_ = 0;
    prefill_service_us_ = 0;
    gathered_work_ready_ = false;
    // The execution owner is between requests/graph slices. Encoded rows are
    // request-owned, so retiring the idle encoder cannot invalidate a stager.
    b_.maintain_vision_residency();
    using Clock = std::chrono::steady_clock;
    const auto phase_t0 = Clock::now();
    const char * timing_env = std::getenv("LUCE_DS4_TIMING");
    const bool timing = timing_env && *timing_env && std::strcmp(timing_env, "0") != 0;
    DeepSeek4StepTelemetry telemetry;
    StepResult result;
    std::vector<StepInput> remaining_inputs = plan.decode;
    const std::vector<StepInput> & inputs = remaining_inputs;
    const int n_slots = slots_.slot_count();
    std::vector<int> staged_advanced(size_t(n_slots), 0);
    auto advance_staged = [&](bool decoding, bool idle) {
        std::vector<int> before(size_t(n_slots), -1);
        for (const auto &pending : pending_images_) before[size_t(pending.slot)] = pending.staged.done;
        advance_pending_images(decoding,idle);
        for (const auto &pending : pending_images_) {
            const int old = before[size_t(pending.slot)];
            if (old >= 0) staged_advanced[size_t(pending.slot)] += std::max(0,pending.staged.done-old);
        }
    };
    auto finish = [&]() {
        for (auto &output : result.prefills)
            output.tokens_advanced += staged_advanced[size_t(output.slot)];
        result.prefill_service_us = prefill_service_us_;
        // ResourceWait describes an entirely deferred result, not one blocked
        // request beside a fitting peer. Account staged publication before
        // deciding whether the caller should back off. Polling time alone is
        // not progress; failures and prefix events still require delivery.
        const bool delivers_work =
            std::any_of(result.decode.begin(),result.decode.end(),[](const auto &out) { return !out.deferred; }) ||
            std::any_of(result.prefills.begin(),result.prefills.end(),[](const auto &out) {
                return out.tokens_advanced || out.status != PrefillOutput::Status::advanced || out.prefix_store.attempted();
            });
        if (delivers_work) {
            result.resource_wait = ResourceWait::none;
            result.required_history = 0;
        }
        const bool executed = prefill_service_us_ ||
            std::any_of(result.decode.begin(),result.decode.end(),[](const auto &out) { return !out.deferred && !out.failed; }) ||
            std::any_of(result.prefills.begin(),result.prefills.end(),[](const auto &out) { return out.tokens_advanced>0; });
        if (executed) {
            workspace_service_turns_ = std::min(8u,workspace_service_turns_+1);
            if (workspace_service_turns_ >= 8) workspace_growth_service_due_ = true;
        }
        return std::move(result);
    };

    auto fail_step = [&](const std::string & error) {
        result.decode.clear();
        result.prefills.clear();
        result.error = error;
        return std::move(result);
    };

    if ((int)inputs.size() != slots_.decoding_count()) {
        return fail_step("decode plan does not cover every live DeepSeek4 slot");
    }
    std::vector<uint8_t> decode_seen((size_t)n_slots, 0);
    for (const StepInput & input : inputs) {
        if (input.slot < 0 || input.slot >= n_slots || input.token < 0 || input.max_new_tokens < 1 ||
            decode_seen[(size_t)input.slot] ||
            !slots_.slot(input.slot).decoding()) {
            return fail_step("invalid or duplicate DeepSeek4 decode row");
        }
        decode_seen[(size_t)input.slot] = 1;
    }

    const StepPlanLimits limits = step_plan_limits((int)inputs.size());
    if ((int)plan.prefills.size() > limits.max_prefill_sequences) {
        return fail_step("DeepSeek4 step exceeds the six-lane graph");
    }
    std::vector<uint8_t> prefill_seen((size_t)n_slots, 0);
    int prefill_rows = 0;
    for (const PrefillSlice & slice : plan.prefills) {
        prefill_rows += slice.max_tokens;
        if (slice.slot < 0 || slice.slot >= n_slots ||
            slice.max_tokens < 1 ||
            slice.max_tokens > limits.max_prefill_tokens_per_sequence ||
            prefill_rows > limits.max_prefill_tokens_total ||
            prefill_seen[(size_t)slice.slot] ||
            decode_seen[(size_t)slice.slot] ||
            !slots_.is_prefilling(slice.slot)) {
            return fail_step("invalid or duplicate DeepSeek4 prefill row");
        }
        prefill_seen[(size_t)slice.slot] = 1;
    }
    if (inputs.empty() && plan.prefills.empty()) return finish();

    if (adaptive_paged_) {
        if (workspace_abort_pending_) {
            service_workspace_abort();
            report_workspace_wait(result);
        }
        auto select = [&] {
            return ds41_select_workspace_rows(planned,
                [&](const StepInput &input) { return decode_workspace_demand(input); },
                [&](const PrefillSlice &slice) { return prefill_workspace_demand(slice); },
                [&](const Ds41WorkspaceDemand &demand) { return workspace_execution_ready(demand); });
        };
        auto selected = select();
        // Most turns serve fitting rows. A bounded control turn also services
        // blocked growth, so a long generation cannot starve another request.
        // Reselect after admission: physical transitions exclude all execution;
        // metadata sizing and capacity waits retain the committed profile.
        service_workspace_control(&planned,
            !selected.ready.decode.empty() || !selected.ready.prefills.empty());
        report_workspace_wait(result);
        selected = select();
        for (const auto &input : selected.deferred.decode) {
            DecodeOutput output; output.slot=input.slot; output.deferred=true;
            result.decode.push_back(std::move(output));
        }
        for (const auto &slice : selected.deferred.prefills) {
            PrefillOutput output; output.slot=slice.slot;
            result.prefills.push_back(std::move(output));
        }
        plan = std::move(selected.ready);
        remaining_inputs = plan.decode;
        if (plan.decode.empty() && plan.prefills.empty()) {
            const bool active_background=adaptive_stager_slot_>=0 ||
                (adaptive_prefill_cohort_ && adaptive_prefill_cohort_->active());
            if (!active_background) {
                if (!workspace_control_boundary()) {
                    workspace_wait_=WorkspaceReadiness::owner_draining;
                    workspace_wait_history_=selected.growth.history;
                    report_workspace_wait(result);
                }
                return finish();
            }
            // A stager already owns a bounded quantum. Continue that owner
            // even when the scheduler currently selects only blocked decoders.
            result.awaiting_owned_work=true;
        }
        result.resource_wait = ResourceWait::none;
        result.required_history = 0;
    }

    gathered_work_ready_ = !inputs.empty() ||
        std::any_of(plan.prefills.begin(),plan.prefills.end(),[&](const PrefillSlice &slice) {
            const auto *pending=pending_image(slice.slot);
            return !pending || (pending->staged.error.empty() && pending->staged.done>=pending->staged.prefix &&
                                !pending->staged.staging);
        });

    if(adaptive_paged_) {
        const uint64_t used=pool_.physical_block_count()-pool_.free_block_count();
        const uint64_t required=std::min<uint64_t>(paged_block_limit_,luce::deepseek4::paged_writer_capacity(used,0,plan.decode.size()+plan.prefills.size()));
        const int kv_owner=!plan.decode.empty()?plan.decode.front().slot:
            (!plan.prefills.empty()?plan.prefills.front().slot:-1);
        if(!ensure_paged_capacity(required,kv_owner)) {
            result.awaiting_owned_work=true;
            for(const auto &input:plan.decode){DecodeOutput out;out.slot=input.slot;out.deferred=true;result.decode.push_back(std::move(out));}
            for(const auto &slice:plan.prefills){PrefillOutput out;out.slot=slice.slot;result.prefills.push_back(std::move(out));}
            return finish();
        }
    }

    bool decode_only_quantum=false;
    if(b_.w_.admitted_cohort_phase_handoff && adaptive_stager_) {
        const bool bulk_pending=adaptive_stager_slot_>=0 || adaptive_stager_->waiting_for_retired_payloads() ||
            std::any_of(pending_images_.begin(),pending_images_.end(),[](const auto &pending) {
                return pending.adaptive_bulk && pending.staged.error.empty() &&
                    pending.staged.done<pending.staged.prefix;
            });
        // The normal profile admits one resumable stager alongside decode.
        // The legacy packed-cohort profile has a different ownership proof;
        // do not assume its four private payloads fit that same overlap.
        const bool ready_prompt_tail=std::any_of(plan.prefills.begin(),plan.prefills.end(),
            [&](const PrefillSlice &slice) {
                const auto *pending=pending_image(slice.slot);
                return !pending || (pending->staged.error.empty() &&
                    pending->staged.done>=pending->staged.prefix && !pending->staged.staging);
            });
        const bool serial_yield=ds41_stager_yield_to_gathered(bulk_pending,
            phase_decode_due_,!inputs.empty(),ready_prompt_tail,
            adaptive_prefill_cohort_ && adaptive_prefill_cohort_->active());
        if(serial_yield) {
            if (phase_prefill_active_) {
                adaptive_stager_->suspend_graphs_for_decode();
                deepseek4_release_runtime_graphs(b_.w_);
                phase_prefill_active_=false;
                ++phase_decode_entries_;
                std::fprintf(stderr,"[ds41-phase-handoff] phase=decode resumable_prefill=1 decoders=%zu ready_prompt_tail=%d\n",inputs.size(),int(ready_prompt_tail));
            }
            phase_decode_due_=false;
            decode_only_quantum=true;
        } else if(bulk_pending) {
            result.awaiting_owned_work=plan.prefills.empty();
            // The stager callback retires gathered graphs immediately before
            // allocating/executing bulk work. A pending admission or async
            // Engram read is not a GPU phase transition: preserve warm decode
            // graphs when this poll cannot execute a prefill layer.
            // Pending tokens, RNG, target feature tails and canonical paged
            // state of decoders are untouched. Cancellation still reaches the
            // scheduler after every bounded asynchronous prefill slice.
            advance_staged(false,true);
            report_workspace_wait(result);
            if (has_ready_decoder()) {
                // A metadata/capacity control poll yielded to runnable peers.
                // Return immediately to their decode turn, without backoff.
                result.resource_wait=ResourceWait::none;
                result.required_history=0;
            }
            result.awaiting_owned_work=result.awaiting_owned_work || prefix_reclaim_requested_;
            phase_decode_due_=!inputs.empty();
            for(const auto &input:plan.decode) {
                DecodeOutput output;output.slot=input.slot;output.deferred=true;
                result.decode.push_back(std::move(output));++phase_deferred_rows_;
            }
            for(const auto &slice:plan.prefills) {
                auto *pending=pending_image(slice.slot);
                if(pending && !pending->staged.error.empty()) {
                    fail_prefill(slice.slot,result.prefills,pending->staged.error);
                } else {
                    PrefillOutput output;output.slot=slice.slot;
                    if (result.resource_wait == ResourceWait::none) {
                        output.prefix_store=std::move(prefix_events_.at(size_t(slice.slot)));
                        prefix_events_[size_t(slice.slot)]={};
                    }
                    result.prefills.push_back(std::move(output));
                }
            }
            return finish();
        }
        if(!bulk_pending)phase_decode_due_=false;
        if(phase_prefill_active_ && !decode_only_quantum) {
            ggml_backend_synchronize(b_.backend_);
            // reset() already retired all stager/cache owners. The shared
            // model allocator/selection and layer-major graph owners need an
            // explicit retirement as well before target graphs may rebuild.
            deepseek4_release_runtime_graphs(b_.w_);
            release_unused_host_heap();
            phase_prefill_active_=false;++phase_decode_entries_;
            std::fprintf(stderr,"[ds41-phase-handoff] phase=decode prefill_runtime_retired=1 stager_children=0\n");
        }
    }


    if (!pending_images_.empty() && !decode_only_quantum) {
        bool idle = inputs.empty();
        for (const PrefillSlice & slice : plan.prefills) idle = idle && pending_image(slice.slot);
        advance_staged(!inputs.empty(), idle);
        // Bulk admission can consume its control turn here outside the normal
        // phase-handoff profile. Never use rows selected before a transition
        // retired their owners; their pending tokens and KV remain untouched.
        if (adaptive_paged_ &&
                (!std::all_of(plan.decode.begin(),plan.decode.end(),[&](const auto &input) {
                    return workspace_execution_ready(decode_workspace_demand(input));
                }) || !std::all_of(plan.prefills.begin(),plan.prefills.end(),[&](const auto &slice) {
                    return workspace_execution_ready(prefill_workspace_demand(slice));
                }))) {
            report_workspace_wait(result);
            for (const auto &input : plan.decode) {
                DecodeOutput output;output.slot=input.slot;output.deferred=true;
                result.decode.push_back(std::move(output));
            }
            for (const auto &slice : plan.prefills) {
                PrefillOutput output;output.slot=slice.slot;result.prefills.push_back(std::move(output));
            }
            return finish();
        }
    }

    // One bounded burst per selected slot, then the ordinary AR/prefill cohort
    // advances. No session drains a whole generation inside this iteration.
    if (cohort_mtp_configured()) {
        if (cohort_mtp_eligible(plan.decode)) {
            try {
                auto outputs = step_mtp_cohort(plan.decode);
                result.decode.insert(result.decode.end(), std::make_move_iterator(outputs.begin()),
                                     std::make_move_iterator(outputs.end()));
            }
            catch (const std::exception &error) { return fail_step(error.what()); }
            remaining_inputs.clear();
        } else {
            // Larger histories keep the configured 400K capacity through the
            // existing AR path, outside the narrower joint-verifier proof.
            for (const auto &input:plan.decode) mtp_slots_.at(size_t(input.slot)).reset();
        }
    }
    if (mtp_configured() && !cohort_mtp_configured()) {
        remaining_inputs.clear();
        for (const auto & input : plan.decode) {
            if (!input.allow_speculation || slot_has_images_.at(size_t(input.slot))) {
                // Image requests keep AR: token history cannot initialize a text drafter.
                // Scheduler token replacement authority (budget/grammar) and
                // capacity retries stay on the qualified q1 target. Its normal
                // capture path keeps the tail warm for later reinitialization.
                mtp_slots_.at(size_t(input.slot)).reset();
                remaining_inputs.push_back(input);
                continue;
            }
            try { result.decode.push_back(step_mtp(input)); }
            catch (const std::exception & error) { return fail_step(error.what()); }
        }
    }
    const size_t decode_output_offset = result.decode.size();

    std::vector<int32_t> lane_tokens;
    std::vector<int64_t> lane_positions;
    std::vector<int32_t> lane_slots;
    std::vector<int> decode_lanes;
    lane_tokens.reserve(inputs.size() + plan.prefills.size());
    lane_positions.reserve(inputs.size() + plan.prefills.size());
    lane_slots.reserve(inputs.size() + plan.prefills.size());
    decode_lanes.reserve(inputs.size());
    result.decode.reserve(decode_output_offset + inputs.size());
    result.prefills.reserve(plan.prefills.size());

    for (const StepInput & input : inputs) {
        DecodeOutput out;
        out.slot = input.slot;
        const SeqSlotManager::StepAppend append =
            slots_.append_token(input.slot, input.token);
        if (!append.ok) {
            out.failed = true;
            out.error = append.busy
                ? "paged KV pool exhausted during DeepSeek4 decode; raise "
                  "--kv-pool-tokens or lower --max-ctx/--max-concurrency"
                : "DeepSeek4 decode K/V append failed";
            decode_lanes.push_back(-1);
            result.decode.push_back(std::move(out));
            continue;
        }
        if (append.new_block >= 0 &&
            !set_block(input.slot, append.new_block_index,
                       append.new_block)) {
            out.failed = true;
            out.error = "DeepSeek4 decode block-table update failed";
            decode_lanes.push_back(-1);
            result.decode.push_back(std::move(out));
            continue;
        }
        decode_lanes.push_back((int)lane_tokens.size());
        lane_tokens.push_back(input.token);
        lane_positions.push_back(append.position);
        lane_slots.push_back(input.slot);
        result.decode.push_back(std::move(out));
    }

    struct PrefillLane {
        int slot = -1;
        int lane = -1;
        bool commit = false;
        int rows = 0;
    };
    std::vector<PrefillLane> prefill_lanes;
    prefill_lanes.reserve(plan.prefills.size());
    for (const PrefillSlice & slice : plan.prefills) {
        if (PendingImage * pending = pending_image(slice.slot)) {
            // A staged image request reports its failure here, where its
            // slot is planned; until its prefix is copied in, it sits out.
            const DeepSeek4StagedPrefill & staged = pending->staged;
            const bool failed = !staged.error.empty();
            const bool copied = !failed && staged.done >= staged.prefix && !staged.staging;
            if (failed) {
                fail_prefill(slice.slot, result.prefills, staged.error);
                // Its queued encode must not keep the encoder from others.
                if (staged.images) b_.cancel_image_encode(*staged.images);
            }
            if (failed || copied) {
                pending_images_.erase(pending_images_.begin() + (pending - pending_images_.data()));
            }
            if (!copied) {
                // Still staging: report the slot as advanced, with no row run.
                if (!failed) {
                    PrefillOutput waiting;
                    waiting.slot = slice.slot;
                    if(adaptive_paged_){
                        waiting.prefix_store=std::move(prefix_events_.at(size_t(slice.slot)));
                        prefix_events_[size_t(slice.slot)]={};
                    }
                    result.prefills.push_back(std::move(waiting));
                }
                continue;
            }
        }
        const SeqSlot & before = slots_.slot(slice.slot);
        const int remaining = before.prompt_len - before.cur_pos;
        const int n_rows = std::min(slice.max_tokens, remaining);
        SeqSlotManager::PrefillChunk chunk =
            slots_.append_prefill(slice.slot, n_rows);
        if (n_rows < 1 || !chunk.ok || chunk.rows.size() != (size_t) n_rows) {
            fail_prefill(slice.slot, result.prefills,
                         "DeepSeek4 prefill K/V append failed");
            continue;
        }
        bool blocks_ok = true;
        for (size_t i = 0; i < chunk.new_blocks.size(); ++i) {
            blocks_ok = set_block(slice.slot, chunk.first_new_block + (int) i,
                                  chunk.new_blocks[i]) && blocks_ok;
        }
        if (!blocks_ok) {
            fail_prefill(slice.slot, result.prefills,
                         "DeepSeek4 prefill block-table update failed");
            continue;
        }
        const SeqSlot & slot = slots_.slot(slice.slot);
        const bool commit = slot.cur_pos == slot.prompt_len;
        // One gathered lane per prompt row, in chronological order. Only the
        // chunk's last row can need logits.
        const int first = slot.cur_pos - n_rows;
        for (int pos = first; pos < slot.cur_pos; ++pos) {
            lane_tokens.push_back(slot.sample_history[(size_t) pos]);
            lane_positions.push_back(pos);
            lane_slots.push_back(slice.slot);
        }
        prefill_lanes.push_back(
            {slice.slot, (int) lane_tokens.size() - 1, commit, n_rows});
    }

    if (lane_tokens.empty()) return finish();
    if (lane_tokens.size() > (size_t) DEEPSEEK4_MAX_GATHERED_ROWS) {
        return fail_step("DeepSeek4 gathered step exceeds sixteen rows");
    }

    const auto embed_t0 = Clock::now();
    if(adaptive_paged_&&lane_tokens.size()>5)return fail_step("adaptive gathered row limit exceeded");
    std::vector<float> embeddings;
    if(!adaptive_paged_)embeddings.resize(size_t(b_.w_.n_embd)*lane_tokens.size());
    float*embedding_data=adaptive_paged_?adaptive_embeddings_:embeddings.data();
    if (!b_.w_.embedder.embed(lane_tokens.data(), (int)lane_tokens.size(),
                              embedding_data)) {
        return fail_step("DeepSeek4 token embedding failed");
    }

    if (timing) telemetry.embed_us += std::chrono::duration_cast<
        std::chrono::microseconds>(Clock::now() - embed_t0).count();
    std::vector<int32_t> compact_tables;
    if(!adaptive_paged_)compact_tables.resize(lane_tokens.size()*stride_);
    int32_t*table_data=adaptive_paged_?adaptive_tables_:compact_tables.data();
    std::fill_n(table_data,lane_tokens.size()*stride_,int32_t(-1));
    for (size_t lane = 0; lane < lane_slots.size(); ++lane) {
        std::copy_n(
            host_tables_.data() + (size_t)lane_slots[lane] * stride_,
            stride_, table_data + lane * stride_);
    }

    std::vector<uint8_t> logit_lanes(lane_tokens.size(), 0);
    for (size_t i = 0; i < inputs.size(); ++i) {
        const int lane = decode_lanes[i];
        if (lane >= 0 &&
            slots_.slot(inputs[i].slot).sampler.needs_logit_processing()) {
            logit_lanes[(size_t) lane] = 1;
        }
    }
    for (const PrefillLane & prefill : prefill_lanes) {
        if (prefill.commit &&
            slots_.slot(prefill.slot).sampler.needs_logit_processing()) {
            logit_lanes[(size_t) prefill.lane] = 1;
        }
    }

    std::vector<float> logits;
    std::vector<int32_t> argmax;
    // Bucketed histories pad each lane's rows to a stride (masked), which
    // changes the attention reduction. V4.1 buckets every hybrid step, so a
    // sequence's arithmetic never depends on whether another one is still
    // prefilling in the same step.
    const bool bucket_history = b_.moe_hybrid_ &&
        (plan.prefills.empty() || b_.w_.hc_staggered_pre);
    std::array<ds41_sample_row,DS41_SAMPLE_MAX_ROWS> adaptive_rows{};
    if(adaptive_paged_) {
        if(lane_tokens.size()>5)return fail_step("adaptive gathered row limit exceeded");
        for(size_t i=0;i<lane_tokens.size();++i) {
            const int slot=lane_slots[i];
            if(slot<0)continue;
            adaptive_rows[i]={adaptive_request_hash_.at(size_t(slot)),
                uint64_t(lane_positions[i]), adaptive_slot_generation_.at(size_t(slot)), 1,
                uint64_t(slots_.slot(slot).serving_profile)};
        }
    }
    const auto feature_plan = paged_target_capture_plan();
    DeepSeek4PagedTargetFeatureWindow captured;
    if (!feature_plan.layer_ids.empty()) {
        reclaim_feature_headroom(paged_feature_product(paged_feature_product(
            lane_tokens.size(),feature_plan.layer_ids.size()*size_t(b_.w_.n_embd)),sizeof(float)));
        captured = allocate_paged_target_feature_window(
            b_.backend_, b_.w_.adaptive_runtime->owner_metadata_pool(), lane_tokens.size(),
            feature_plan.layer_ids.size() * size_t(b_.w_.n_embd));
    }
    const auto gathered_start = Clock::now();
    if (!deepseek4_paged_gathered_step(
            b_.backend_, b_.cfg_.device.gpu, b_.w_, b_.paged_cache_, embedding_data,
            lane_tokens.data(), lane_positions.data(), lane_slots.data(),
            (uint32_t)lane_tokens.size(), table_data, stride_, bucket_history, logit_lanes.data(),
            logits, argmax, b_.moe_hybrid_.get(), b_.routing_stats_.get(),
            timing ? &telemetry : nullptr, adaptive_paged_ ? reinterpret_cast<const uint64_t *>(adaptive_rows.data()) : nullptr,
            adaptive_paged_ ? adaptive_logits_ : nullptr,
            adaptive_paged_ ? adaptive_logits_capacity_ : 0,
            captured.owner ? &feature_plan.layer_ids : nullptr, captured.data,
            captured.rows * captured.columns)) {
        return fail_step("DeepSeek4 gathered paged graph failed");
    }

    if (!prefill_lanes.empty())
        prefill_service_us_ += uint64_t(std::chrono::duration_cast<std::chrono::microseconds>(
            Clock::now()-gathered_start).count());

    if (captured.owner) {
        for (size_t lane = 0; lane < lane_tokens.size(); ++lane) {
            const int slot = lane_slots[lane];
            if (slot < 0)
                continue;
            auto &tail = target_features_.at(size_t(slot));
            auto &window = target_windows_.at(size_t(slot));
            if (!window.owner) {
                reclaim_feature_headroom(paged_feature_product(paged_feature_product(
                    feature_plan.window_rows,captured.columns),sizeof(float)));
                window = allocate_paged_target_feature_window(
                    b_.backend_, b_.w_.adaptive_runtime->owner_metadata_pool(),
                    feature_plan.window_rows, captured.columns);
            }
            tail = append_paged_target_feature(window, tail, lane_positions[lane],
                captured.data + lane * captured.columns);
        }
    }

    const auto sample_t0 = Clock::now();
    auto sample_lane = [&](int slot_id, int lane) {
        SeqSlot & slot = slots_.slot(slot_id);
        if (!slot.sampler.needs_logit_processing()) {
            return argmax[(size_t)lane];
        }
        return sample_logits(
            (adaptive_paged_?adaptive_logits_:logits.data()) + (size_t)lane * b_.w_.n_vocab,
            b_.w_.n_vocab, slot.sampler, slot.sample_history, slot.rng);
    };

    for (size_t i = 0; i < inputs.size(); ++i) {
        const int lane = decode_lanes[i];
        if (lane < 0) continue;
        DecodeOutput & out = result.decode[decode_output_offset + i];
        slots_.commit_step(out.slot);
        out.token = sample_lane(out.slot, lane);
    }
    for (const PrefillLane & prefill : prefill_lanes) {
        PrefillOutput out;
        out.slot = prefill.slot;
        out.tokens_advanced = prefill.rows;
        if (prefill.commit) {
            out.status = PrefillOutput::Status::completed;
            out.token = sample_lane(prefill.slot, prefill.lane);
            slots_.commit_prefill(prefill.slot);
        }
        if(adaptive_paged_){
            auto &pending=prefix_events_.at(size_t(prefill.slot));
            out.prefix_store=pending.attempted()?std::move(pending):capture_prefix(prefill.slot);
            pending={};
        }
        result.prefills.push_back(std::move(out));
    }
    if (timing) {
        telemetry.sample_us += std::chrono::duration_cast<std::chrono::microseconds>(
            Clock::now() - sample_t0).count();
        const char * phase = plan.prefills.empty() ? "paged-decode"
            : inputs.empty() ? "paged-prefill" : "paged-mixed";
        log_deepseek4_step_telemetry(phase, (int)lane_tokens.size(), 1,
            std::chrono::duration<double>(Clock::now() - phase_t0).count(), telemetry);
#if defined(GGML_USE_HIP)
        if (adaptive_paged_ && (++timed_steps_ % 32 == 1)) {
            // These backend snapshots require the numerical owner thread.
            // Sampling them sparsely proves real replay versus a flag-only
            // configuration without racing the HTTP metrics reader.
            ggml_cuda_eager_replay_stats replay{};
            ggml_cuda_eager_pool_stats pool{};
            const bool have_replay = ggml_backend_cuda_eager_replay_get_stats(b_.backend_, &replay);
            const bool have_pool = ggml_backend_cuda_get_eager_pool_stats(b_.backend_, &pool);
            std::fprintf(stderr, "[ds41-paged-execution] rows=%zu replay_available=%d "
                "captures=%llu replays=%llu warmups=%llu fallbacks=%llu "
                "last_fallback=%s pool_available=%d pool_limit=%zu pool_physical=%zu\n",
                lane_tokens.size(), int(have_replay),
                (unsigned long long)replay.captures, (unsigned long long)replay.replays,
                (unsigned long long)replay.warmups, (unsigned long long)replay.fallbacks,
                replay.last_fallback, int(have_pool), pool.limit, pool.physical_charge);
        }
#endif
    }
    return finish();
}

bool DeepSeek4SeqEngine::reserve_decode(const StepPlan & plan) {
    std::fill(reserve_growth_.begin(), reserve_growth_.end(), 0);
    std::vector<uint8_t> seen(size_t(slots_.slot_count()),0);
    const bool joint=cohort_mtp_eligible(plan.decode);
    const int maximum_speculative_width=cohort_mtp_configured()?(joint?3:1):5;
    for (const auto & input : plan.decode) {
        if (input.slot < 0 || input.slot >= slots_.slot_count() ||
            input.max_new_tokens < 1 || seen[(size_t)input.slot] ||
            slots_.slot(input.slot).cur_pos >= slots_.max_context()) return false;
        seen[(size_t)input.slot]=1;
        if (adaptive_paged_ && !workspace_execution_ready(decode_workspace_demand(input))) continue;
        reserve_growth_[(size_t)input.slot] = mtp_configured() && input.allow_speculation && !slot_has_images_.at(size_t(input.slot))
            ? std::min({maximum_speculative_width, input.max_new_tokens, slots_.max_context() - slots_.slot(input.slot).cur_pos}) : 1;
    }
    if(adaptive_paged_ ? slots_.reserve_selected_decode(reserve_growth_) :
                        slots_.reserve_decode(reserve_growth_))return true;
    if(!prefix_store_.empty())prefix_reclaim_requested_=true;
    return false;
}

bool DeepSeek4SeqEngine::restore_kv(int slot, std::string & error) {
    if (slots_.is_active(slot) && slots_.slot(slot).recomputing()) {
        // Parked without a checkpoint: resume as an ordinary chunked prefill
        // over the folded history, which rebuilds paged KV and slot-local
        // state together — so it must be reset exactly as at admission.
        if (!slots_.resume_recompute(slot)) return false;
        reset_deepseek4_paged_slot(b_.paged_cache_, (uint32_t)slot);
        std::fill_n(host_tables_.data() + (size_t)slot * stride_, stride_, -1);
        return true;
    }
    std::vector<int32_t> blocks;
    if (!offload_.restore(slot, blocks, error)) return false;
    if (blocks.size() > stride_) {
        error = "restored DeepSeek4 KV block table exceeds device capacity";
        return false;
    }
    auto * table = host_tables_.data() + static_cast<size_t>(slot) * stride_;
    std::fill_n(table, stride_, -1);
    std::copy(blocks.begin(), blocks.end(), table);
    return true;
}

bool DeepSeek4SeqEngine::kv_recomputable(int slot) const {
    return slot >= 0 && size_t(slot) < slot_has_images_.size() && !slot_has_images_[size_t(slot)];
}

bool DeepSeek4SeqEngine::offload_kv(int slot, size_t bytes, std::string & error) {
    if(adaptive_paged_){error="adaptive paged offload is not admitted";return false;}
    // A slot still staging its image prefix has no paged KV to save yet.
    for (const auto & pending : pending_images_) {
        if (pending.slot == slot) {
            error = "image request is still prefilling";
            return false;
        }
    }
    return offload_.suspend(slot, bytes, error);
}

bool DeepSeek4SeqEngine::evict_kv(int slot, int32_t pending_token,
                                  std::string & error) {
    if (!kv_recomputable(slot)) {
        // Recompute replays token ids; image rows would come back as text.
        error = "image request KV cannot be rebuilt from its tokens";
        return false;
    }
    if (slot < 0 || slot >= slots_.slot_count() ||
        !slots_.evict_for_recompute(slot, pending_token)) {
        error = "slot history cannot be re-prefilled within the paged KV pool";
        return false;
    }
    mtp_slots_.at(size_t(slot)).reset();
    target_features_.at(size_t(slot)) = {};
    target_windows_.at(size_t(slot)) = {};
    offload_.discard(slot);
    return true;
}

void DeepSeek4SeqEngine::retire(int slot) {
    if (slot>=0 && size_t(slot)<adaptive_slot_generation_.size() &&
            workspace_forecast_owner_.matches(slot,adaptive_slot_generation_[size_t(slot)])) {
        b_.forecast_prefill_workspace(0,false);
        workspace_forecast_owner_.select(-1,0);
    }
    if(adaptive_paged_ && slot>=0 && size_t(slot)<adaptive_slot_generation_.size()) {
        luce::deepseek4::PrefillIntervalOwner owner{slot,adaptive_slot_generation_[size_t(slot)],
            adaptive_request_hash_[size_t(slot)]};
        b_.interval_workspace_permit_.cancel(owner);
        if(b_.interval_workspace_owner_==owner && !b_.interval_workspace_active_)
            b_.interval_workspace_selected_.reset();
    }
    const bool cancelled_growth_owner=adaptive_paged_ && slot==workspace_growth_owner_slot_ &&
        slot>=0 && size_t(slot)<adaptive_slot_generation_.size() &&
        adaptive_slot_generation_[size_t(slot)]==workspace_growth_owner_generation_;
    if (slot >= 0 && size_t(slot) < mtp_slots_.size()) mtp_slots_[size_t(slot)].reset();
    if (slot >= 0 && size_t(slot) < target_features_.size()) {
        if (target_features_[size_t(slot)].owner)
            ggml_backend_synchronize(b_.backend_);
        target_features_[size_t(slot)] = {};
        target_windows_[size_t(slot)] = {};
    }
    if(slot>=0&&size_t(slot)<prefix_events_.size()){
        const auto ticket=prefix_events_[size_t(slot)].ticket;
        // An unreported capture must not leave an unreachable resident lease.
        if(prefix_events_[size_t(slot)].status==PrefixStoreEvent::Status::saved)discard_prefix_store(ticket.checkpoint);
        prefix_events_[size_t(slot)]={};
    }
    if(adaptive_prefill_cohort_ && adaptive_prefill_cohort_->active()) {
        for(size_t i=0;i<4;++i)if(adaptive_prefill_cohort_->request(i).slot==slot)
            adaptive_prefill_cohort_->cancel(i);
    }
    if(slot==adaptive_stager_slot_){
        adaptive_stager_->reset();adaptive_stager_slot_=-1;
    }
    for (auto & pending : pending_images_) {
        if (pending.slot != slot) continue;
        // Stop its encode before its payload may go away.
        if (const auto * images = pending.staged.images.get()) b_.cancel_image_encode(*images);
    }
    pending_images_.erase(std::remove_if(pending_images_.begin(), pending_images_.end(),
                                         [slot](const PendingImage & p) { return p.slot == slot; }),
                          pending_images_.end());
    if (slot >= 0 && size_t(slot) < slot_has_images_.size()) slot_has_images_[size_t(slot)] = 0;
    offload_.discard(slot);
    if (!slots_.is_active(slot)) {
        if (cancelled_growth_owner) {workspace_abort_pending_=true;service_workspace_abort();}
        release_adaptive_activity_if_idle();return;
    }
    slots_.retire(slot);
    reset_deepseek4_paged_slot(b_.paged_cache_, (uint32_t)slot);
    std::fill_n(host_tables_.data() + (size_t)slot * stride_, stride_, -1);
    bool any_active=false;
    for (int i=0;i<slots_.slot_count();++i) any_active=any_active || slots_.is_active(i);
    if (adaptive_paged_ && (cancelled_growth_owner || !any_active)) {
        workspace_abort_pending_=true;
        service_workspace_abort();
    }
    release_adaptive_activity_if_idle();
}

} // namespace luce::common
