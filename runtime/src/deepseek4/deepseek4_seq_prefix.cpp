#include "deepseek4_seq_engine.h"
#include "deepseek4_backend.h"
#include "deepseek4_paged_prefix.h"
#include "deepseek4_prefix_snapshot.h"
#include "common/pinned_ggml_context.h"
#include "paged_target_feature_storage.h"
#include "deepseek4_page_layout.h"
#include "adaptive_mixed_registry.h"
#include "common/pinned_graph_metadata.h"
#include "common/pinned_shared_owner.h"
#include <chrono>
#include <cstdio>
#include <cstring>
#include <algorithm>
#include <limits>
#include <stdexcept>
namespace luce::common {
struct DeepSeek4SeqEngine::PrefixPayload {
    PagedKvPrefix pages;
    DeepSeek4PagedTargetFeatures features;
    std::shared_ptr<PinnedGraphMetadata> state;
    size_t state_bytes = 0, scratch_bytes = 0;
    OwnedSnapshot host;
    ggml_context *layout=nullptr;
    ~PrefixPayload(){if(layout)ggml_free(layout);}
    int tokens() const {return host.empty()?int(pages.tokens()):host.cur_pos();}
    explicit PrefixPayload(std::pmr::memory_resource *resource) : pages(resource) {}
};
PrefixStoreRef DeepSeek4SeqEngine::prefix_snapshot_ref(int slot) const {
    if(slot<0)return {};
    const uint64_t id=uint64_t(slot)+1;
    auto found=prefix_store_.find(id);
    if(found==prefix_store_.end()||(!found->second->pages.valid()&&found->second->host.empty()))return {};
    return {id,found->second->tokens()};
}
OwnedSnapshot DeepSeek4SeqEngine::copy_prefix_snapshot(int slot) {
    const auto ref=prefix_snapshot_ref(slot);
    if(!ref.valid())return {};
    return copy_prefix_payload(prefix_store_.at(ref.id));
}
OwnedSnapshot DeepSeek4SeqEngine::take_displaced_prefix_snapshot(int slot) {
    if(slot<0)return {};
    auto found=displaced_prefix_store_.find(uint64_t(slot)+1);
    if(found==displaced_prefix_store_.end())return {};
    auto payload=std::move(found->second);
    displaced_prefix_store_.erase(found);
    return copy_prefix_payload(payload);
}
void DeepSeek4SeqEngine::discard_displaced_prefix_snapshot(int slot) {
    if(slot>=0)displaced_prefix_store_.erase(uint64_t(slot)+1);
}
OwnedSnapshot DeepSeek4SeqEngine::copy_prefix_payload(const std::shared_ptr<PrefixPayload> &payload) {
    const int tokens=payload->tokens();
    ggml_context *ctx=nullptr;
    try {
        if(!payload->host.empty())return OwnedSnapshot::clone_to_host(payload->host.ctx(),tokens,payload->host.last_tok(),
            [this](ggml_context *ctx){return b_.allocate_snapshot_host_buffer(ctx);});
        const auto pool=b_.w_.adaptive_runtime->owner_metadata_pool();
        const size_t metadata_bytes=ggml_tensor_overhead()*8+4096;
        auto ticket=ggml_backend_cuda_reserve_workspace(b_.backend_,metadata_bytes,
            ggml_cuda_workspace_kind::HostGraphBuffer);
        auto metadata=PinnedGraphMetadata::create(pool,metadata_bytes,std::move(ticket));
        ctx=pinned_ggml_init({metadata->size(),metadata->data(),true},pool,metadata);
        if(!ctx)return {};
        define_deepseek4_prefix_snapshot(ctx,b_.paged_cache_,uint32_t(tokens),payload->features);
        auto *buffer=b_.allocate_snapshot_host_buffer(ctx);
        if(!buffer){ggml_free(ctx);return {};}
        OwnedSnapshot out(ctx,buffer,tokens,-1);
        ctx=nullptr; // The independent transport now owns both allocations.
        ggml_backend_synchronize(b_.backend_);
        pack_deepseek4_prefix_snapshot(out.ctx(),b_.paged_cache_,payload->pages.pages().data(),
            payload->pages.pages().size(),uint32_t(tokens),payload->state->data(),
            payload->state_bytes,payload->features);
        return out;
    } catch(const std::bad_alloc &) {
        if(ctx)ggml_free(ctx);
        return {}; // Optional export may be skipped under memory pressure.
    } catch(...) {
        if(ctx)ggml_free(ctx);
        throw;
    }
}
ggml_context *DeepSeek4SeqEngine::prefix_snapshot_layout(int slot) {
    const auto ref=prefix_snapshot_ref(slot);
    if(!ref.valid())return nullptr;
    auto payload=prefix_store_.at(ref.id);
    if(!payload->host.empty())return payload->host.ctx();
    if(payload->layout)return payload->layout;
    ggml_context *ctx=nullptr;
    try {
        auto pool=b_.w_.adaptive_runtime->owner_metadata_pool();
        const size_t bytes=ggml_tensor_overhead()*8+4096;
        auto ticket=ggml_backend_cuda_reserve_workspace(b_.backend_,bytes,ggml_cuda_workspace_kind::HostGraphBuffer);
        auto owner=PinnedGraphMetadata::create(pool,bytes,std::move(ticket));
        ctx=pinned_ggml_init({owner->size(),owner->data(),true},pool,owner);
        if(!ctx)return nullptr;
        define_deepseek4_prefix_snapshot(ctx,b_.paged_cache_,uint32_t(ref.tokens),payload->features);
        payload->layout=ctx;
        return ctx;
    } catch(const std::bad_alloc &) {if(ctx)ggml_free(ctx);return nullptr;}
    catch(...) {if(ctx)ggml_free(ctx);throw;}
}
bool DeepSeek4SeqEngine::adopt_prefix_snapshot(int slot,ggml_context *ctx,
        ggml_backend_buffer_t buffer,int tokens,int32_t last_token) {
    if(!adaptive_paged_||slot<0||tokens<=0||!ctx||!buffer||
       std::strcmp(ggml_backend_buffer_name(buffer),"LOCKED_SNAPSHOT_CPU")!=0)return false;
    const auto capture=paged_target_capture_plan();
    const size_t columns=paged_feature_product(capture.layer_ids.size(),size_t(b_.w_.n_embd));
    DeepSeek4PrefixSnapshotView view;std::string error;
    if(!inspect_deepseek4_prefix_snapshot(ctx,b_.paged_cache_,uint32_t(tokens),columns,
            capture.window_rows,view,error)) {
        std::fprintf(stderr,"[ds41-prefix-import] rejected=%s\n",error.c_str());return false;
    }
    for(auto *tensor=ggml_get_first_tensor(ctx);tensor;tensor=ggml_get_next_tensor(ctx,tensor))
        if(tensor->buffer!=buffer)return false;
    auto pool=b_.w_.adaptive_runtime->owner_metadata_pool();
    auto payload=pinned_shared_owner<PrefixPayload>(pool,pool->resource());
    prefix_store_[uint64_t(slot)+1]=payload;
    // No throwing operation follows ownership transfer. KV materialization
    // waits for ordinary request admission, rather than consuming a live slot.
    payload->host=OwnedSnapshot(ctx,buffer,tokens,last_token);
    return true;
}
size_t DeepSeek4SeqEngine::estimate_prefix_store_bytes(int tokens) const {
    if (!adaptive_paged_ || tokens <= 0 || tokens > max_context())
        return 0;
    size_t bytes = deepseek4_paged_prefix_state_bytes(b_.paged_cache_);
    const auto capture = paged_target_capture_plan();
    if (!capture.layer_ids.empty()) {
        const auto layout = paged_target_feature_layout(capture, b_.w_.n_layer, b_.w_.n_embd,
                                                        b_.w_.n_hc, b_.w_.n_swa);
        if (layout.window_bytes > SIZE_MAX - bytes)
            return 0;
        bytes += layout.window_bytes;
    }
    const auto page_bytes = deepseek4_paged_prefix_page_bytes(b_.paged_cache_);
    // Count retained physical payload conservatively even when it is shared.
    for (const auto &layer : b_.paged_cache_.layers)
        if (layer.ratio)
            for (auto *plane : {layer.comp_kv, layer.index_comp_kv})
                if (plane) {
                    const size_t rows = (size_t(tokens) + DS4_PAGE_TOKENS - 1) / DS4_PAGE_TOKENS *
                                        (DS4_PAGE_TOKENS / layer.ratio);
                    if (rows > (SIZE_MAX - bytes) / plane->nb[1])
                        return 0;
                    bytes += rows * plane->nb[1];
                }
    if (bytes > SIZE_MAX - 4096 || page_bytes > SIZE_MAX - bytes - 4096)
        return 0;
    return bytes + page_bytes + 4096;
}
void DeepSeek4SeqEngine::discard_prefix_store(PrefixStoreRef ref) {
    auto found = prefix_store_.find(ref.id);
    if (found == prefix_store_.end() || found->second->tokens() != ref.tokens)
        return;
    ggml_backend_synchronize(b_.backend_);
    prefix_store_.erase(found);
}
SeqEngine::AdmitResult DeepSeek4SeqEngine::admit_with_prefix(uint64_t request,
                                                             const std::vector<int32_t> &prompt,
                                                             const SamplerCfg &sampler,
                                                             const PrefixStorePlan &plan) {
    using Clock = std::chrono::steady_clock;
    const auto started = Clock::now();
    PrefixStoreAdmission info;
    std::shared_ptr<PrefixPayload> payload;
    if (!plan.restore.empty()) {
        info.restore_attempted = true;
        auto found = prefix_store_.find(plan.restore.id);
        if (plan.restore.valid() && found != prefix_store_.end() && (found->second->pages.valid()||!found->second->host.empty()) &&
            found->second->tokens() == plan.restore.tokens &&
            size_t(plan.restore.tokens) < prompt.size())
            payload = found->second;
        else
            info.invalidated = plan.restore;
    }
    PagedKvPrefixCopy copy;
    auto result = admit_slot(request, prompt, sampler, payload && payload->pages.valid() ? &payload->pages : nullptr, &copy);
    // Inactive checkpoints yield to an arriving request. Active sequences hold
    // their own page references, so cache eviction cannot invalidate inference.
    if (result.status == AdmitResult::Status::busy && slots_.decoding_count() < slot_count()) {
        bool free_slot = false;
        for (int i = 0; i < slot_count(); ++i)
            free_slot |= !slots_.is_active(i);
        if (free_slot && !prefix_store_.empty()) {
            ggml_backend_synchronize(b_.backend_);
            for (auto i = prefix_store_.begin(); i != prefix_store_.end();)
                if (i->second != payload)
                    i = prefix_store_.erase(i);
                else
                    ++i;
            result =
                admit_slot(request, prompt, sampler, payload && payload->pages.valid() ? &payload->pages : nullptr, &copy);
        }
    }
    if (result.status != AdmitResult::Status::admitted)
        return result;
    const int slot = result.slot;
    try {
        if (payload) {
            reclaim_feature_headroom();
            if(!payload->host.empty()) {
                const auto capture=paged_target_capture_plan();
                const size_t columns=paged_feature_product(capture.layer_ids.size(),size_t(b_.w_.n_embd));
                std::vector<uint32_t> blocks;
                ggml_backend_synchronize(b_.backend_);
                const auto view=restore_deepseek4_prefix_snapshot_to_slot(payload->host.ctx(),
                    b_.paged_cache_,slots_,slot,uint32_t(payload->tokens()),columns,capture.window_rows,blocks);
                for(size_t i=0;i<blocks.size();++i)
                    if(!set_block(slot,int(i),int32_t(blocks[i])))
                        throw std::logic_error("imported prefix page table exceeds context");
                DeepSeek4PagedTargetFeatures tail;
                if(view.feature_rows)tail=clone_paged_target_features(b_.backend_,
                    b_.w_.adaptive_runtime->owner_metadata_pool(),
                    {view.feature_first,view.feature_rows,view.feature_columns,view.features,payload});
                store_target_feature_tail(slot,std::move(tail));
            } else {
                if (copy.required())
                    deepseek4_paged_prefix_copy_page(b_.paged_cache_, copy.source, copy.destination,
                                                     static_cast<char *>(payload->state->data()) +
                                                         payload->state_bytes,
                                                     payload->scratch_bytes);
                deepseek4_paged_prefix_restore(b_.paged_cache_, uint32_t(slot), payload->state->data(),
                                               payload->state_bytes);
                ggml_backend_synchronize(b_.backend_);
                store_target_feature_tail(slot, payload->features);
            }
            target_windows_.at(size_t(slot)) = {};
            info.restored = plan.restore;
        }
        if (plan.capture.valid() && plan.capture.checkpoint.tokens > slots_.slot(slot).cur_pos &&
            size_t(plan.capture.checkpoint.tokens) <= prompt.size()) {
            slots_.slot(slot).pending_capture = plan.capture;
            info.capture = plan.capture;
        }
        if (info.restore_attempted)
            info.restore_elapsed_us = std::max<uint64_t>(
                1, std::chrono::duration_cast<std::chrono::microseconds>(Clock::now() - started)
                       .count());
        result.prefix_store = info;
        if (!stage_text_prompt(request, slot, prompt) && !slots_.is_active(slot)) {
            result.status = AdmitResult::Status::failed;
            result.slot = -1;
            result.error = "prefix request staging failed";
        }
    } catch (const std::bad_alloc &) {
        retire(slot);
        result.status=AdmitResult::Status::busy;result.slot=-1;
        result.prefix_store={};result.error="prefix restore awaits workspace capacity";
    } catch (const std::exception &error) {
        retire(slot);
        result.status = AdmitResult::Status::failed;
        result.slot = -1;
        result.error = error.what();
    } catch (...) {
        retire(slot);
        throw;
    }
    return result;
}
PrefixStoreEvent DeepSeek4SeqEngine::capture_prefix(int slot, int completed_tokens,
                                                    const DeepSeek4PagedTargetFeatures *features) {
    PrefixStoreEvent event;
    auto &sequence = slots_.slot(slot);
    const auto ticket = sequence.pending_capture;
    const int position = completed_tokens < 0 ? sequence.cur_pos : completed_tokens;
    if (!ticket.valid() || position < ticket.checkpoint.tokens)
        return event;
    sequence.pending_capture = {};
    event.ticket = ticket;
    if (slot_has_images_.at(size_t(slot))) {
        event.status=PrefixStoreEvent::Status::failed;
        event.error="image prefixes require image-bound cache identity";
        return event;
    }
    const auto started = std::chrono::steady_clock::now();
    try {
        if(displaced_prefix_store_.count(ticket.checkpoint.id))
            throw std::logic_error("previous displaced checkpoint was not claimed");
        if (position != ticket.checkpoint.tokens || position > sequence.cur_pos)
            throw std::logic_error("paged prefix capture missed its exact boundary");
        const auto capture_plan=paged_target_capture_plan();
        const auto capture_bytes=capture_plan.layer_ids.empty()?0:paged_feature_product(
            paged_feature_product(capture_plan.window_rows,
                capture_plan.layer_ids.size()*size_t(b_.w_.n_embd)),sizeof(float));
        reclaim_feature_headroom(capture_bytes);
        auto pool = b_.w_.adaptive_runtime->owner_metadata_pool();
        auto payload = pinned_shared_owner<PrefixPayload>(pool, pool->resource());
        payload->state_bytes = deepseek4_paged_prefix_state_bytes(b_.paged_cache_);
        payload->scratch_bytes = deepseek4_paged_prefix_page_bytes(b_.paged_cache_);
        if (payload->scratch_bytes > SIZE_MAX - payload->state_bytes)
            throw std::overflow_error("paged prefix payload size");
        const size_t bytes = payload->state_bytes + payload->scratch_bytes;
        auto reservation = ggml_backend_cuda_reserve_workspace(
            b_.backend_, bytes, ggml_cuda_workspace_kind::HostGraphBuffer);
        payload->state = PinnedGraphMetadata::create(pool, bytes, std::move(reservation));
        const auto &tail = features ? *features : target_feature_tail(slot);
        if (tail.owner) {
            if (paged_target_feature_end(tail) != position)
                throw std::runtime_error(
                    "prefix feature tail does not end at committed checkpoint");
            payload->features = clone_paged_target_features(b_.backend_, pool, tail);
        }
        PagedKvPrefixCopy copy;
        const auto status = b_.paged_cache_.pool->retain_prefix(sequence.handle, uint32_t(position),
                                                                payload->pages, copy);
        if (status != PagedKvStatus::Ok)
            throw std::runtime_error(paged_kv_status_string(status));
        ggml_backend_synchronize(b_.backend_);
        deepseek4_paged_prefix_save(b_.paged_cache_, uint32_t(slot), payload->state->data(),
                                    payload->state_bytes);
        if (copy.required())
            deepseek4_paged_prefix_copy_page(b_.paged_cache_, copy.source, copy.destination,
                                             static_cast<char *>(payload->state->data()) +
                                                 payload->state_bytes,
                                             payload->scratch_bytes);
        ggml_backend_synchronize(b_.backend_);
        auto previous=prefix_store_.find(ticket.checkpoint.id);
        if(previous!=prefix_store_.end()) {
            // Reserve the displaced-map node before replacing the live entry.
            // Allocation failure therefore leaves the incumbent untouched.
            displaced_prefix_store_[ticket.checkpoint.id]=previous->second;
            previous->second=std::move(payload);
        } else {
            prefix_store_.emplace(ticket.checkpoint.id,std::move(payload));
        }
        event.status = PrefixStoreEvent::Status::saved;
        event.bytes = estimate_prefix_store_bytes(ticket.checkpoint.tokens);
    } catch (const std::exception &error) {
        event.status = PrefixStoreEvent::Status::failed;
        event.error = error.what();
    } catch (...) {
        event.status = PrefixStoreEvent::Status::failed;
        event.error = "paged prefix capture failed";
    }
    event.elapsed_us = std::max<uint64_t>(1, std::chrono::duration_cast<std::chrono::microseconds>(
                                                 std::chrono::steady_clock::now() - started)
                                                 .count());
    return event;
}
int DeepSeek4SeqEngine::completion_prefix_tokens(
        int slot, const std::vector<int32_t> &delivered) const {
    if (!adaptive_paged_ || slot < 0 || slot >= slots_.slot_count() ||
        !slots_.is_active(slot) || slot_has_images_.at(size_t(slot))) return 0;
    const auto &sequence = slots_.slot(slot);
    return delivered_completion_prefix_tokens(sequence.cur_pos,
        sequence.original_prompt_len, sequence.sample_history, delivered);
}

PrefixStoreEvent DeepSeek4SeqEngine::capture_completion_prefix(
        int slot, PrefixCaptureTicket ticket) {
    if (!adaptive_paged_ || slot < 0 || slot >= slots_.slot_count() ||
        !slots_.is_active(slot) || !ticket.valid() ||
        ticket.checkpoint.tokens != slots_.slot(slot).cur_pos)
        throw std::invalid_argument("invalid completion prefix capture boundary");
    slots_.slot(slot).pending_capture = ticket;
    return capture_prefix(slot);
}

} // namespace luce::common
