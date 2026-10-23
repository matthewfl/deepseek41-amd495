#include "deepseek4_paged_target.h"
#include "paged_mtp_target_memory.h"
#include "deepseek4_internal.h"
#include "deepseek4_paged_mtp.h"
#include "deepseek4_paged_observation.h"
#include "common/concurrency/seq_slot_manager.h"
#include "common/pinned_graph_metadata.h"
#include "ggml-cuda/ds41-sample-layout.h"
#include <algorithm>
#include <array>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace luce::common {
namespace paged_target_detail {
constexpr uint32_t max_rows = 5;
size_t add(size_t a, size_t b) {
    if (b > SIZE_MAX - a) throw std::overflow_error("paged target scratch size");
    return a + b;
}
size_t multiply(size_t a, size_t b) {
    if (b && a > SIZE_MAX / b) throw std::overflow_error("paged target scratch size");
    return a * b;
}
size_t align(size_t n) { return add(n, 63) / 64 * 64; }
struct Layout : PagedMtpTargetMemoryLayout {
    Layout(const DeepSeek4Weights &w,const DeepSeek4PagedCache &cache,size_t capture)
        : PagedMtpTargetMemoryLayout(deepseek4_paged_mtp_rollback_bytes(cache,max_rows),
              size_t(w.n_embd),size_t(w.n_vocab),capture,cache.plan.max_blocks_per_sequence,
              sizeof(ds41_sample_row),
              plan_paged_mtp_journal_images(size_t(w.n_layer),size_t(w.n_expert),sizeof(ds41_sample_tail))) {
        if (w.n_embd<=0 || w.n_vocab<=0 || capture>size_t(w.n_layer))
            throw std::invalid_argument("paged target scratch geometry");
    }
};
} // namespace paged_target_detail
using paged_target_detail::Layout;
using paged_target_detail::max_rows;

struct DeepSeek4PagedTargetRound::Impl {
    ggml_backend_t backend;
    int device;
    const DeepSeek4Weights & weights;
    DeepSeek4PagedCache * cache;
    SeqSlotManager & slots;
    int slot;
    std::vector<int> capture;
    std::shared_ptr<PinnedGraphMetadata> scratch;
    std::function<void()> poison;
    Layout layout;
    std::unique_ptr<SeqSlotManager::TargetRound> reservation;
    DeepSeek4PagedMtpRollback rollback;
    DeepSeek4PagedPrefixSnapshots snapshots;
    DeepSeek4PagedObservationTransaction observations;
    std::array<int32_t, max_rows> tokens{}, lane_slots{};
    std::array<int64_t, max_rows> positions{};
    std::array<uint8_t, max_rows> want{};
    std::vector<float> unused_logits;
    std::vector<int32_t> argmax;
    uint32_t count = 0, retained = 0;
    int position = -1;
    bool failed = false, complete = false, saved = false;

    Impl(ggml_backend_t b, int d, const DeepSeek4Weights & w,
         DeepSeek4PagedCache & c, SeqSlotManager & s, int id,
         std::vector<int> ids, std::shared_ptr<PinnedGraphMetadata> memory,
         std::function<void()> mark_poison)
        : backend(b), device(d), weights(w), cache(&c), slots(s), slot(id),
          capture(std::move(ids)), scratch(std::move(memory)), poison(std::move(mark_poison)),
          layout(w, *cache, capture.size()) {
        if (!backend || !scratch || scratch->size() < layout.total || !poison ||
            slot < 0 || uint32_t(slot) >= cache->plan.slots)
            throw std::invalid_argument("paged target round ownership/admission");
        for (int layer : capture)
            if (layer < 0 || layer >= w.n_layer)
                throw std::invalid_argument("paged target capture layer");
    }
    unsigned char * bytes() const { return static_cast<unsigned char *>(scratch->data()); }
    float * embeddings() const { return reinterpret_cast<float *>(bytes() + layout.embeddings); }
    float * logits() const { return reinterpret_cast<float *>(bytes() + layout.logits); }
    float * features() const { return reinterpret_cast<float *>(bytes() + layout.features); }
    int32_t * tables() const { return reinterpret_cast<int32_t *>(bytes() + layout.tables); }
    uint64_t * rows() const { return reinterpret_cast<uint64_t *>(bytes() + layout.rows); }
    void mark_failed() noexcept {
        failed = true;
        try { poison(); } catch (...) {}
    }
    bool run(uint32_t n, bool defer, DeepSeek4StepTelemetry *telemetry) {
        return deepseek4_paged_gathered_step(backend, device, weights, *cache,
            embeddings(), tokens.data(), positions.data(), lane_slots.data(), n, tables(),
            cache->plan.max_blocks_per_sequence, false, want.data(), unused_logits, argmax,
            nullptr, nullptr, telemetry, weights.adaptive_runtime ? rows() : nullptr,
            logits(), size_t(max_rows) * weights.n_vocab, &capture, features(),
            size_t(max_rows) * capture.size() * weights.n_embd,
            defer ? &observations : nullptr,
            n > 1 ? &snapshots : nullptr);
    }
    bool cancel() noexcept {
        if (complete) return !failed;
        try {
            ggml_backend_synchronize(backend);
            observations.discard();
            if (saved) rollback.restore(*cache);
            ggml_backend_synchronize(backend);
            if (reservation && !reservation->rollback()) {
                mark_failed();
                return false;
            }
            reservation.reset();
            rollback.clear();
            complete = true;
            retained = 0;
            return true;
        } catch (...) {
            mark_failed();
            return false;
        }
    }
};

size_t DeepSeek4PagedTargetRound::scratch_bytes(
        const DeepSeek4Weights & w, const DeepSeek4PagedCache & cache, size_t capture) {
    return Layout(w, cache, capture).total;
}
DeepSeek4PagedTargetRound::DeepSeek4PagedTargetRound(
        ggml_backend * backend, int device, const DeepSeek4Weights & weights,
        DeepSeek4PagedCache & cache, SeqSlotManager & slots, int slot,
        std::vector<int> capture, std::shared_ptr<PinnedGraphMetadata> scratch,
        std::function<void()> poison) {
    impl_ = std::make_unique<Impl>(backend, device, weights, cache, slots, slot,
                                  std::move(capture), std::move(scratch), std::move(poison));
}
DeepSeek4PagedTargetRound::~DeepSeek4PagedTargetRound() { if (impl_) impl_->cancel(); }
DeepSeek4PagedTargetRound::DeepSeek4PagedTargetRound(DeepSeek4PagedTargetRound &&) noexcept = default;
bool DeepSeek4PagedTargetRound::verify(
        const int32_t * input, uint32_t count, const uint64_t * adaptive_rows, bool want_full_logits, DeepSeek4StepTelemetry *telemetry) {
    auto & p = *impl_;
    if (p.reservation || p.complete || p.failed || !input || !count || count > max_rows ||
        (p.weights.adaptive_runtime && !adaptive_rows)) return false;
    try {
        auto lease = p.slots.reserve_target_round(p.slot, input, int(count));
        if (!lease) return false;
        p.reservation = std::make_unique<SeqSlotManager::TargetRound>(std::move(lease));
        p.position = p.reservation->append().position;
        p.count = count;
        std::copy_n(input, count, p.tokens.begin());
        const auto & blocks = p.reservation->block_table();
        if (blocks.size() != p.cache->plan.max_blocks_per_sequence)
            throw std::invalid_argument("paged target cache/pool geometry mismatch");
        for (uint32_t i = 0; i < count; ++i) {
            p.positions[i] = p.position + i;
            p.lane_slots[i] = p.slot;
            p.want[i] = want_full_logits ? 1 : 0;
            std::copy(blocks.begin(), blocks.end(), p.tables() + size_t(i) * blocks.size());
        }
        if (adaptive_rows) std::memcpy(p.rows(), adaptive_rows, size_t(count) * sizeof(ds41_sample_row));
        p.rollback.save(*p.cache, uint32_t(p.slot), p.position, count, blocks.data(), blocks.size(),
                         p.bytes(), p.layout.embeddings);
        p.saved = true;
        p.snapshots = p.rollback.snapshots(*p.cache, max_rows, p.scratch);
        if (count > 1) {
            auto *mapped = static_cast<unsigned char *>(p.scratch->mapped_device_data());
            p.snapshots.device_data = mapped + (p.snapshots.data-p.bytes());
            if (p.weights.adaptive_runtime) {
                p.snapshots.journal_data = p.bytes()+p.layout.journals;
                p.snapshots.journal_device_data = mapped+p.layout.journals;
                p.snapshots.journal_layers = size_t(p.weights.n_layer);
                p.snapshots.journal_layer_bytes = (2*size_t(p.weights.n_expert))*8+sizeof(ds41_sample_tail);
                p.snapshots.journal_prefixes = max_rows-1;
            }
        }
        // Engram lookup history is a CPU ring; snapshot only its accepted
        // prefix here. Tensor state images are produced in chronological graph
        // order during the single verification pass.
        DeepSeek4EngramTokens history;
        std::memcpy(&history,p.bytes(),sizeof(history));
        for (uint32_t t=0;t+1<count;++t) {
            if (p.weights.engram_runtime && p.weights.engram_runtime->n_layers() > 0)
                history.put(p.position+int(t),input[t]);
            std::memcpy(p.snapshots.data+size_t(t)*p.snapshots.stride,
                        &history,sizeof(history));
        }
        if (!p.weights.embedder.embed(input, int(count), p.embeddings()) || !p.run(count, true, telemetry)) {
            p.cancel();
            return false;
        }
        return true;
    } catch (...) { p.cancel(); throw; }
}
bool DeepSeek4PagedTargetRound::commit(uint32_t retained) {
    auto & p = *impl_;
    if (!p.reservation || p.complete || p.failed || retained > p.count) return false;
    try {
        if (retained == p.count) {
            if (!p.observations.commit()) { p.cancel(); return false; }
        } else {
            ggml_backend_synchronize(p.backend);
            p.rollback.retain_prefix(*p.cache,retained,p.snapshots);
            if (!p.observations.commit_prefix(retained,&p.snapshots)) { p.cancel(); return false; }
        }
        ggml_backend_synchronize(p.backend);
        if (!p.reservation->commit(int(retained))) {
            p.mark_failed();
            return false;
        }
        p.retained = retained;
        p.complete = true;
        p.reservation.reset();
        p.rollback.clear();
        return true;
    } catch (...) { p.cancel(); throw; }
}
bool DeepSeek4PagedTargetRound::cancel() noexcept { return impl_->cancel(); }
bool DeepSeek4PagedTargetRound::poisoned() const noexcept { return impl_->failed; }
const std::vector<int32_t> & DeepSeek4PagedTargetRound::argmax() const { return impl_->argmax; }
const float * DeepSeek4PagedTargetRound::logits() const { return impl_->logits(); }
const float * DeepSeek4PagedTargetRound::verification_features() const { return impl_->features(); }
DeepSeek4PagedTargetFeatures DeepSeek4PagedTargetRound::features() const {
    const auto & p = *impl_;
    if (!p.complete || p.failed) return {};
    return {p.position, p.retained,
            p.capture.size() * size_t(p.weights.n_embd), p.features(), p.scratch};
}
} // namespace luce::common
