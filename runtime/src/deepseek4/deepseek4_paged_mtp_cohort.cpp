#include "deepseek4_paged_mtp_cohort.h"
#include "deepseek4_internal.h"
#include "deepseek4_paged_mtp.h"
#include "common/concurrency/seq_slot_manager.h"
#include <algorithm>
#include <cstring>
#include <limits>
namespace luce::common {
namespace {
size_t add(size_t a, size_t b) {
    if (b > SIZE_MAX - a) throw std::overflow_error("cohort arena sum");
    return a + b;
}
size_t multiply(size_t a, size_t b) {
    if (b && a > SIZE_MAX / b) throw std::overflow_error("cohort arena product");
    return a * b;
}
size_t align(size_t n) { return add(n, 63) / 64 * 64; }
void require_arena(const PagedMtpCohortArena &arena, size_t bytes) {
    if (!arena.owner || !arena.host || arena.bytes < bytes || uintptr_t(arena.host) % 8)
        throw std::invalid_argument("cohort admitted arena");
}
bool overlaps(const PagedMtpCohortArena &a, const PagedMtpCohortArena &b) {
    auto ap = uintptr_t(a.host), bp = uintptr_t(b.host);
    if (a.bytes > UINTPTR_MAX - ap || b.bytes > UINTPTR_MAX - bp)
        throw std::overflow_error("cohort arena address");
    return ap < bp + b.bytes && bp < ap + a.bytes;
}
}
PagedMtpCohortLaneLayout::PagedMtpCohortLaneLayout(
        size_t embedding, size_t vocabulary, size_t columns, size_t stride) {
    if (!embedding || !vocabulary || !columns || !stride)
        throw std::invalid_argument("cohort lane dimensions");
    logits = align(multiply(12 * sizeof(float), embedding));
    features = align(add(logits, multiply(12 * sizeof(float), vocabulary)));
    tables = align(add(features, multiply(12 * sizeof(float), columns)));
    bytes = align(add(tables, multiply(12 * sizeof(int32_t), stride)));
}
PagedMtpCohortJournalLayout::PagedMtpCohortJournalLayout(size_t journal) : journal_bytes(journal) {
    if (!journal || journal % 8) throw std::invalid_argument("cohort journal dimensions");
    // The images form an external HIP buffer, whose base requires 128-byte
    // alignment. Cache-line alignment alone fails for some layer/expert counts.
    const auto gpu_align=[](size_t n) { return add(n,127)/128*128; };
    images = gpu_align(journal);
    merged = gpu_align(add(images, multiply(12, journal)));
    bytes = gpu_align(add(merged, journal));
}
struct DeepSeek4PagedMtpCohort::Impl {
    Options o;
    PagedMtpCohortLaneLayout layout;
    std::optional<PagedMtpCohortJournalLayout> journal_layout;
    DeepSeek4PagedCohortSnapshots snapshots;
    std::array<std::unique_ptr<SeqSlotManager::TargetRound>, 4> reservations;
    std::array<DeepSeek4PagedMtpRollback, 4> rollback;
    std::array<PagedKvSequenceHandle, 4> handles;
    std::array<bool, 4> saved{}, decided{}, consumed{};
    std::array<uint32_t, 4> retained{};
    std::array<int32_t, 12> tokens{}, lane_slots{}, argmax{};
    std::array<int64_t, 12> positions{};
    std::shared_ptr<void> observation_lease;
    bool begun = false, evaluated = false, full_logits = false, done = false, success = false, failed = false;
    explicit Impl(Options options)
        : o(std::move(options)), layout(o.embedding, o.vocabulary, o.feature_columns,
                o.cache ? o.cache->plan.max_blocks_per_sequence : 0) {
        if (!o.backend || !o.cache || !o.slots || !o.embed || !o.poison ||
            !o.commit_observations || !o.discard_observations || o.cache->plan.slots > 4 ||
            !o.cache->plan.slots || o.cache->plan.slots != uint32_t(o.slots->slot_count()) ||
            o.cache->engram_tokens.size() != o.cache->plan.slots)
            throw std::invalid_argument("cohort execution owners");
        require_arena(o.lane_arena, layout.bytes);
        if (o.journal_bytes) {
            journal_layout.emplace(o.journal_bytes);
            require_arena(o.journal_arena, journal_layout->bytes);
            if (!o.begin_observations || overlaps(o.lane_arena, o.journal_arena))
                throw std::invalid_argument("cohort journal ownership");
        } else if (o.begin_observations) throw std::invalid_argument("cohort journal missing arena");
    }
    unsigned char *lane() const { return static_cast<unsigned char *>(o.lane_arena.host); }
    size_t sequence(int slot) const {
        for (size_t s = 0; s < snapshots.manifest.slots; ++s)
            if (snapshots.manifest.sequences[s].slot == slot) return s;
        return 4;
    }
    bool current(size_t s) const {
        int slot = snapshots.manifest.sequences[s].slot;
        if (!o.slots->is_active(slot)) return false;
        const auto &state = o.slots->slot(slot);
        return state.handle.slot == handles[s].slot && state.handle.generation == handles[s].generation &&
            state.cur_pos == int(snapshots.manifest.sequences[s].position);
    }
    void poison() noexcept {
        failed = true;
        try { o.poison(); } catch (...) {}
    }
    bool cancel() noexcept {
        if (done) return !failed;
        bool ok = true;
        try {
            ggml_backend_synchronize(o.backend);
            for (size_t s = 0; s < snapshots.manifest.slots; ++s) {
                if (!reservations[s]) continue;
                if (!current(s)) { ok = false; continue; }
                if (saved[s]) rollback[s].restore(*o.cache);
            }
            ggml_backend_synchronize(o.backend);
            o.discard_observations();
            observation_lease.reset();
            for (auto &reservation : reservations)
                if (reservation) { if (!reservation->rollback()) ok = false; reservation.reset(); }
        } catch (...) { ok = false; }
        if (!ok) poison();
        done = true;
        return ok;
    }
};
DeepSeek4PagedMtpCohort::DeepSeek4PagedMtpCohort(Options options)
    : impl_(std::make_unique<Impl>(std::move(options))) {}
DeepSeek4PagedMtpCohort::~DeepSeek4PagedMtpCohort() { impl_->cancel(); }
bool DeepSeek4PagedMtpCohort::begin(const PagedMtpCohortRows &manifest,
        const std::array<std::vector<int32_t>, 4> &proposals) {
    auto &p = *impl_;
    if (p.begun || p.done) return false;
    try {
        const auto canonical = PagedMtpCohortRows::make(manifest.sequences.data(), manifest.slots,
                                                       p.o.slots->max_context());
        if (canonical.rows != manifest.rows) throw std::invalid_argument("cohort row manifest");
        p.snapshots.manifest = canonical;
        p.begun = true;
        for (size_t s = 0; s < canonical.slots; ++s) {
            const auto &entry = canonical.sequences[s];
            if (!p.o.slots->is_active(entry.slot)) throw std::invalid_argument("cohort inactive slot");
            const auto &slot = p.o.slots->slot(entry.slot);
            p.handles[s] = slot.handle;
            if (slot.handle.generation != entry.generation || slot.cur_pos != int(entry.position) ||
                proposals[s].size() != entry.width)
                throw std::invalid_argument("cohort stale proposal");
            const auto &arena = p.o.rollback_arenas[size_t(entry.slot)];
            require_arena(arena, DeepSeek4PagedMtpRollback::required_bytes(*p.o.cache, entry.width));
            if (overlaps(arena, p.o.lane_arena) ||
                (p.journal_layout && overlaps(arena, p.o.journal_arena)))
                throw std::invalid_argument("cohort arena alias");
            for (size_t prior = 0; prior < s; ++prior)
                if (overlaps(arena, p.o.rollback_arenas[size_t(canonical.sequences[prior].slot)]))
                    throw std::invalid_argument("cohort rollback arena alias");
            auto reservation = p.o.slots->reserve_target_round(entry.slot, proposals[s].data(), int(entry.width));
            if (!reservation) throw std::runtime_error("cohort target reservation unavailable");
            p.reservations[s] = std::make_unique<SeqSlotManager::TargetRound>(std::move(reservation));
        }
        // ALL reservations precede ALL numerical writes and rollback capture.
        for (size_t s = 0; s < canonical.slots; ++s) {
            const auto &entry = canonical.sequences[s];
            const auto &blocks = p.reservations[s]->block_table();
            const auto &arena = p.o.rollback_arenas[size_t(entry.slot)];
            if (blocks.size() != table_stride()) throw std::invalid_argument("cohort page stride");
            p.rollback[s].save(*p.o.cache, uint32_t(entry.slot), int64_t(entry.position), entry.width,
                blocks.data(), blocks.size(), arena.host, arena.bytes);
            p.saved[s] = true;
            auto snapshots = p.rollback[s].snapshots(*p.o.cache, entry.width, arena.owner);
            if (arena.device) snapshots.device_data = static_cast<unsigned char *>(arena.device) +
                (snapshots.data - static_cast<unsigned char *>(arena.host));
            p.snapshots.slot_snapshots[s] = snapshots;
            for (uint32_t local = 0; local < entry.width; ++local) {
                size_t row = canonical.offsets[s] + local;
                p.tokens[row] = proposals[s][local];
                if (p.tokens[row] < 0 || size_t(p.tokens[row]) >= p.o.vocabulary)
                    throw std::invalid_argument("cohort token outside vocabulary");
                p.positions[row] = int64_t(entry.position + local);
                p.lane_slots[row] = entry.slot;
                std::copy(blocks.begin(), blocks.end(), const_cast<int32_t *>(block_tables()) + row * blocks.size());
            }
            // Graph snapshot nodes copy tensor planes only. Seed the CPU
            // Engram-ring prefix exactly as the serial paged target does.
            auto history = p.o.cache->engram_tokens[size_t(entry.slot)];
            for (uint32_t local = 0; local + 1 < entry.width; ++local) {
                history.put(int(entry.position + local), proposals[s][local]);
                std::memcpy(snapshots.data + size_t(local) * snapshots.stride, &history, sizeof(history));
            }
        }
        ggml_backend_synchronize(p.o.backend);
        if (p.journal_layout) {
            p.observation_lease = p.o.begin_observations(canonical,
                static_cast<unsigned char *>(p.o.journal_arena.host) + p.journal_layout->backup,
                p.journal_layout->journal_bytes, p.o.journal_arena.owner);
            if (!p.observation_lease) throw std::runtime_error("cohort observation lease unavailable");
        }
        if (!p.o.embed(p.tokens.data(), int(canonical.rows), embeddings()))
            throw std::runtime_error("cohort embedding preparation failed");
        return true;
    } catch (...) { p.cancel(); return false; }
}
const DeepSeek4PagedCohortSnapshots &DeepSeek4PagedMtpCohort::state_snapshots() const { return impl_->snapshots; }
const int32_t *DeepSeek4PagedMtpCohort::tokens() const { return impl_->tokens.data(); }
const int64_t *DeepSeek4PagedMtpCohort::positions() const { return impl_->positions.data(); }
const int32_t *DeepSeek4PagedMtpCohort::slots() const { return impl_->lane_slots.data(); }
const int32_t *DeepSeek4PagedMtpCohort::block_tables() const { return reinterpret_cast<int32_t *>(impl_->lane() + impl_->layout.tables); }
float *DeepSeek4PagedMtpCohort::embeddings() const { return reinterpret_cast<float *>(impl_->lane()); }
float *DeepSeek4PagedMtpCohort::verification_logits() const { return reinterpret_cast<float *>(impl_->lane() + impl_->layout.logits); }
float *DeepSeek4PagedMtpCohort::verification_features() const { return reinterpret_cast<float *>(impl_->lane() + impl_->layout.features); }
size_t DeepSeek4PagedMtpCohort::rows() const { return impl_->snapshots.manifest.rows; }
size_t DeepSeek4PagedMtpCohort::table_stride() const { return impl_->o.cache->plan.max_blocks_per_sequence; }
uint64_t *DeepSeek4PagedMtpCohort::journal_images() const {
    return impl_->journal_layout ? reinterpret_cast<uint64_t *>(static_cast<unsigned char *>(impl_->o.journal_arena.host) + impl_->journal_layout->images) : nullptr;
}
uint64_t *DeepSeek4PagedMtpCohort::journal_merge_output() const {
    return impl_->journal_layout ? reinterpret_cast<uint64_t *>(static_cast<unsigned char *>(impl_->o.journal_arena.host) + impl_->journal_layout->merged) : nullptr;
}
size_t DeepSeek4PagedMtpCohort::journal_bytes() const { return impl_->o.journal_bytes; }
const PagedMtpCohortArena &DeepSeek4PagedMtpCohort::journal_arena() const { return impl_->o.journal_arena; }
std::shared_ptr<void> DeepSeek4PagedMtpCohort::observation_lease() const {
    return impl_->begun && !impl_->done ? impl_->observation_lease : std::shared_ptr<void>{};
}
bool DeepSeek4PagedMtpCohort::publish_evaluated(const int32_t *values, size_t count, bool logits) {
    auto &p = *impl_;
    if (!p.begun || p.done || p.evaluated || !values || count != rows()) return false;
    for (size_t s = 0; s < p.snapshots.manifest.slots; ++s) if (!p.current(s)) { p.cancel(); return false; }
    for (size_t row = 0; row < count; ++row)
        if (values[row] < 0 || size_t(values[row]) >= p.o.vocabulary) { p.cancel(); return false; }
    ggml_backend_synchronize(p.o.backend);
    std::copy_n(values, count, p.argmax.begin());
    p.full_logits = logits;
    p.evaluated = true;
    return true;
}
bool DeepSeek4PagedMtpCohort::finalize() {
    auto &p = *impl_;
    if (p.done) return p.success;
    if (!p.evaluated) { p.cancel(); return false; }
    bool observation_commit_entered = false;
    try {
        for (size_t s = 0; s < p.snapshots.manifest.slots; ++s)
            if (!p.decided[s] || !p.current(s)) { p.cancel(); return false; }
        ggml_backend_synchronize(p.o.backend);
        // Every fallible numerical restore and the global journal decision
        // precede the first irreversible host reservation publication.
        for (size_t s = 0; s < p.snapshots.manifest.slots; ++s) {
            if (p.retained[s] < p.snapshots.manifest.sequences[s].width)
                p.rollback[s].retain_prefix(*p.o.cache, p.retained[s], p.snapshots.slot_snapshots[s]);
        }
        ggml_backend_synchronize(p.o.backend);
        observation_commit_entered = true;
        if (!p.o.commit_observations(p.snapshots.manifest, p.retained)) { p.cancel(); return false; }
        for (size_t s = 0; s < p.snapshots.manifest.slots; ++s) {
            if (!p.reservations[s]->commit(int(p.retained[s]))) {
                p.poison(); p.done = true; return false;
            }
            p.reservations[s].reset();
        }
        ggml_backend_synchronize(p.o.backend);
        p.observation_lease.reset();
        p.success = true; p.done = true;
        return true;
    } catch (...) { if (observation_commit_entered) p.poison(); p.cancel(); return false; }
}
bool DeepSeek4PagedMtpCohort::cancel() noexcept { return impl_->cancel(); }
bool DeepSeek4PagedMtpCohort::terminal() const noexcept { return impl_->done; }
bool DeepSeek4PagedMtpCohort::succeeded() const noexcept { return impl_->success; }
bool DeepSeek4PagedMtpCohort::poisoned() const noexcept { return impl_->failed; }
DeepSeek4PagedMtpCohortTarget::DeepSeek4PagedMtpCohortTarget(SeqSlotManager &manager, int slot)
    : manager_(manager), slot_(slot), generation_(manager.is_active(slot) ? manager.slot(slot).handle.generation : 0),
      handle_slot_(manager.is_active(slot) ? manager.slot(slot).handle.slot : UINT32_MAX) {
    if (!generation_) throw std::invalid_argument("cohort proxy inactive slot");
}
bool DeepSeek4PagedMtpCohortTarget::bind(std::shared_ptr<DeepSeek4PagedMtpCohort> cohort) {
    if (!cohort || (cohort_ && !cohort_->terminal()) || !manager_.is_active(slot_) ||
        manager_.slot(slot_).handle.generation != generation_ || manager_.slot(slot_).handle.slot != handle_slot_)
        return false;
    auto &p = *cohort->impl_;
    const auto s = p.sequence(slot_);
    if (!p.begun || p.done || s == 4 || !p.current(s)) return false;
    cohort_ = std::move(cohort);
    return true;
}
bool DeepSeek4PagedMtpCohortTarget::verify_bounded(const std::vector<int32_t> &input, int position,
        std::vector<int32_t> &argmax, DSparkSpan<float> logits, DSparkSpan<float> features) {
    if (!cohort_) return false;
    auto &p = *cohort_->impl_;
    const auto s = p.sequence(slot_);
    if (s == 4 || !p.evaluated || p.done || p.decided[s] || !p.current(s)) return false;
    const auto &entry = p.snapshots.manifest.sequences[s];
    const auto offset = p.snapshots.manifest.offsets[s];
    if (position != int(entry.position) || input.size() != entry.width ||
        !std::equal(input.begin(), input.end(), p.tokens.begin() + offset) ||
        features.size() < entry.width * p.o.feature_columns || !features.data() ||
        (logits.size() && (!p.full_logits || logits.size() < entry.width * p.o.vocabulary || !logits.data())))
        return false;
    argmax.assign(p.argmax.begin() + offset, p.argmax.begin() + offset + entry.width);
    std::copy_n(cohort_->verification_features() + offset * p.o.feature_columns,
                entry.width * p.o.feature_columns, features.data());
    if (logits.size()) std::copy_n(cohort_->verification_logits() + offset * p.o.vocabulary,
                entry.width * p.o.vocabulary, logits.data());
    p.consumed[s] = true;
    return true;
}
bool DeepSeek4PagedMtpCohortTarget::verify(const std::vector<int32_t> &input, int position,
        std::vector<int32_t> &argmax, std::vector<float> *logits, std::vector<float> &features) {
    if (!cohort_) return false;
    const auto sequence = cohort_->impl_->sequence(slot_);
    if (sequence == 4 || cohort_->terminal() ||
        input.size() != cohort_->impl_->snapshots.manifest.sequences[sequence].width) return false;
    features.resize(input.size() * cohort_->impl_->o.feature_columns);
    if (logits) logits->resize(input.size() * cohort_->impl_->o.vocabulary);
    return verify_bounded(input, position, argmax,
        logits ? DSparkSpan<float>{logits->data(), logits->size()} : DSparkSpan<float>{},
        {features.data(), features.size()});
}
bool DeepSeek4PagedMtpCohortTarget::commit(int retained) {
    if (!cohort_ || retained < 0) return false;
    auto &p = *cohort_->impl_;
    const auto s = p.sequence(slot_);
    if (s == 4 || !p.evaluated || p.done || p.decided[s] || !p.consumed[s] || !p.current(s) ||
        uint32_t(retained) > p.snapshots.manifest.sequences[s].width) return false;
    p.decided[s] = true; p.retained[s] = uint32_t(retained);
    return true;
}
void DeepSeek4PagedMtpCohortTarget::cancel() noexcept {
    if (!cohort_) return;
    const auto &p = *cohort_->impl_;
    const auto s = p.sequence(slot_);
    if (s < 4 && p.decided[s]) return;
    cohort_->cancel();
}
int DeepSeek4PagedMtpCohortTarget::position() const {
    if (cohort_) {
        const auto &p = *cohort_->impl_;
        const auto s = p.sequence(slot_);
        if (s < 4 && p.decided[s] && (!p.done || p.success)) return int(p.snapshots.manifest.sequences[s].position + p.retained[s]);
    }
    return manager_.is_active(slot_) ? manager_.slot(slot_).cur_pos : -1;
}
int DeepSeek4PagedMtpCohortTarget::max_context() const { return manager_.max_context(); }
} // namespace luce::common
