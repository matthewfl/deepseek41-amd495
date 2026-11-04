#pragma once
#include "deepseek4_dspark_target.h"
#include "paged_mtp_cohort_snapshots.h"
#include <array>
#include <functional>
#include <memory>
struct ggml_backend;
namespace luce::common {
struct DeepSeek4PagedCache;
class SeqSlotManager;
struct PagedMtpCohortArena {
    void *host = nullptr, *device = nullptr;
    size_t bytes = 0;
    std::shared_ptr<void> owner;
};
struct PagedMtpCohortLaneLayout {
    size_t embeddings = 0, logits = 0, features = 0, tables = 0, bytes = 0;
    PagedMtpCohortLaneLayout(size_t embedding, size_t vocabulary, size_t feature_columns, size_t table_stride);
};
struct PagedMtpCohortJournalLayout {
    size_t backup = 0, images = 0, merged = 0, bytes = 0, journal_bytes = 0;
    explicit PagedMtpCohortJournalLayout(size_t journal_bytes);
};
// Transaction owner only. It neither drafts nor evaluates a model graph.
// The caller keeps the numerical provider/slot manager alive and publishes
// scheduler outputs only after finalize() succeeds for the entire cohort.
class DeepSeek4PagedMtpCohort {
public:
    struct Options {
        ggml_backend *backend = nullptr;
        DeepSeek4PagedCache *cache = nullptr;
        SeqSlotManager *slots = nullptr;
        size_t embedding = 0, vocabulary = 0, feature_columns = 0;
        std::function<bool(const int32_t *, int, float *)> embed;
        // Indexed by physical slot; proposals/snapshot arrays use manifest order.
        std::array<PagedMtpCohortArena, 4> rollback_arenas;
        PagedMtpCohortArena lane_arena, journal_arena;
        size_t journal_bytes = 0;
        std::function<std::shared_ptr<void>(const PagedMtpCohortRows &, void *, size_t,
                                           std::shared_ptr<void>)> begin_observations;
        // One caller-owned registry lease covers these callbacks. An exception
        // before publication leaves the lease available to discard/rollback.
        std::function<bool(const PagedMtpCohortRows &, const std::array<uint32_t, 4> &)> commit_observations;
        std::function<void()> discard_observations;
        std::function<void()> poison;
    };
    explicit DeepSeek4PagedMtpCohort(Options);
    ~DeepSeek4PagedMtpCohort();
    DeepSeek4PagedMtpCohort(const DeepSeek4PagedMtpCohort &) = delete;
    // proposals[s] corresponds to manifest.sequences[s], not physical slot s.
    bool begin(const PagedMtpCohortRows &, const std::array<std::vector<int32_t>, 4> &proposals);
    const DeepSeek4PagedCohortSnapshots &state_snapshots() const;
    const int32_t *tokens() const;
    const int64_t *positions() const;
    const int32_t *slots() const;
    const int32_t *block_tables() const;
    float *embeddings() const;
    float *verification_logits() const;
    float *verification_features() const;
    size_t rows() const;
    size_t table_stride() const;
    uint64_t *journal_images() const;
    uint64_t *journal_merge_output() const;
    size_t journal_bytes() const;
    const PagedMtpCohortArena &journal_arena() const;
    // Kept by the graph invocation only; the cohort retains primary ownership.
    std::shared_ptr<void> observation_lease() const;
    // Numerical execution writes ONLY the already owned lane-arena slices.
    // Argmax is copied here before the provider can recycle its output vector.
    bool publish_evaluated(const int32_t *argmax, size_t count, bool full_logits);
    bool finalize();
    bool cancel() noexcept;
    bool terminal() const noexcept;
    bool succeeded() const noexcept;
    bool poisoned() const noexcept;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend class DeepSeek4PagedMtpCohortTarget;
};
// Reusable per-request proxy installed in DSparkTargetSession once. prepare()
// does not require a bound cohort. bind() occurs after all proposals are known.
class DeepSeek4PagedMtpCohortTarget final : public DSparkTargetOperations {
public:
    DeepSeek4PagedMtpCohortTarget(SeqSlotManager &, int slot);
    bool bind(std::shared_ptr<DeepSeek4PagedMtpCohort>);
    bool verify(const std::vector<int32_t> &, int, std::vector<int32_t> &,
                std::vector<float> *, std::vector<float> &) override;
    bool verify_bounded(const std::vector<int32_t> &, int, std::vector<int32_t> &,
                        DSparkSpan<float>, DSparkSpan<float>) override;
    bool commit(int retained_rows) override;
    void cancel() noexcept override;
    int position() const override;
    int max_context() const override;
private:
    SeqSlotManager &manager_;
    int slot_;
    uint64_t generation_;
    uint32_t handle_slot_;
    std::shared_ptr<DeepSeek4PagedMtpCohort> cohort_;
};
} // namespace luce::common
