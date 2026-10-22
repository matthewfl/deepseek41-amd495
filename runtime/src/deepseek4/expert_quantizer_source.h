#include "deepseek4_cpu_roctx.h"
#pragma once
#include "../common/official_fp4_index.h"
#include "common/mandatory_workspace_bank.h"
#include "expert_candidate_store.h"
#include "expert_sample_candidate.h"
#include <memory>
#include <memory_resource>
#include <sys/mman.h>

namespace luce::deepseek4::quantization {
// Exactly one idle job may own this admitted scratch reservation. CPU-only;
// serving versions are copied into their independently event-leased HIP owner.
class PinnedQuantArena {
    void *mapping_ = nullptr;
    size_t bytes_ = 0;
    std::unique_ptr<std::pmr::monotonic_buffer_resource> resource_;
    std::shared_ptr<common::MandatoryWorkspaceBank> bank_;
    common::MandatoryWorkspaceBank::Ticket ticket_;

  public:
    static constexpr size_t reservation = 64u << 20;
    explicit PinnedQuantArena(std::shared_ptr<common::MandatoryWorkspaceBank> bank = {})
        : bank_(std::move(bank)) {
        if (bank_) {
            ticket_ =
                bank_->try_acquire(reservation, common::MandatoryWorkspaceBank::Domain::Quality);
            if (!ticket_)
                throw maintenance::IdleCancelled();
        }
        mapping_ =
            mmap(nullptr, reservation, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (mapping_ == MAP_FAILED) {
            mapping_ = nullptr;
            throw std::bad_alloc();
        }
        if (mlock(mapping_, reservation)) {
            munmap(mapping_, reservation);
            mapping_ = nullptr;
            throw std::runtime_error("quantization scratch mlock failed");
        }
        bytes_ = reservation;
        if (ticket_)
            ticket_.mark_materialized();
        try {
            resource_ = std::make_unique<std::pmr::monotonic_buffer_resource>(
                mapping_, bytes_, std::pmr::null_memory_resource());
        } catch (...) {
            if (munmap(mapping_, bytes_) == 0 && ticket_)
                bank_->retire_after_physical_free(std::move(ticket_), false);
            mapping_ = nullptr;
            throw;
        }
    }
    ~PinnedQuantArena() {
        resource_.reset();
        if (mapping_ && munmap(mapping_, bytes_) == 0 && ticket_)
            bank_->retire_after_physical_free(std::move(ticket_), false);
    }
    PinnedQuantArena(const PinnedQuantArena &) = delete;
    PinnedQuantArena &operator=(const PinnedQuantArena &) = delete;
    std::pmr::memory_resource *resource() { return resource_.get(); }
};
// Caller MUST hold shared baseline/group leases while obtaining these views.
// prepare_source copies them into the pinned job arena before returning.
struct IncumbentView {
    int type = 0;
    size_t rows = 0, cols = 0;
    std::span<const uint8_t> bytes;
    // Reader overrides pointer access: HIP VMM addresses are not CPU-readable.
    std::function<void(void *, size_t)> read;
    size_t read_bytes = 0;
};
struct SourceJob {
    // Declared first so all PMR payloads die before their backing arena.
    std::shared_ptr<PinnedQuantArena> arena;
    std::array<std::pmr::vector<uint8_t>, 6> official_parts;
    NativeExpert official;
    CompactExpert incumbent;
    Provenance provenance;
    explicit SourceJob(std::shared_ptr<PinnedQuantArena> a)
        : arena(std::move(a)), official_parts{std::pmr::vector<uint8_t>(arena->resource()),
                                              std::pmr::vector<uint8_t>(arena->resource()),
                                              std::pmr::vector<uint8_t>(arena->resource()),
                                              std::pmr::vector<uint8_t>(arena->resource()),
                                              std::pmr::vector<uint8_t>(arena->resource()),
                                              std::pmr::vector<uint8_t>(arena->resource())},
          incumbent{CompactProjection(0, 0, 0, arena->resource()),
                    CompactProjection(0, 0, 0, arena->resource()),
                    CompactProjection(0, 0, 0, arena->resource())} {}
};
// Official OpenRange holds validated source FDs through each exact component
// read and rechecks identity. No whole-model decode or temporary source copy.
inline std::unique_ptr<SourceJob>
prepare_source(const ds41_official::Index &index, int layer, int expert,
               std::span<const IncumbentView, 3> incumbent, const Checkpoint &alive,
               std::shared_ptr<common::MandatoryWorkspaceBank> workspace = {}) {
    common::DeepSeek4CpuRoctxRange range("ds4.quant.prepare_source",
        common::deepseek4_cpu_roctx_metadata(layer, expert));
    checkpoint(alive);
    const auto &ranges = index.lookup(layer, expert);
    if (index.dim != 5120 || index.inter != 2304)
        throw std::invalid_argument("official expert dimensions");
    auto out =
        std::make_unique<SourceJob>(std::make_shared<PinnedQuantArena>(std::move(workspace)));
    out->provenance.layer = layer;
    out->provenance.expert = expert;
    out->provenance.source_identity = index.source_identity;
    for (int slot = 0; slot < 6; ++slot) {
        checkpoint(alive);
        auto &bytes = out->official_parts[slot];
        bytes.resize(ranges.parts[slot].bytes);
        ds41_official::OpenRange source(ranges.parts[slot]);
        out->provenance.official_component_hashes[slot] =
            source.read_into(bytes.data(), bytes.size());
        checkpoint(alive);
    }
    for (int p = 0; p < 3; ++p) {
        const auto &src = incumbent[p];
        const size_t rows = p == 2 ? 5120 : 2304, cols = p == 2 ? 2304 : 5120;
        if (src.type != (p == 2 ? 10 : 16) || src.rows != rows || src.cols != cols)
            throw std::invalid_argument("leased incumbent format/geometry");
        auto &dst = out->incumbent[p];
        dst.type = src.type;
        dst.rows = src.rows;
        dst.cols = src.cols;
        const size_t source_bytes = src.read ? src.read_bytes : src.bytes.size();
        if (source_bytes != rows * dst.row_bytes())
            throw std::invalid_argument("incumbent exact byte length");
        checkpoint(alive);
        dst.payload.resize(source_bytes);
        if (src.read)
            src.read(dst.payload.data(), dst.payload.size());
        else {
            if (!src.bytes.data())
                throw std::invalid_argument("incumbent CPU source absent");
            std::memcpy(dst.payload.data(), src.bytes.data(), dst.payload.size());
        }
        checkpoint(alive);
        dst.validate();
        out->provenance.incumbent_component_hashes[p] =
            ds41_official::detail::sha256(dst.payload.data(), dst.payload.size());
        out->official[p] = {rows, cols, out->official_parts[p], out->official_parts[p + 3]};
        out->official[p].validate();
    }
    checkpoint(alive);
    return out;
}
inline std::optional<Candidate> evaluate_job(SourceJob &job,
                                             const maintenance::SampleBatch &current,
                                             const maintenance::SampleBatch &older,
                                             const maintenance::IdleLease &lease,
                                             float clamp = 10.f) {
    common::DeepSeek4CpuRoctxRange range("ds4.quant.evaluate",
        common::deepseek4_cpu_roctx_metadata(job.provenance.layer, job.provenance.expert));
    if (current.layer != job.provenance.layer || current.expert != job.provenance.expert)
        throw std::invalid_argument("sample/source expert mismatch");
    auto result = evaluate_samples(job.official, job.incumbent, current, older, lease, clamp,
                                   job.arena->resource());
    if (result) {
        result->resource_owner = job.arena;
        job.provenance.generation = current.generation;
        job.provenance.calibration_hash = result->calibration_hash;
        job.provenance.current_hash = result->current_hash;
        job.provenance.older_hash = result->older_hash;
    }
    return result;
}
} // namespace luce::deepseek4::quantization
