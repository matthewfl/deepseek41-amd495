#include "deepseek4_paged_observation.h"
#include "adaptive_mixed_registry.h"
#include "deepseek4_paged_prefix_snapshots.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <stdexcept>
namespace luce::common {
DeepSeek4PagedObservationTransaction::~DeepSeek4PagedObservationTransaction() {
    try { discard(); } catch (...) { /* Registry transaction owns failure state. */ }
}
void DeepSeek4PagedObservationTransaction::adopt(
        std::shared_ptr<luce::deepseek4::AdaptiveMixedRegistry> runtime,
        ggml_backend * backend, std::shared_ptr<void> lease, uint32_t rows) {
    if (active() || !runtime || !backend || !lease || !rows || rows > 5)
        throw std::invalid_argument("paged target observation transaction");
    runtime_ = std::move(runtime);
    backend_ = backend;
    lease_ = std::move(lease);
    rows_ = rows;
}
bool DeepSeek4PagedObservationTransaction::commit() {
    return commit_prefix(rows_);
}
bool DeepSeek4PagedObservationTransaction::commit_prefix(uint32_t retained,const DeepSeek4PagedPrefixSnapshots *snapshots) {
    if (!active()) return true;
    if (retained > rows_) throw std::invalid_argument("paged observation prefix");
    if (!retained) { discard(); return true; }
    auto stream = reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend_));
    if (retained < rows_) {
        if (!snapshots) throw std::logic_error("accepted observation prefix image missing");
        runtime_->restore_paged_journal_prefix(stream,snapshots->journal_data,
            snapshots->journal_layer_bytes,snapshots->journal_layers,
            snapshots->journal_prefixes,retained);
    }
    if (!runtime_->commit_paged_batch(stream, retained)) return false;
    discard();
    return true;
}
void DeepSeek4PagedObservationTransaction::discard() {
    if (backend_ && lease_) ggml_backend_synchronize(backend_);
    lease_.reset();
    runtime_.reset();
    backend_ = nullptr;
    rows_ = 0;
}
} // namespace luce::common
