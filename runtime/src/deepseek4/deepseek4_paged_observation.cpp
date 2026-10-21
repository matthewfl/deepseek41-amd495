#include "deepseek4_paged_observation.h"
#include "adaptive_mixed_registry.h"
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
    if (!active()) return true;
    auto stream = reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend_));
    if (!runtime_->commit_paged_batch(stream, rows_)) return false;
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
