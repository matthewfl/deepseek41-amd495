#pragma once
#include "common/pinned_owner_pool.h"
#include "ggml-backend.h"
#include <memory>
namespace luce::common {
// Replicate prompt embeddings into an existing device HC residual using a
// bounded staging buffer. All GPU work completes before temporary owners retire.
bool initialize_prefill_hc(ggml_backend_t backend, const float *embedding,
    ggml_tensor *residual, int embedding_width, int copies, int rows,
    const std::shared_ptr<PinnedOwnerPool> &metadata = {});
} // namespace luce::common
