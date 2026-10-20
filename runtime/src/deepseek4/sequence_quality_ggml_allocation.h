#pragma once
#include "../common/pinned_ggml_context.h"
#include "../common/pinned_graph_metadata.h"
#include "../common/reserve_graph_arena.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "sequence_quality_allocation.h"
namespace luce::common {
inline thread_local ggml_backend_t sequence_quality_backend = nullptr;
inline ggml_context *quality_ggml_init(ggml_init_params p) {
  auto *b = sequence_quality_allocation;
  if (b && b->failed)
    return nullptr;
  const bool logical_owned = p.mem_buffer == nullptr;
  // Match GGML's zero-sized default before admitting the external replacement.
  if (logical_owned && p.mem_size == 0)
    p.mem_size = GGML_MEM_ALIGN;
  if (b && logical_owned && !b->admit(p.mem_size, false, "ggml_context"))
    return nullptr;
  ggml_context *ctx = nullptr;
  try {
    if (logical_owned && pinned_ggml_environment) {
      auto &environment = *pinned_ggml_environment;
      auto ticket = ggml_backend_cuda_reserve_workspace(
          environment.backend, p.mem_size,
          ggml_cuda_workspace_kind::HostGraphBuffer);
      auto owner = PinnedGraphMetadata::create(environment.pool, p.mem_size,
                                               std::move(ticket));
      ctx = pinned_ggml_init({owner->size(), owner->data(), p.no_alloc},
                             environment.pool, owner);
    } else
      ctx = ggml_init(p);
  } catch (...) {
    if (b && logical_owned)
      b->refund_unowned(p.mem_size);
    throw;
  }
  if (b && logical_owned) {
    if (!ctx)
      b->refund_unowned(p.mem_size);
    else if (!b->remember(ctx, p.mem_size, false, "ggml_context")) {
      ggml_free(ctx);
      b->refund_unowned(p.mem_size);
      return nullptr;
    }
  }
  return ctx;
}
inline ggml_backend_buffer_t quality_alloc_ctx(ggml_context *ctx,
                                               ggml_backend_t backend) {
  auto *b = sequence_quality_allocation;
  size_t n = 0;
  if (b) {
    n = ggml_backend_alloc_ctx_tensors_from_buft_size(
        ctx, ggml_backend_get_default_buffer_type(backend));
    if (!b->admit(n, true, "context_backend_buffer"))
      return nullptr;
  }
  auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
  if (b) {
    if (!buffer)
      b->device -= n;
    else if (!b->remember(buffer, n, true, "context_backend_buffer")) {
      b->device -= n;
      ggml_backend_buffer_free(buffer);
      return nullptr;
    }
  }
  return buffer;
}
inline void quality_ggml_free(ggml_context *ctx) {
  ggml_free(ctx);
  if (sequence_quality_allocation)
    sequence_quality_allocation->release(ctx);
}
inline void quality_buffer_free(ggml_backend_buffer_t buffer) {
  ggml_backend_buffer_free(buffer);
  if (sequence_quality_allocation)
    sequence_quality_allocation->release(buffer);
}
inline void quality_gallocr_free(ggml_gallocr_t alloc) {
  ggml_gallocr_free(alloc);
  if (sequence_quality_allocation)
    sequence_quality_allocation->release(alloc);
}
inline bool quality_alloc_graph(ggml_gallocr_t alloc, ggml_cgraph *graph) {
  auto *b = sequence_quality_allocation;
  if (b) {
    if (b->failed)
      return false;
    // All DS4 graph allocators in this translation unit use one buffer type.
    // A separate sizing allocator avoids changing the live allocator's plan.
    // Required type is supplied by the graph owner's admitted backend.
    if (!sequence_quality_backend)
      return false;
    auto sizing = ggml_gallocr_new(
        ggml_backend_get_default_buffer_type(sequence_quality_backend));
    if (!sizing)
      return false;
    size_t required = 0;
    ggml_gallocr_reserve_n_size(sizing, graph, nullptr, nullptr, &required);
    ggml_gallocr_free(sizing);
    if (!b->grow(alloc, required, true, "graph_backing"))
      return false;
  }
  return ggml_gallocr_alloc_graph(alloc, graph);
}
inline bool quality_reserve_graph_arena(ggml_gallocr_t alloc,
                                        ggml_backend_buffer_type_t buft,
                                        ggml_cgraph *graph, size_t quantum) {
  auto *b = sequence_quality_allocation;
  if (b) {
    if (b->failed)
      return false;
    if (!quantum)
      return false;
    auto sizing = ggml_gallocr_new(buft);
    if (!sizing)
      return false;
    size_t n = 0;
    ggml_gallocr_reserve_n_size(sizing, graph, nullptr, nullptr, &n);
    ggml_gallocr_free(sizing);
    if (n > std::numeric_limits<size_t>::max() - (quantum - 1))
      return false;
    n = ((n + quantum - 1) / quantum) * quantum;
    if (!b->grow(alloc, n, true, "rounded_graph_backing"))
      return false;
  }
  return reserve_graph_arena(alloc, buft, graph, quantum);
}
} // namespace luce::common
