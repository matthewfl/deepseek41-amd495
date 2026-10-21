#pragma once
#include "deepseek4_paged_target_features.h"
#include "paged_target_feature_layout.h"
#include "common/pinned_graph_metadata.h"
#include "ggml-cuda.h"
namespace luce::common {
inline std::shared_ptr<PinnedGraphMetadata>
allocate_paged_feature_owner(ggml_backend_t backend, const std::shared_ptr<PinnedOwnerPool> &pool,
                             size_t bytes) {
    const long native_page = ::sysconf(_SC_PAGESIZE);
    if (native_page <= 0 || !bytes || bytes > SIZE_MAX - size_t(native_page - 1))
        throw std::bad_alloc();
    bytes = (bytes + size_t(native_page - 1)) / size_t(native_page) * size_t(native_page);
    auto ticket = ggml_backend_cuda_reserve_workspace(backend, bytes,
                                                      ggml_cuda_workspace_kind::HostGraphBuffer);
    return PinnedGraphMetadata::create(pool, bytes, std::move(ticket));
}
inline DeepSeek4PagedTargetFeatureWindow
allocate_paged_target_feature_window(ggml_backend_t backend,
                                     const std::shared_ptr<PinnedOwnerPool> &pool, size_t rows,
                                     size_t columns) {
    const auto bytes = paged_feature_product(paged_feature_product(rows, columns), sizeof(float));
    auto owner = allocate_paged_feature_owner(backend, pool, bytes);
    return {rows, columns, static_cast<float *>(owner->data()), owner};
}
inline DeepSeek4PagedTargetFeatures
clone_paged_target_features(ggml_backend_t backend, const std::shared_ptr<PinnedOwnerPool> &pool,
                            const DeepSeek4PagedTargetFeatures &source) {
    if (!paged_target_feature_end(source))
        return {};
    const auto bytes =
        paged_feature_product(paged_feature_product(source.rows, source.columns), sizeof(float));
    auto owner = allocate_paged_feature_owner(backend, pool, bytes);
    std::memcpy(owner->data(), source.data, bytes);
    return {source.first_position, source.rows, source.columns,
            static_cast<const float *>(owner->data()), owner};
}
} // namespace luce::common
