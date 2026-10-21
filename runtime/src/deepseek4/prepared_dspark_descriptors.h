#pragma once

#include "placement/placement_backend.h"
#include <memory>
#include <string>

namespace luce::common {
struct DSparkDrafter;

// Immutable descriptor ownership for a completed server-prepared MTP artifact.
// Weights remain external metadata in core.ctx; no payload, backend buffer,
// projected context, or retained graph pool is allocated by this object.
// resolved_backend supplies the same HIP flash-attention policy as serving.
class PreparedDSparkDescriptors {
  public:
    static std::unique_ptr<PreparedDSparkDescriptors> load(const std::string &prepared_gguf,
                                                           const std::string &catalog,
                                                           PlacementBackend resolved_backend);
    ~PreparedDSparkDescriptors();
    PreparedDSparkDescriptors(const PreparedDSparkDescriptors &) = delete;
    PreparedDSparkDescriptors &operator=(const PreparedDSparkDescriptors &) = delete;
    const DSparkDrafter &drafter() const;
    const std::string &source_identity() const;

  private:
    struct Impl;
    explicit PreparedDSparkDescriptors(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl_;
};
} // namespace luce::common
