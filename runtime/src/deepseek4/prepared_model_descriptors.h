#pragma once
#include "deepseek4_verification_sizing.h"
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>
namespace luce::common {
struct PreparedModelDescriptorRequest {
    uint32_t slots = 0;
    uint32_t max_context = 0;
    uint32_t physical_blocks = 0;
    std::optional<luce::deepseek4::GraphBackendCapabilities> backend_capabilities;
    std::vector<int> capture_layers;
    bool images = false;
};
// Owned, non-executable model/cache metadata from a completed server-prepared
// GGUF, authenticated against its official checkpoint catalog. No GPU, expert
// payload, Engram row, or checkpoint weight is materialized by this factory.
class PreparedModelDescriptors {
  public:
    static std::unique_ptr<PreparedModelDescriptors>
    load(const std::string &prepared_gguf, const std::string &catalog,
         const PreparedModelDescriptorRequest &request);
    ~PreparedModelDescriptors();
    PreparedModelDescriptors(const PreparedModelDescriptors &) = delete;
    PreparedModelDescriptors &operator=(const PreparedModelDescriptors &) = delete;
    const DeepSeek4Weights &weights() const;
    DeepSeek4PagedCache &cache();
    const DeepSeek4VerificationSizingInputs &verification_inputs() const;
    const std::string &source_identity() const;

  private:
    struct Impl;
    explicit PreparedModelDescriptors(std::unique_ptr<Impl>);
    std::unique_ptr<Impl> impl_;
};
} // namespace luce::common
