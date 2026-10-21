#pragma once
#include <cstdint>
#include <memory>
struct ggml_backend;
namespace luce::deepseek4 { class AdaptiveMixedRegistry; }
namespace luce::common {
struct DeepSeek4PagedPrefixSnapshots;
// Owns the actual registry journal backup until one paged target round decides
// which rows survive. Destruction discards tentative observations after fence.
class DeepSeek4PagedObservationTransaction {
public:
    DeepSeek4PagedObservationTransaction() = default;
    ~DeepSeek4PagedObservationTransaction();
    DeepSeek4PagedObservationTransaction(const DeepSeek4PagedObservationTransaction &) = delete;
    DeepSeek4PagedObservationTransaction & operator=(const DeepSeek4PagedObservationTransaction &) = delete;
    bool active() const noexcept { return bool(lease_); }
    void adopt(std::shared_ptr<luce::deepseek4::AdaptiveMixedRegistry> runtime,
               ggml_backend * backend, std::shared_ptr<void> lease, uint32_t rows);
    bool commit();
    bool commit_prefix(uint32_t retained, const DeepSeek4PagedPrefixSnapshots *snapshots = nullptr);
    void discard();
private:
    std::shared_ptr<luce::deepseek4::AdaptiveMixedRegistry> runtime_;
    ggml_backend * backend_ = nullptr;
    std::shared_ptr<void> lease_;
    uint32_t rows_ = 0;
};
} // namespace luce::common
