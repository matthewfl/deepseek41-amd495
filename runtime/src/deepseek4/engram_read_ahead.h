#pragma once
#include "shared_immutable_array.h"
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
namespace luce::common {
struct DeepSeek4Weights;
struct DeepSeek4EngramTokens;
struct DeepSeek4StepTelemetry;
// Async layer-major Engram reader. Adaptive callers supply admission and pinned
// metadata; only two numerical bands may be outstanding. Consume in layer/band
// order, fence any GPU reads, drop returned owners, then release the band.
// Destruction cancels pending production and joins the IO worker before storage
// or borrowed model/token inputs can be retired.
class DeepSeek4EngramReadAhead {
public:
    using Reservation=std::function<std::unique_ptr<ggml_cuda_workspace_reservation>(size_t)>;
    DeepSeek4EngramReadAhead();
    ~DeepSeek4EngramReadAhead();
    DeepSeek4EngramReadAhead(const DeepSeek4EngramReadAhead&)=delete;
    void start(const DeepSeek4Weights&,const DeepSeek4EngramTokens&,const int32_t*,int,
        const std::vector<int>&,bool scoped=false,
        std::shared_ptr<luce::common::PinnedOwnerPool>metadata={},Reservation reserve={});
    bool active()const;
    bool layer_scoped()const;
    bool wait(int band,int layer,DeepSeek4StepTelemetry*telemetry=nullptr);
    std::vector<float>*buffer(int layer,size_t band);
    std::shared_ptr<luce::deepseek4::SharedImmutableArray<float>>pinned_buffer(int layer,size_t band);
    size_t release_band(int layer,size_t band);
    size_t release_consumed();
private:
    struct Impl;
    std::unique_ptr<Impl>impl_;
};

} // namespace luce::common
