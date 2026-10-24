#pragma once
#include <cstdint>
#include "dspark_host_scratch.h"
#include <vector>

namespace luce::common {
struct DeepSeek4StepTelemetry;
// Numerical ownership boundary for the existing DSpark proposal/accept loop.
// verify owns one tentative target round until commit/cancel. Implementations
// reserve their own private pages, rollback payload and observation journal;
// no tentative GPU pointer or transaction may survive either terminal call.
class DSparkTargetOperations {
public:
    virtual ~DSparkTargetOperations() = default;
    // Optional request-owned accumulator. The caller clears it before its
    // storage retires; numerical execution and commit policy are unchanged.
    // Optional exact known-seed I/O only; no target/KV/history publication.
    virtual void prefetch_seed(int32_t, int) {}
    virtual void prefetch_cohort(const int32_t *, size_t, int) {}
    virtual void cancel_seed() noexcept {}
    virtual void set_telemetry(DeepSeek4StepTelemetry *) {}
    virtual bool verify(const std::vector<int32_t> & tokens, int position,
                        std::vector<int32_t> & argmax, std::vector<float> * logits,
                        std::vector<float> & features) = 0;
    virtual bool verify_bounded(const std::vector<int32_t> &, int,
        std::vector<int32_t> &, DSparkSpan<float>, DSparkSpan<float>) { return false; }
    virtual bool commit(int retained_rows) = 0;
    // Idempotent, including after successful commit and on exception cleanup.
    virtual void cancel() noexcept = 0;
    virtual int position() const = 0;
    virtual int max_context() const = 0;
};
} // namespace luce::common
