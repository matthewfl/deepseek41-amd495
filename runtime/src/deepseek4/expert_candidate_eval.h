#pragma once
#include "expert_quantizer.h"
#include <array>
#include <map>
#include <memory>
#include <string>

namespace luce::deepseek4::quantization {
struct WeightedSample {
    std::vector<float> input;
    float routing = 0;
    std::string request_hash;
    uint64_t position = 0, precision_epoch = 0;
};
using NativeExpert = std::array<NativeProjection, 3>; // gate,up,down
using CompactExpert = std::array<CompactProjection, 3>;
struct Error {
    double squared_error = 0, reference_energy = 0, max_absolute = 0;
    size_t values = 0, samples = 0;
    double nmse() const;
};
struct Evaluation {
    Error incumbent, candidate;
    std::map<std::string, std::array<Error, 2>> requests;
};
enum class CompactArithmetic { decode_q8_1, prefill_bf16_mmb };
// Official reference: BF16 input -> per32 FP8 -> FP4 projections -> BF16,
// clamped SiLU + routing -> BF16 -> per32 FP8 -> native down -> BF16.
// Compact decode: existing Q8_1 input/hidden quantization, F32 projection and
// SwiGLU, routing AFTER down. This is deliberately NOT a F32 GEMM proxy.
std::vector<float> official_ffn(const NativeExpert &, const WeightedSample &, float clamp,
                                const Checkpoint &);
std::vector<float> compact_ffn(const CompactExpert &, const WeightedSample &, float clamp,
                               const Checkpoint &,
                               CompactArithmetic = CompactArithmetic::decode_q8_1);
Evaluation evaluate(const NativeExpert &, const CompactExpert &incumbent,
                    const CompactExpert &candidate, std::span<const WeightedSample> heldout,
                    float clamp, const Checkpoint &,
                    CompactArithmetic = CompactArithmetic::decode_q8_1);
// Gate accepts numerical improvement only, never full-model quality approval.
// Current AND older independent cohorts must not regress; at least one must
// improve by the configured margin. Training requests must be disjoint.
bool improves(const Evaluation &current, const Evaluation &older, double relative_margin = .01);
std::array<std::vector<float>, 3> calibrate(const NativeExpert &,
                                            std::span<const WeightedSample> training, float clamp,
                                            const Checkpoint &);
struct Candidate {
    std::shared_ptr<const void> resource_owner; // survives payload destruction
    CompactExpert weights;
    explicit Candidate(std::pmr::memory_resource *resource = std::pmr::get_default_resource())
        : weights{CompactProjection(0, 0, 0, resource), CompactProjection(0, 0, 0, resource),
                  CompactProjection(0, 0, 0, resource)} {}
    Evaluation current, older;
    Evaluation current_prefill,
        older_prefill; // diagnostic pending GPU MMB oracle
    std::string calibration_hash, current_hash, older_hash;
    bool accepted = false;
};
Candidate build_candidate(const NativeExpert &, const CompactExpert &incumbent,
                          std::span<const WeightedSample> training,
                          std::span<const WeightedSample> current_heldout,
                          std::span<const WeightedSample> older_heldout, float clamp,
                          const Checkpoint &, size_t minimum_requests_per_cohort = 2,
                          std::pmr::memory_resource *resource = std::pmr::get_default_resource());
} // namespace luce::deepseek4::quantization
