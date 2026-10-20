#include "expert_candidate_eval.h"
#include "expert_candidate_store.h"
#include "ggml-quants.h"
#include "ggml.h"
#include "native_quant_reference.h"
#include <algorithm>
#include <cmath>
#include <set>
#include <stdexcept>

namespace luce::deepseek4::quantization {
namespace {
void shape(const NativeExpert &w, const WeightedSample &s) {
    for (const auto &p : w)
        p.validate();
    if (w[0].rows != w[1].rows || w[0].cols != w[1].cols || w[2].rows != w[0].cols ||
        w[2].cols != w[0].rows || s.input.size() != w[0].cols || !std::isfinite(s.routing) ||
        s.request_hash.empty() || s.request_hash.size() > 128 ||
        std::any_of(s.input.begin(), s.input.end(), [](float v) { return !std::isfinite(v); }))
        throw std::invalid_argument("full weighted FFN/sample geometry");
}
std::vector<uint16_t> bf16(std::span<const float> x) {
    std::vector<uint16_t> out(x.size());
    std::transform(x.begin(), x.end(), out.begin(), ds41::native::float_to_bf16);
    return out;
}
std::vector<float> f32(std::span<const uint16_t> x) {
    std::vector<float> out(x.size());
    std::transform(x.begin(), x.end(), out.begin(), ds41::native::bf16_to_float);
    return out;
}
std::vector<uint16_t> native_linear(const NativeProjection &p, const ds41::native::Activations &x,
                                    const Checkpoint &alive) {
    // Bound cancellation to one output row, not a full ~12M-weight projection.
    std::vector<uint16_t> result(p.rows);
    for (size_t r = 0; r < p.rows; ++r) {
        checkpoint(alive);
        auto one =
            ds41::native::reference_fp4_linear(x, p.weights.subspan(r * p.cols / 2, p.cols / 2),
                                               p.scales.subspan(r * p.cols / 32, p.cols / 32), 1);
        result[r] = one.at(0);
    }
    return result;
}
std::vector<float> q8(std::span<const float> x) {
    if (x.size() % 32)
        throw std::invalid_argument("Q8_1 activation alignment");
    std::vector<block_q8_1> packed(x.size() / 32);
    quantize_row_q8_1_ref(x.data(), packed.data(), x.size());
    std::vector<float> out(x.size());
    for (size_t b = 0; b < packed.size(); ++b) {
        const float d = ggml_fp16_to_fp32(packed[b].d);
        for (size_t k = 0; k < 32; ++k)
            out[b * 32 + k] = d * packed[b].qs[k];
    }
    return out;
}
std::vector<float> compact_linear(const CompactProjection &p, std::span<const float> x,
                                  const Checkpoint &alive, CompactArithmetic math) {
    p.validate();
    if (x.size() != p.cols)
        throw std::invalid_argument("compact input");
    const auto input = math == CompactArithmetic::decode_q8_1 ? q8(x) : f32(bf16(x));
    std::vector<float> row(p.cols), out(p.rows);
    for (size_t r = 0; r < p.rows; ++r) {
        checkpoint(alive);
        p.decode_row(r, row);
        if (math == CompactArithmetic::prefill_bf16_mmb)
            for (auto &v : row)
                v = ds41::native::bf16_to_float(ds41::native::float_to_bf16(v));
        float sum = 0;
        for (size_t k = 0; k < p.cols; ++k)
            sum += row[k] * input[k];
        out[r] = sum;
    }
    return out;
}
void add(Error &e, std::span<const float> ref, std::span<const float> got) {
    if (ref.size() != got.size())
        throw std::invalid_argument("evaluation output");
    for (size_t k = 0; k < ref.size(); ++k) {
        if (!std::isfinite(ref[k]) || !std::isfinite(got[k]))
            throw std::invalid_argument("nonfinite evaluation");
        const double d = double(got[k]) - ref[k];
        e.squared_error += d * d;
        e.reference_energy += double(ref[k]) * ref[k];
        e.max_absolute = std::max(e.max_absolute, std::abs(d));
    }
    e.values += ref.size();
    ++e.samples;
}
} // namespace
double Error::nmse() const { return squared_error / std::max(reference_energy, 1e-30); }
std::vector<float> official_ffn(const NativeExpert &w, const WeightedSample &s, float clamp,
                                const Checkpoint &alive) {
    shape(w, s);
    checkpoint(alive);
    const auto input = bf16(s.input);
    const auto quant = ds41::native::quantize_activations(input, 1, input.size());
    const auto gate = native_linear(w[0], quant, alive), up = native_linear(w[1], quant, alive);
    const std::array<float, 1> route{s.routing};
    const auto hidden = ds41::native::reference_swiglu(gate, up, 1, gate.size(), route, clamp);
    const auto quant_hidden = ds41::native::quantize_activations(hidden, 1, hidden.size());
    return f32(native_linear(w[2], quant_hidden, alive));
}
std::vector<float> compact_ffn(const CompactExpert &w, const WeightedSample &s, float clamp,
                               const Checkpoint &alive, CompactArithmetic math) {
    if (!std::isfinite(clamp) || clamp <= 0)
        throw std::invalid_argument("SwiGLU clamp");
    auto gate = compact_linear(w[0], s.input, alive, math),
         up = compact_linear(w[1], s.input, alive, math);
    if (gate.size() != up.size())
        throw std::invalid_argument("gate/up shape");
    for (size_t k = 0; k < gate.size(); ++k) {
        const float g = std::min(gate[k], clamp);
        gate[k] = (g / (1.f + std::exp(-g))) * std::clamp(up[k], -clamp, clamp);
    }
    auto out = compact_linear(w[2], gate, alive, math);
    for (auto &v : out)
        v *= s.routing;
    return out;
}
Evaluation evaluate(const NativeExpert &w, const CompactExpert &incumbent,
                    const CompactExpert &candidate, std::span<const WeightedSample> heldout,
                    float clamp, const Checkpoint &alive, CompactArithmetic math) {
    if (heldout.empty())
        throw std::invalid_argument("real heldout samples required");
    Evaluation out;
    for (const auto &s : heldout) {
        checkpoint(alive);
        const auto ref = official_ffn(w, s, clamp, alive);
        const auto inc = compact_ffn(incumbent, s, clamp, alive, math),
                   cand = compact_ffn(candidate, s, clamp, alive, math);
        add(out.incumbent, ref, inc);
        add(out.candidate, ref, cand);
        auto &request = out.requests[s.request_hash];
        add(request[0], ref, inc);
        add(request[1], ref, cand);
    }
    return out;
}
bool improves(const Evaluation &a, const Evaluation &b, double margin) {
    if (!std::isfinite(margin) || margin <= 0 || margin >= 1)
        return false;
    for (const auto *e : {&a, &b})
        if (!e->candidate.samples || e->candidate.samples != e->incumbent.samples ||
            !e->candidate.values || e->candidate.values != e->incumbent.values ||
            !std::isfinite(e->candidate.nmse()) || !std::isfinite(e->incumbent.nmse()) ||
            e->candidate.squared_error < 0 || e->incumbent.squared_error < 0 ||
            !std::isfinite(e->candidate.reference_energy) || e->candidate.reference_energy <= 0 ||
            e->candidate.reference_energy != e->incumbent.reference_energy ||
            !std::isfinite(e->candidate.max_absolute) || e->candidate.max_absolute < 0 ||
            e->candidate.nmse() > e->incumbent.nmse())
            return false;
    return a.candidate.nmse() < a.incumbent.nmse() * (1 - margin) ||
           b.candidate.nmse() < b.incumbent.nmse() * (1 - margin);
}
std::array<std::vector<float>, 3> calibrate(const NativeExpert &w,
                                            std::span<const WeightedSample> training, float clamp,
                                            const Checkpoint &alive) {
    if (training.empty())
        throw std::invalid_argument("actual training samples required");
    std::array<std::vector<float>, 3> out{std::vector<float>(w[0].cols),
                                          std::vector<float>(w[1].cols),
                                          std::vector<float>(w[2].cols)};
    for (const auto &s : training) {
        shape(w, s);
        checkpoint(alive);
        const auto input = bf16(s.input);
        const auto q = ds41::native::quantize_activations(input, 1, input.size());
        const auto g = native_linear(w[0], q, alive), u = native_linear(w[1], q, alive);
        // No route in the cold down input; route^2 weights the full FFN loss.
        const std::array<float, 1> one{1.f};
        const auto h = f32(ds41::native::reference_swiglu(g, u, 1, g.size(), one, clamp));
        const double weight = double(s.routing) * s.routing;
        for (size_t k = 0; k < s.input.size(); ++k)
            for (int p = 0; p < 2; ++p)
                out[p][k] += float(weight * s.input[k] * s.input[k]);
        for (size_t k = 0; k < h.size(); ++k)
            out[2][k] += float(weight * h[k] * h[k]);
    }
    for (auto &v : out)
        for (auto &x : v)
            x /= training.size();
    return out;
}
Candidate build_candidate(const NativeExpert &w, const CompactExpert &incumbent,
                          std::span<const WeightedSample> training,
                          std::span<const WeightedSample> current,
                          std::span<const WeightedSample> older, float clamp,
                          const Checkpoint &alive, size_t minimum_requests,
                          std::pmr::memory_resource *resource) {
    if (minimum_requests < 2)
        throw std::invalid_argument("independent request cohorts required");
    std::set<std::string> all_requests;
    std::set<std::string> all_activations;
    for (auto cohort : {training, current, older}) {
        std::set<std::string> requests;
        for (const auto &s : cohort) {
            shape(w, s);
            requests.insert(s.request_hash);
            if (!all_activations.insert(activation_digest(s.input)).second)
                throw std::invalid_argument("duplicate activation calibration/heldout leakage");
        }
        if (requests.size() < minimum_requests)
            throw std::invalid_argument("insufficient independent calibration/heldout requests");
        for (const auto &r : requests)
            if (!all_requests.insert(r).second)
                throw std::invalid_argument("calibration/heldout request leakage");
    }
    for (int p = 0; p < 3; ++p) {
        incumbent[p].validate();
        if (incumbent[p].rows != w[p].rows || incumbent[p].cols != w[p].cols ||
            incumbent[p].type != (p == 2 ? GGML_TYPE_Q2_K : GGML_TYPE_IQ2_XXS))
            throw std::invalid_argument(
                "incumbent must preserve exact cold projection types/shapes");
    }
    const auto importance = calibrate(w, training, clamp, alive);
    Candidate out(resource);
    for (int p = 0; p < 3; ++p)
        out.weights[p] = encode(w[p], incumbent[p].type, importance[p], alive, resource);
    out.current = evaluate(w, incumbent, out.weights, current, clamp, alive);
    out.older = evaluate(w, incumbent, out.weights, older, clamp, alive);
    out.current_prefill = evaluate(w, incumbent, out.weights, current, clamp, alive,
                                   CompactArithmetic::prefill_bf16_mmb);
    out.older_prefill = evaluate(w, incumbent, out.weights, older, clamp, alive,
                                 CompactArithmetic::prefill_bf16_mmb);
    out.calibration_hash = sample_digest(training);
    out.current_hash = sample_digest(current);
    out.older_hash = sample_digest(older);
    checkpoint(alive);
    out.accepted = improves(out.current, out.older);
    return out;
}
} // namespace luce::deepseek4::quantization
