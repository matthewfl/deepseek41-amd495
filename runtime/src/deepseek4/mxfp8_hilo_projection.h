#pragma once
#include "deepseek4/mxfp8_hilo_receipt.h"
#include "ggml-impl.h"
#include <vector>
namespace luce::deepseek4 {
// Called only from a validated typed cohort graph. Null preserves the existing
// column partitioner. A model-quality gate must explicitly admit this candidate.
inline ggml_tensor *build_admitted_mxfp8_hilo_projection(
        ggml_context *ctx, ggml_tensor *weight, ggml_tensor *input, int role,
        const std::shared_ptr<const void> &owner,
        const std::vector<Mxfp8HiloAdmissionReceipt> &receipts,
        bool typed_cohort, bool enabled) {
    if (!typed_cohort || !enabled || !ctx || !weight || !input ||
        input->type != GGML_TYPE_F32 || input->ne[0] != weight->ne[0] ||
        !ggml_ds41_mxfp8_hilo_rows(input->ne[1]) || input->ne[2] != 1 || input->ne[3] != 1 ||
        !ggml_is_contiguous(input) || input->view_offs % 16) return nullptr;
    // Actual packed-kernel capture regresses for these small q8 cases;
    // retain their native single-eight-column producer. All four roles win
    // against native8+tail at widths9..12 in the real-payload screen.
    if(input->ne[1]==8 && (role==GGML_DS41_MXFP8_HILO_SHARED_DOWN ||
                          role==GGML_DS41_MXFP8_HILO_ENGRAM)) return nullptr;
    for (const auto &receipt : receipts) if (receipt.matches(weight, owner, role)) {
        auto *projection = ggml_mul_mat(ctx, weight, input);
        ggml_set_op_params_i32(projection, GGML_DS41_MXFP8_HILO_PARAM, GGML_DS41_MXFP8_HILO_TAG);
        ggml_set_op_params_i32(projection, GGML_DS41_MXFP8_HILO_ROLE_PARAM, role);
        return projection;
    }
    return nullptr;
}
} // namespace luce::deepseek4
