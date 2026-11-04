#pragma once
#include "deepseek4/mxfp8_hilo_admission.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-ds41-mxfp8-hilo.h"
#include <array>
#include <memory>
#include <optional>

namespace luce::deepseek4 {
// Construct only at the trusted loader copy boundary: uploaded_payload must be
// the exact CPU bytes copied into canonical->data. The retained owner promises
// that this canonical device weight span is immutable throughout its lifetime.
// Neither this CPU receipt nor the backend can detect arbitrary device writes.
class Mxfp8HiloAdmissionReceipt final {
public:
    static std::optional<Mxfp8HiloAdmissionReceipt> admit(
            const void *uploaded_payload, std::size_t payload_bytes,
            const ggml_tensor *canonical, std::shared_ptr<const void> weight_owner,
            int role) {
        if (!weight_owner || weight_owner.use_count() == 0 || !canonical || !canonical->data || !canonical->buffer ||
            canonical->type != GGML_TYPE_MXFP8 || canonical->view_src || canonical->view_offs ||
            canonical->ne[2] != 1 || canonical->ne[3] != 1 || !ggml_is_contiguous(canonical) ||
            !ggml_ds41_mxfp8_hilo_shape(role, canonical->ne[0], canonical->ne[1]) ||
            payload_bytes != ggml_nbytes(canonical) ||
            !mxfp8_hilo_payload_admissible(uploaded_payload, payload_bytes)) return std::nullopt;
        return Mxfp8HiloAdmissionReceipt(canonical, std::move(weight_owner), role, payload_bytes);
    }

    bool matches(const ggml_tensor *canonical, const std::shared_ptr<const void> &weight_owner,
                 int role) const {
        if (canonical != tensor_ || !weight_owner || role != role_ ||
            weight_owner.get() != owner_.get() || owner_.owner_before(weight_owner) ||
            weight_owner.owner_before(owner_) || canonical->data != data_ ||
            canonical->buffer != buffer_ || canonical->type != GGML_TYPE_MXFP8 ||
            canonical->view_src || canonical->view_offs) return false;
        for (int i = 0; i < 4; ++i)
            if (canonical->ne[i] != shape_[i] || canonical->nb[i] != strides_[i]) return false;
        return ggml_nbytes(canonical) == bytes_;
    }

private:
    Mxfp8HiloAdmissionReceipt(const ggml_tensor *tensor, std::shared_ptr<const void> owner,
                            int role, std::size_t bytes)
        : tensor_(tensor), owner_(std::move(owner)), data_(tensor->data), buffer_(tensor->buffer),
          bytes_(bytes), role_(role),
          shape_{tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3]},
          strides_{tensor->nb[0], tensor->nb[1], tensor->nb[2], tensor->nb[3]} {}
    const ggml_tensor *const tensor_;
    const std::shared_ptr<const void> owner_;
    const void *const data_;
    const ggml_backend_buffer_t buffer_;
    const std::size_t bytes_;
    const int role_;
    const std::array<int64_t, 4> shape_;
    const std::array<std::size_t, 4> strides_;
};
} // namespace luce::deepseek4
