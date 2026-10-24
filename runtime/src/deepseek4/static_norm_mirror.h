#pragma once
#include "ggml.h"
#include <cstring>
#include <initializer_list>
namespace luce::common {
inline bool ds41_static_norm_source(const ggml_tensor *tensor) {
    if (!tensor || tensor->type != GGML_TYPE_BF16 || ggml_n_dims(tensor) != 1 ||
        !ggml_is_contiguous(tensor))
        return false;
    const char *name = ggml_get_name(tensor);
    if (!std::strcmp(name, "output_norm.weight"))
        return true;
    if (std::strncmp(name, "blk.", 4))
        return false;
    const char *p = name + 4;
    if (*p < '0' || *p > '9')
        return false;
    while (*p >= '0' && *p <= '9')
        ++p;
    if (*p++ != '.')
        return false;
    for (const char *suffix :
         {"attn_norm.weight", "ffn_norm.weight", "attn_q_a_norm.weight", "attn_kv_a_norm.weight",
          "attn_compressor_norm.weight", "indexer_compressor_norm.weight", "indexer.k_norm.weight",
          "engram_q_norm.weight", "engram_k_norm.weight"})
        if (!std::strcmp(p, suffix))
            return true;
    return false;
}
inline void ds41_widen_norm(const void *source, float *destination, size_t count) {
    const auto *bytes = static_cast<const unsigned char *>(source);
    for (size_t i = 0; i < count; ++i) {
        ggml_bf16_t value;
        std::memcpy(&value, bytes + 2 * i, 2);
        destination[i] = ggml_bf16_to_fp32(value);
    }
}
} // namespace luce::common
