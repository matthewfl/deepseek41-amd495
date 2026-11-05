#pragma once

#include <cstdlib>
#include <cstring>

static inline bool ds4_env_flag_enabled(const char * name) {
    const char * value = std::getenv(name);
    return value && value[0] != '\0' && std::strcmp(value, "0") != 0;
}

static inline bool ds4_mla_split_kv_enabled(bool device_default) {
    const bool forced = ds4_env_flag_enabled("GGML_CUDA_MLA_SPLIT_KV") ||
                        ds4_env_flag_enabled("GGML_DS4_FA_SPLIT_KV");
    const bool disabled = ds4_env_flag_enabled("GGML_CUDA_MLA_NO_SPLIT_KV") ||
                          ds4_env_flag_enabled("GGML_DS4_FA_NO_SPLIT_KV");
    return !disabled && (forced || device_default);
}

// Qualified dense-prefill family only. Explicit existing override remains
// authoritative; this default does not change decode or F16 query policy.
static inline bool ds4_indexer_prefill_cache_b_enabled(bool gfx1151, bool f32_q,
        int tokens, int heads, int compressed_rows) {
    const char *name = "GGML_DS4_INDEXER_M32_CACHE_B";
    if (std::getenv(name)) return ds4_env_flag_enabled(name);
    return gfx1151 && f32_q && tokens == 2048 && heads == 32 &&
        compressed_rows >= 6144 && compressed_rows <= 131072 && compressed_rows % 128 == 0;
}
