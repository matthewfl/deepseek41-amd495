#pragma once
#include <stddef.h>
#include <stdint.h>
// Trusted typed constructors install these only after CPU payload admission.
// This structural marker is not an authentication receipt or a quality gate.
#define GGML_DS41_MXFP8_HILO_PARAM 12
#define GGML_DS41_MXFP8_HILO_ROLE_PARAM 13
#define GGML_DS41_MXFP8_HILO_TAG 0x48494c4f
#define GGML_DS41_MXFP8_HILO_ROWS 12
#define GGML_DS41_MXFP8_HILO_MIN_ROWS 8
static inline int ggml_ds41_mxfp8_hilo_rows(int64_t rows) {
    return rows >= GGML_DS41_MXFP8_HILO_MIN_ROWS && rows <= GGML_DS41_MXFP8_HILO_ROWS;
}
enum ggml_ds41_mxfp8_hilo_role {
    GGML_DS41_MXFP8_HILO_Q_B = 1,
    GGML_DS41_MXFP8_HILO_OUTPUT_B = 2,
    GGML_DS41_MXFP8_HILO_SHARED_DOWN = 3,
    GGML_DS41_MXFP8_HILO_ENGRAM = 4
};
static inline int ggml_ds41_mxfp8_hilo_shape(int role, int64_t k, int64_t m) {
    switch (role) {
    case GGML_DS41_MXFP8_HILO_Q_B: return k == 1280 && m == 32768;
    case GGML_DS41_MXFP8_HILO_OUTPUT_B: return k == 8192 && m == 5120;
    case GGML_DS41_MXFP8_HILO_SHARED_DOWN: return k == 2304 && m == 5120;
    case GGML_DS41_MXFP8_HILO_ENGRAM: return k == 6144 && m == 25600;
    default: return 0;
    }
}
static inline size_t ggml_ds41_mxfp8_hilo_scratch_bytes(int role, int64_t k, int64_t m, int64_t rows) {
    return ggml_ds41_mxfp8_hilo_rows(rows) && ggml_ds41_mxfp8_hilo_shape(role, k, m)
        ? (size_t)k * (size_t)rows * 2 * sizeof(uint16_t) : 0;
}
