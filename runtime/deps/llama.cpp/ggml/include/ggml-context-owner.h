#pragma once
// Additive private integration seam: ggml_context remains opaque, ggml.h ABI
// and all existing init_params/callers are unchanged.
#include "ggml.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef void (*ggml_context_control_release)(void *control, void *cookie);
GGML_API size_t ggml_context_control_size(void);
GGML_API size_t ggml_context_control_alignment(void);
// Requires a nonoverlapping external metadata buffer. Invalid control extent,
// alignment or overlap returns NULL without taking ownership/calling release.
// ownership_taken is reset false before validation, then true on transfer.
// After transfer release runs exactly once: on initialization failure, or at
// ggml_free after disposing context-owned metadata.
GGML_API struct ggml_context *ggml_init_with_control(struct ggml_init_params params,
    void *control,size_t control_bytes,ggml_context_control_release release,void *cookie,
    bool *ownership_taken);
#ifdef __cplusplus
}
#endif
