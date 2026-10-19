#pragma once
// The standalone codec needs only these ggml export/restrict declarations.
#define GGML_API
#ifdef __cplusplus
#define GGML_RESTRICT __restrict
#else
#define GGML_RESTRICT restrict
#endif
