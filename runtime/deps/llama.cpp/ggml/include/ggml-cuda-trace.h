#pragma once
#include "ggml-backend.h"
#ifdef __cplusplus
extern "C" {
#endif
// Optional profiling integration. Register before starting backend workers.
// Callbacks and their code must remain valid for the process lifetime. They must
// not throw, synchronize devices, or modify backend execution. Labels are copied
// synchronously by push. Only an identical callback pair can be reinstalled.
struct ggml_cuda_trace_callbacks {
    int (*push)(const char *);
    int (*pop)(void);
};
GGML_BACKEND_API bool ggml_backend_cuda_trace_install_callbacks(struct ggml_cuda_trace_callbacks callbacks);
#ifdef __cplusplus
}
#endif
