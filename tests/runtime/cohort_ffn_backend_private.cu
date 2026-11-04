// Compile the actual production operator under private names for model-free
// validation. Never rebuilds or interposes installed backend symbols.
#define ggml_cuda_op_ds41_adaptive_ffn cohort_test_op
#define ggml_cuda_ds41_adaptive_ffn_supported cohort_test_supported
#define ggml_cuda_ds41_prefill_capture_supported cohort_test_prefill_supported
#define ggml_cuda_op_ds41_prefill_capture cohort_test_prefill_op
#define ggml_cuda_ds41_commit_prefill cohort_test_commit_prefill
#include "../../runtime/deps/llama.cpp/ggml/src/ggml-cuda/ds41-adaptive-ffn.cu"
#include "ggml-backend-impl.h"
extern "C" bool ds41_test_cohort_supported(const ggml_tensor*op){return cohort_test_supported(op);}
extern "C" void ds41_test_cohort_run(ggml_backend_t backend,ggml_tensor*op){cohort_test_op(*static_cast<ggml_backend_cuda_context*>(backend->context),op);}
