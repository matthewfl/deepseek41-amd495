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

struct cohort_capture { hipGraph_t graph;hipGraphExec_t executable; };
extern "C" void *ds41_test_cohort_capture(ggml_backend_t backend,ggml_tensor*op){
 auto &ctx=*static_cast<ggml_backend_cuda_context*>(backend->context);auto *c=new cohort_capture{};
 CUDA_CHECK(hipStreamBeginCapture(ctx.stream(),hipStreamCaptureModeThreadLocal));cohort_test_op(ctx,op);
 CUDA_CHECK(hipStreamEndCapture(ctx.stream(),&c->graph));CUDA_CHECK(hipGraphInstantiate(&c->executable,c->graph,nullptr,nullptr,0));return c;
}
extern "C" void ds41_test_cohort_replay(ggml_backend_t backend,void*opaque){auto*c=static_cast<cohort_capture*>(opaque);auto &ctx=*static_cast<ggml_backend_cuda_context*>(backend->context);CUDA_CHECK(hipGraphLaunch(c->executable,ctx.stream()));}
extern "C" void ds41_test_cohort_destroy(void*opaque){auto*c=static_cast<cohort_capture*>(opaque);CUDA_CHECK(hipGraphExecDestroy(c->executable));CUDA_CHECK(hipGraphDestroy(c->graph));delete c;}
