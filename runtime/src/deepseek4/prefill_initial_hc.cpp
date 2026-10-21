#include "prefill_initial_hc.h"
#include "sequence_quality_ggml_allocation.h"
#include "ggml-cuda.h"
#include "ggml-cuda-ds41-prefill.h"
#include <algorithm>
#include <optional>

namespace luce::common {
bool initialize_prefill_hc(ggml_backend_t backend, const float *embedding,
    ggml_tensor *residual, int width, int copies, int rows,
    const std::shared_ptr<PinnedOwnerPool> &metadata) {
    // These are the existing native repeat helper's explicit shape limits.
    if (!backend || !embedding || !residual || width!=5120 || copies!=4 || rows<6 ||
        residual->type!=GGML_TYPE_F32 || !ggml_is_contiguous(residual) ||
        residual->ne[0]!=int64_t(width)*copies || residual->ne[1]!=rows ||
        residual->ne[2]!=1 || residual->ne[3]!=1)
        return false;
    std::optional<ScopedPinnedGgmlEnvironment> environment;
    if (metadata) environment.emplace(backend,metadata);
    constexpr int staging_rows=4096;
    ggml_init_params params{2*ggml_tensor_overhead(),nullptr,true};
    auto *context=quality_ggml_init(params);
    if (!context) return false;
    struct Temporary {
        ggml_context *context;
        ggml_backend_buffer_t buffer=nullptr;
        ~Temporary() {
            if (buffer) quality_buffer_free(buffer);
            quality_ggml_free(context);
        }
    } temporary{context};
    auto *input=ggml_new_tensor_3d(context,GGML_TYPE_F32,width,1,std::min(rows,staging_rows));
    temporary.buffer=quality_alloc_ctx(context,backend);
    if (!temporary.buffer) return false;
    for (int first=0;first<rows;) {
        int count=std::min(staging_rows,rows-first);
        // Keep the final slice within the helper's minimum six rows, including
        // odd lengths such as4097..4101. No padded token reaches model state.
        if (rows-first-count>0 && rows-first-count<6) count-=6;
        input->ne[2]=count;
        input->nb[3]=input->nb[2]*size_t(count);
        ggml_backend_tensor_set(input,embedding+size_t(first)*width,0,
                                size_t(count)*width*sizeof(float));
        auto output=*residual;
        output.ne[0]=width; output.ne[1]=copies; output.ne[2]=count; output.ne[3]=1;
        output.nb[0]=sizeof(float); output.nb[1]=size_t(width)*sizeof(float);
        output.nb[2]=output.nb[1]*copies; output.nb[3]=output.nb[2]*count;
        output.data=static_cast<unsigned char *>(residual->data)+size_t(first)*output.nb[2];
        if (!ggml_backend_cuda_ds41_init_prefill_hc(backend,input,&output)) {
            ggml_backend_synchronize(backend);
            return false;
        }
        // The next host upload reuses the same staging allocation. Fence it
        // explicitly; no implicit default-stream ordering is assumed.
        ggml_backend_synchronize(backend);
        first+=count;
    }
    return true;
}
} // namespace luce::common
