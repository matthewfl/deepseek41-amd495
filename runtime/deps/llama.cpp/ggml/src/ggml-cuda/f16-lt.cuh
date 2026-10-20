#pragma once
#include "common.cuh"
#if defined(GGML_HIP_DS4V_VISION)
#include <map>
#include <tuple>
// Explicit opt-in, native dense F16 inputs and F32 accumulation/output only.
// Selection is measured per shape: heuristic order is not a performance rank.
static bool ggml_cuda_f16_lt(ggml_backend_cuda_context & ctx,
        const ggml_tensor * w, const ggml_tensor * x, ggml_tensor * y) {
    const char * flag = std::getenv("GGML_CUDA_F16_LT");
    if (!flag || strcmp(flag,"1") || !GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc) ||
        w->type!=GGML_TYPE_F16 || x->type!=GGML_TYPE_F16 || y->type!=GGML_TYPE_F32 ||
        ggml_get_op_params_i32(y,0)!=GGML_PREC_F32 || x->ne[1]<512 ||
        w->ne[2]!=1 || w->ne[3]!=1 || x->ne[2]!=1 || x->ne[3]!=1 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(y)) return false;
    const int64_t k=w->ne[0],m=w->ne[1],n=x->ne[1];
    GGML_ASSERT(x->ne[0]==k && y->ne[0]==m && ggml_nrows(y)==n);
    using key_type=std::tuple<int,int64_t,int64_t,int64_t>;
    struct choice { hipblasLtMatmulAlgo_t algo; size_t workspace; };
    static thread_local std::map<key_type,choice> choices;
    const key_type key{ctx.device,m,n,k};auto found=choices.find(key);
    hipStreamCaptureStatus capture;CUDA_CHECK(hipStreamIsCapturing(ctx.stream(),&capture));
    if(found==choices.end() && capture!=hipStreamCaptureStatusNone) return false;
    if(!ctx.f16_lt_handle) CUBLAS_CHECK(hipblasLtCreate(&ctx.f16_lt_handle));
    hipblasLtMatmulDesc_t desc;hipblasLtMatrixLayout_t a,b,c;
    CUBLAS_CHECK(hipblasLtMatmulDescCreate(&desc,HIPBLAS_COMPUTE_32F,HIP_R_32F));
    hipblasOperation_t trans=HIPBLAS_OP_T;
    CUBLAS_CHECK(hipblasLtMatmulDescSetAttribute(desc,HIPBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    CUBLAS_CHECK(hipblasLtMatrixLayoutCreate(&a,HIP_R_16F,k,m,k));
    CUBLAS_CHECK(hipblasLtMatrixLayoutCreate(&b,HIP_R_16F,k,n,k));
    CUBLAS_CHECK(hipblasLtMatrixLayoutCreate(&c,HIP_R_32F,m,n,m));
    const auto cleanup=[&]{hipblasLtMatrixLayoutDestroy(a);hipblasLtMatrixLayoutDestroy(b);hipblasLtMatrixLayoutDestroy(c);hipblasLtMatmulDescDestroy(desc);};
    const float alpha=1,beta=0;
    if(found==choices.end()) {
        constexpr size_t cap=256ull<<20;hipblasLtMatmulPreference_t pref;
        CUBLAS_CHECK(hipblasLtMatmulPreferenceCreate(&pref));
        CUBLAS_CHECK(hipblasLtMatmulPreferenceSetAttribute(pref,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&cap,sizeof(cap)));
        hipblasLtMatmulHeuristicResult_t candidates[64];int count=0;
        const auto status=hipblasLtMatmulAlgoGetHeuristic(ctx.f16_lt_handle,desc,a,b,c,c,pref,64,candidates,&count);
        CUBLAS_CHECK(hipblasLtMatmulPreferenceDestroy(pref));
        if(status!=HIPBLAS_STATUS_SUCCESS || count==0){cleanup();return false;}
        size_t max_workspace=1;for(int i=0;i<count;++i)if(candidates[i].state==HIPBLAS_STATUS_SUCCESS)max_workspace=std::max(max_workspace,candidates[i].workspaceSize);
        ggml_cuda_pool_alloc<uint8_t> workspace(ctx.pool(),max_workspace);
        hipEvent_t begin,end;CUDA_CHECK(hipEventCreate(&begin));CUDA_CHECK(hipEventCreate(&end));
        float best=INFINITY;int selected=-1;
        int pinned=-1;
        if(const char * value=std::getenv("GGML_CUDA_F16_LT_ALGO_INDEX")) {
            char * end=nullptr;const long index=std::strtol(value,&end,10);
            GGML_ASSERT(*value && end && !*end && index>=0 && index<count);
            pinned=(int)index;
            GGML_ASSERT(candidates[pinned].state==HIPBLAS_STATUS_SUCCESS);
        }
        for(int i=0;i<count;++i){
            if(candidates[i].state!=HIPBLAS_STATUS_SUCCESS)continue;
            // Explicitly qualified deployment choice: avoid a noisy cold
            // sample changing arithmetic as well as performance. The final
            // normal matmul below still executes on the real inputs.
            if(pinned>=0){selected=pinned;best=0;break;}
            const auto run=[&]{return hipblasLtMatmul(ctx.f16_lt_handle,desc,&alpha,w->data,a,x->data,b,&beta,y->data,c,y->data,c,&candidates[i].algo,workspace.get(),max_workspace,ctx.stream());};
            if(run()!=HIPBLAS_STATUS_SUCCESS)continue;
            CUDA_CHECK(hipEventRecord(begin,ctx.stream()));
            CUBLAS_CHECK(run());CUDA_CHECK(hipEventRecord(end,ctx.stream()));CUDA_CHECK(hipEventSynchronize(end));
            float ms;CUDA_CHECK(hipEventElapsedTime(&ms,begin,end));if(ms<best){best=ms;selected=i;}
        }
        CUDA_CHECK(hipEventDestroy(begin));CUDA_CHECK(hipEventDestroy(end));
        if(selected<0){cleanup();return false;}
        found=choices.emplace(key,choice{candidates[selected].algo,candidates[selected].workspaceSize}).first;
        std::fprintf(stderr,"[f16-lt] M=%lld N=%lld K=%lld selected=%d/%d warm_ms=%.3f workspace=%zu pinned=%d\n",(long long)m,(long long)n,(long long)k,selected,count,best,found->second.workspace,pinned>=0);
    }
    ggml_cuda_pool_alloc<uint8_t> workspace(ctx.pool(),std::max<size_t>(1,found->second.workspace));
    CUBLAS_CHECK(hipblasLtMatmul(ctx.f16_lt_handle,desc,&alpha,w->data,a,x->data,b,&beta,y->data,c,y->data,c,&found->second.algo,workspace.get(),found->second.workspace,ctx.stream()));
    cleanup();return true;
}
#endif
