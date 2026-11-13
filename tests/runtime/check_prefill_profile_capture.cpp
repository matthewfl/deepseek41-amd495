// Actual GGML bulk producer and capture nodes, using small zero-valued experts.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-ds41-bulk.h"
#include "ggml-cuda/ds41-sample-layout.h"
#include <hip/hip_runtime.h>
#include <cassert>
#include <cstring>
#include <vector>
int main() {
    constexpr int d=5120,h=256,e=6,n=18;
    auto backend=ggml_backend_cuda_init(0);if(!backend)return 77;
    auto *ctx=ggml_init({4*1024*1024,nullptr,true});assert(ctx);
    auto *x=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,n);
    auto *ids=ggml_new_tensor_2d(ctx,GGML_TYPE_I32,6,n);
    auto *weights=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,6,n);
    auto *shared=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,d,n);
    auto *banks=ggml_new_tensor_2d(ctx,GGML_TYPE_I64,3*e,6);
    auto *formats=ggml_new_tensor_1d(ctx,GGML_TYPE_I8,3*e);
    ggml_ds41_bulk_profile_plan plan{};plan.profile=-1;plan.count=3;
    for(int i=0;i<3;++i){plan.ends[i]=(i+1)*6;plan.profiles[i]=i;}
    auto *bulk=ggml_ds41_bulk_segmented_ffn(ctx,x,ids,weights,banks,formats,shared,h,10.f,e,&plan);
    constexpr size_t words=2*e+sizeof(ds41_sample_tail)/8;
    ggml_tensor *journals[3],*captures[3];
    auto *graph=ggml_new_graph(ctx);
    for(int i=0;i<3;++i) {
        journals[i]=ggml_new_tensor_1d(ctx,GGML_TYPE_I64,words);
        auto *out=ggml_view_2d(ctx,bulk,d,6,bulk->nb[1],i*6*bulk->nb[1]);
        auto *in=ggml_view_2d(ctx,x,d,6,x->nb[1],i*6*x->nb[1]);
        auto *route=ggml_view_2d(ctx,ids,6,6,ids->nb[1],i*6*ids->nb[1]);
        auto *w=ggml_view_2d(ctx,weights,6,6,weights->nb[1],i*6*weights->nb[1]);
        captures[i]=ggml_ds41_prefill_profile_capture(ctx,out,in,route,w,journals[i],formats,e);
        assert(ggml_backend_supports_op(backend,captures[i]));
        ggml_build_forward_expand(graph,captures[i]);
    }
    const int policy=captures[1]->op_params[1];captures[1]->op_params[1]=1;
    assert(!ggml_backend_supports_op(backend,captures[1]));captures[1]->op_params[1]=policy;
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
    ggml_backend_buffer_clear(buffer,0);
    // Both fast profiles use the resident IQ2/Q2 fallback in this fixture.
    // Numerical IQ1 dispatch is covered by the separate mixed-codec fixture.
    void *payload[3];const ggml_type types[]{GGML_TYPE_IQ2_XXS,GGML_TYPE_IQ2_XXS,GGML_TYPE_Q2_K};
    std::vector<uint64_t> pointers(18*e);
    for(int p=0;p<3;++p) {
        const size_t bytes=ggml_row_size(types[p],p==2?h:d)*(p==2?d:h);
        assert(hipMalloc(&payload[p],bytes)==hipSuccess);
        assert(hipMemset(payload[p],0,bytes)==hipSuccess);
        for(int bank=0;bank<3;++bank)for(int expert=0;expert<e;++expert)
            pointers[p*3*e+bank*e+expert]=reinterpret_cast<uintptr_t>(payload[p]);
    }
    ggml_backend_tensor_set(banks,pointers.data(),0,pointers.size()*8);
    std::vector<uint8_t> codecs(3*e,16);ggml_backend_tensor_set(formats,codecs.data(),0,codecs.size());
    std::vector<int32_t> selected(6*n);std::vector<float> routing(6*n,1.f/6);
    for(int i=0;i<6*n;++i)selected[i]=i%6;
    ggml_backend_tensor_set(ids,selected.data(),0,selected.size()*4);
    ggml_backend_tensor_set(weights,routing.data(),0,routing.size()*4);
    std::vector<uint64_t> initial(words,0),actual(words);
    for(int i=0;i<2*e;++i)initial[i]=17;
    auto *tail=reinterpret_cast<ds41_sample_tail*>(initial.data()+2*e);
    tail->magic=DS41_SAMPLE_MAGIC;tail->enabled=1;tail->cadence=32;tail->request_hash=101;
    tail->base_position=64;tail->epoch=1;tail->counter=7;
    for(auto *journal:journals)ggml_backend_tensor_set(journal,initial.data(),0,words*8);
    assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    for(int i=0;i<3;++i) {
        ggml_backend_tensor_get(journals[i],actual.data(),0,words*8);
        if(i)assert(actual==initial);
        else {
            for(int expert=0;expert<e;++expert){assert(actual[expert]==23);assert(actual[e+expert]==17);}
            const auto *observed=reinterpret_cast<const ds41_sample_tail*>(actual.data()+2*e);
            assert(observed->counter==13);
        }
        int completion=-1;ggml_backend_tensor_get(captures[i],&completion,0,4);assert(completion==1);
    }
    ggml_backend_buffer_free(buffer);ggml_free(ctx);
    for(void *p:payload)assert(hipFree(p)==hipSuccess);
    ggml_backend_free(backend);
}
