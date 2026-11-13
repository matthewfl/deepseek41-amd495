#include "ds41-adaptive-ffn.cuh"
#include "ds41-sample-layout.h"
#include "../ggml-ds41-ffn-cohort.h"
#include "../ggml-ds41-bulk.h"
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#if defined(GGML_USE_HIP)
#include "ds41-mixed-kernels/native/ds41_batched_mixed_ffn.cuh"
#include "ds41-mixed-kernels/native/ds41_profiled_ffn.cuh"
#include "ds41-mixed-kernels/native/ds41_grouped_ffn.cuh"
#include "ds41-sample-capture.cuh"

static __global__ void ds41_sum_weighted_routes(const float * routes,const float * shared,const float * weights,
        float * output,int dim,int used,const int32_t * ids,unsigned long long * counts,int experts,const uint8_t * formats, const float * input, ds41_sample_tail * samples) {
    int index=blockIdx.x*blockDim.x+threadIdx.x;
    if(counts && blockIdx.x==0 && threadIdx.x<used && weights[threadIdx.x]!=0.f){
        const int expert=ids[threadIdx.x];
        if(expert>=0&&expert<experts){atomicAdd(counts+expert,1ull);if(formats[expert]==4)atomicAdd(counts+experts+expert,1ull);}
    }
    ds41_capture_sample(samples,input,ids,weights,formats,dim,used,experts);
    if(index>=dim)return;
    // Inputs have already been route weighted according to their codec's
    // established activation/rounding boundary. Never multiply routing again.
    float sum=0.f;
    for(int slot=0;slot<used;++slot)if(weights[slot]!=0.f)sum=__fadd_rn(sum,routes[slot*dim+index]);
    output[index]=__fadd_rn(sum,shared[index]);
}

bool ggml_cuda_ds41_adaptive_ffn_supported(const ggml_tensor * dst) {
    if(!dst || dst->type!=GGML_TYPE_F32)return false;
    const int marker=ggml_get_op_params_i32(dst,GGML_DS41_FFN_COHORT_TAG_PARAM);
    const bool cohort=marker==GGML_DS41_FFN_COHORT_TAG;
    if(marker && !cohort)return false;
    const int image_rows=ggml_get_op_params_i32(dst,GGML_DS41_FFN_COHORT_ROWS_PARAM);
    if(cohort && (!dst->src[7]||!dst->src[8]||!dst->src[9]||image_rows<1||
        image_rows>GGML_DS41_FFN_COHORT_MAX_ROWS))return false;
    if(dst->src[8] && (!dst->src[7] || dst->src[8]->type!=GGML_TYPE_I64 || !ggml_is_contiguous(dst->src[8]) || dst->src[8]->ne[0]!=GGML_DS41_SAMPLE_ROW_WORDS || ggml_nelements(dst->src[8])!=GGML_DS41_SAMPLE_ROW_WORDS*dst->ne[1]))return false;
    for(int j=0;j<7;++j)if(!dst->src[j] || !ggml_is_contiguous(dst->src[j]))return false;
    const int profile_experts=ggml_get_op_params_i32(dst,GGML_DS41_FFN_PROFILE_EXPERTS_PARAM);
    if(profile_experts<0 || profile_experts>4096 ||
       (profile_experts && (!dst->src[7]||!dst->src[8]||dst->src[3]->ne[0]!=3*profile_experts)))return false;
    const int64_t logical_experts=profile_experts?profile_experts:dst->src[3]->ne[0];
    if(dst->src[7] && (dst->src[7]->type!=GGML_TYPE_I64 || !ggml_is_contiguous(dst->src[7]) || (ggml_nelements(dst->src[7])!=2*logical_experts && ggml_nelements(dst->src[7])!=2*logical_experts+sizeof(ds41_sample_tail)/8)))return false;
    if (dst->src[9] && (!dst->src[7] || !dst->src[8] ||
        dst->src[9]->type!=GGML_TYPE_I64 || !ggml_is_contiguous(dst->src[9]) ||
        ggml_nelements(dst->src[7])!=2*logical_experts+sizeof(ds41_sample_tail)/8 ||
        dst->src[9]->ne[0]!=ggml_nelements(dst->src[7]) ||
        dst->src[9]->ne[2]!=1 || dst->src[9]->ne[3]!=1 ||
        dst->src[9]->ne[1]<1 || dst->src[9]->ne[1]>(cohort?GGML_DS41_FFN_COHORT_MAX_ROWS:4) ||
        (cohort && dst->src[9]->ne[1]!=image_rows) ||
        ggml_get_op_params_i32(dst,2)<0 ||
        ggml_get_op_params_i32(dst,2)+dst->ne[1]>dst->src[9]->ne[1]+(cohort?0:1))) return false;
    int32_t inter=0;float limit=0;memcpy(&inter,dst->op_params,4);memcpy(&limit,(const char*)dst->op_params+4,4);
    const int64_t dim=dst->ne[0],routes=dst->src[1]->ne[0],experts=dst->src[3]->ne[0];
    if(cohort && (dst->src[8]->ne[1]!=dst->ne[1]||dst->src[8]->ne[2]!=1||dst->src[8]->ne[3]!=1||
        dim!=DS41_SAMPLE_WIDTH||routes!=DS41_SAMPLE_ROUTES||experts<DS41_SAMPLE_ROUTES||
        ggml_nbytes(dst->src[5])<(profile_experts?ggml_ds41_profiled_layout(int(dim),inter,int(routes),int(dst->ne[1])).bytes:ggml_ds41_ffn_cohort_scratch_bytes(int(dim),inter,int(routes),int(dst->ne[1])))))return false;
    if(profile_experts && (ggml_ds41_profiled_layout(int(dim),inter,int(routes),int(dst->ne[1])).bytes==0 ||
       ggml_nbytes(dst->src[5])<ggml_ds41_profiled_layout(int(dim),inter,int(routes),int(dst->ne[1])).bytes))return false;
    return dim>=256&&dim<=8192&&dim%256==0&&dst->ne[1]>=1&&dst->ne[1]<=(cohort?GGML_DS41_FFN_COHORT_MAX_ROWS:5)&&dst->ne[2]==1&&dst->ne[3]==1&&
        inter>=256&&inter<=8192&&inter%256==0&&std::isfinite(limit)&&limit>0&&
        routes>=1&&routes*dst->ne[1]<=(cohort?GGML_DS41_FFN_COHORT_MAX_ROUTES:32)&&experts>=1&&experts<=(profile_experts?12288:4096)&&
        dst->src[0]->type==GGML_TYPE_F32&&ggml_nelements(dst->src[0])==dim*dst->ne[1]&&
        dst->src[1]->type==GGML_TYPE_I32&&ggml_nelements(dst->src[1])==routes*dst->ne[1]&&dst->src[1]->ne[1]==dst->ne[1]&&
        dst->src[2]->type==GGML_TYPE_F32&&ggml_nelements(dst->src[2])==routes*dst->ne[1]&&
        dst->src[3]->type==GGML_TYPE_I64&&dst->src[3]->ne[1]==6&&ggml_nelements(dst->src[3])==6*experts&&
        dst->src[4]->type==GGML_TYPE_I8&&ggml_nelements(dst->src[4])==experts&&
        dst->src[5]->type==GGML_TYPE_F32&&
        dst->src[6]->type==GGML_TYPE_F32&&ggml_nelements(dst->src[6])==dim*dst->ne[1];
}

static __global__ void ds41_expand_token_routes(const float*x,float*expanded,int dim,int used,int tokens){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i<dim*used*tokens)expanded[i]=x[(i/(dim*used))*dim+i%dim];}
static __global__ void ds41_sum_batched_routes(const float*routes,const float*shared,const float*weights,float*out,int dim,int used,int tokens){int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=dim*tokens)return;int t=i/dim,d=i%dim;float sum=0;for(int r=0;r<used;r++)if(weights[t*used+r]!=0)sum=__fadd_rn(sum,routes[(t*used+r)*dim+d]);out[i]=__fadd_rn(sum,shared[i]);}

// Explicit bank-aware path. The ordinary operator below keeps its existing
// grouped kernels and scratch layout; no global precision switch is performed.
static void ds41_run_profiled_ffn(ggml_backend_cuda_context &ctx,ggml_tensor *dst) {
    const int experts=ggml_get_op_params_i32(dst,GGML_DS41_FFN_PROFILE_EXPERTS_PARAM);
    const int dim=int(dst->ne[0]),tokens=int(dst->ne[1]),used=int(dst->src[1]->ne[0]);
    const int routes=used*tokens,inter=ggml_get_op_params_i32(dst,0);
    float limit;memcpy(&limit,reinterpret_cast<const char*>(dst->op_params)+4,4);
    const auto layout=ggml_ds41_profiled_layout(dim,inter,used,tokens);
    auto *base=static_cast<uint8_t*>(dst->src[5]->data);
    auto workspace=ds41_mixed::wide_workspace_from_buffer(base,dim,inter,routes);
    auto *expanded=reinterpret_cast<float*>(base+layout.expanded);
    auto *contributions=reinterpret_cast<float*>(base+layout.contributions);
    auto *selected=reinterpret_cast<int32_t*>(base+layout.selected);
    auto stream=ctx.stream();
    const auto *input=static_cast<const float*>(dst->src[0]->data);
    if(tokens>1) {
        ds41_expand_token_routes<<<(routes*dim+255)/256,256,0,stream>>>(input,expanded,dim,used,tokens);
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(ds41_profiled::launch(static_cast<const uint64_t*>(dst->src[3]->data),
        static_cast<const uint8_t*>(dst->src[4]->data),static_cast<const int32_t*>(dst->src[1]->data),
        static_cast<const ds41_sample_row*>(dst->src[8]->data),selected,tokens>1?expanded:input,
        static_cast<const float*>(dst->src[2]->data),contributions,workspace,
        dim,inter,experts,used,tokens,tokens>1?routes:1,dim,limit,stream));
    ds41_sum_batched_routes<<<(dim*tokens+255)/256,256,0,stream>>>(contributions,
        static_cast<const float*>(dst->src[6]->data),static_cast<const float*>(dst->src[2]->data),
        static_cast<float*>(dst->data),dim,used,tokens);
    CUDA_CHECK(cudaGetLastError());
    auto *counts=static_cast<unsigned long long*>(dst->src[7]->data);
    auto *samples=ggml_nelements(dst->src[7])>2*experts?reinterpret_cast<ds41_sample_tail*>(counts+2*experts):nullptr;
    const bool cohort=ggml_get_op_params_i32(dst,GGML_DS41_FFN_COHORT_TAG_PARAM)==GGML_DS41_FFN_COHORT_TAG;
    if(cohort) {
        ds41_capture_cohort_rows<12><<<1,256,0,stream>>>(counts,samples,
            static_cast<const ds41_sample_row*>(dst->src[8]->data),input,
            static_cast<const int32_t*>(dst->src[1]->data),static_cast<const float*>(dst->src[2]->data),
            static_cast<const uint8_t*>(dst->src[4]->data),dim,used,experts,tokens,
            static_cast<uint64_t*>(dst->src[9]->data),int(dst->src[9]->ne[1]),ggml_get_op_params_i32(dst,2));
    } else {
        ds41_capture_paged_rows<<<1,256,0,stream>>>(counts,samples,
            static_cast<const ds41_sample_row*>(dst->src[8]->data),input,
            static_cast<const int32_t*>(dst->src[1]->data),static_cast<const float*>(dst->src[2]->data),
            static_cast<const uint8_t*>(dst->src[4]->data),dim,used,experts,tokens);
    }
    CUDA_CHECK(cudaGetLastError());
}

void ggml_cuda_op_ds41_adaptive_ffn(ggml_backend_cuda_context & ctx,ggml_tensor * dst) {
    GGML_ASSERT(ggml_cuda_ds41_adaptive_ffn_supported(dst));
    if(ggml_get_op_params_i32(dst,GGML_DS41_FFN_PROFILE_EXPERTS_PARAM)) {
        ds41_run_profiled_ffn(ctx,dst);return;
    }
    static std::atomic<bool> announced{false};
    if (!announced.exchange(true,std::memory_order_relaxed))
        std::fprintf(stderr,"[ds41-adaptive-ffn] typed whole-FFN GPU operator active; route weighting and shared combine owned here\n");
    int32_t inter=0;float limit=0;memcpy(&inter,dst->op_params,4);memcpy(&limit,(const char*)dst->op_params+4,4);
    const bool cohort=ggml_get_op_params_i32(dst,GGML_DS41_FFN_COHORT_TAG_PARAM)==GGML_DS41_FFN_COHORT_TAG;
    const int dim=int(dst->ne[0]),routes=int(dst->src[1]->ne[0]),experts=int(dst->src[3]->ne[0]);
    // Prefix images copy the full bounded journal once per candidate row.
    // More lanes improve cold snapshot stores on gfx1151; retain the existing
    // launch for other devices and captures without these snapshot owners.
    const int capture_threads=dst->src[9] &&
        ggml_cuda_info().devices[ctx.device].cc==GGML_CUDA_CC_OFFSET_AMD+0x1151?1024:256;
    static std::atomic<bool> snapshot_announced{false};
    if (capture_threads==1024 && !snapshot_announced.exchange(true,std::memory_order_relaxed))
        std::fprintf(stderr,"[ds41-paged-journal] capture_threads=1024 prefix_images=1\n");
    if(dst->ne[1]>1){
        const int tokens=int(dst->ne[1]),total=routes*tokens;
        auto*base=static_cast<uint8_t*>(dst->src[5]->data);
        size_t offset=cohort?ds41_mixed::wide_workspace_bytes(dim,inter,total):ds41_mixed::workspace_bytes(dim,inter,total);
        auto workspace=cohort?ds41_mixed::wide_workspace_from_buffer(base,dim,inter,total):ds41_mixed::workspace_from_buffer(base,dim,inter,total);
        if(!cohort) {
            offset=(offset+255)/256*256;
            workspace.q8_input=base+offset;offset+=size_t(total)*dim/32*36;
            offset=(offset+255)/256*256;
            workspace.native_activation=reinterpret_cast<unsigned short*>(base+offset);offset+=size_t(total)*dim*2;
        }
        offset=(offset+255)/256*256;
        auto*expanded=reinterpret_cast<float*>(base+offset);offset+=size_t(total)*dim*4;
        auto*contrib=reinterpret_cast<float*>(base+offset);offset+=size_t(total)*dim*4;
        const bool grouped=cohort && tokens>=8 && tokens<=12 &&
            ggml_cuda_info().devices[ctx.device].cc==GGML_CUDA_CC_OFFSET_AMD+0x1151;
        ds41_grouped_ffn::Triple *groups=nullptr;int *fallback=nullptr;
        if(grouped) {
            offset=(offset+255)/256*256;
            groups=reinterpret_cast<ds41_grouped_ffn::Triple*>(base+offset);
            offset+=GGML_DS41_FFN_COHORT_MAX_GROUPS*sizeof(*groups);
            fallback=reinterpret_cast<int*>(base+offset);
            offset+=GGML_DS41_FFN_COHORT_MAX_ROUTES*sizeof(*fallback);
        }
        GGML_ASSERT(offset<=ggml_nbytes(dst->src[5]));
        auto stream=ctx.stream();
        ds41_expand_token_routes<<<(total*dim+255)/256,256,0,stream>>>(static_cast<const float*>(dst->src[0]->data),expanded,dim,routes,tokens);
        CUDA_CHECK(cudaGetLastError());
        if(grouped) CUDA_CHECK(ds41_grouped_ffn::launch(static_cast<const uint64_t*>(dst->src[3]->data),static_cast<const uint8_t*>(dst->src[4]->data),static_cast<const int32_t*>(dst->src[1]->data),expanded,static_cast<const float*>(dst->src[2]->data),contrib,workspace,groups,fallback,dim,inter,total,experts,limit,stream));
        else CUDA_CHECK((cohort?ds41_mixed::launch_batched_wide:ds41_mixed::launch_batched)(static_cast<const uint64_t*>(dst->src[3]->data),static_cast<const uint8_t*>(dst->src[4]->data),static_cast<const int32_t*>(dst->src[1]->data),expanded,static_cast<const float*>(dst->src[2]->data),contrib,workspace,dim,inter,total,experts,dim,limit,stream));
        ds41_sum_batched_routes<<<(dim*tokens+255)/256,256,0,stream>>>(contrib,static_cast<const float*>(dst->src[6]->data),static_cast<const float*>(dst->src[2]->data),static_cast<float*>(dst->data),dim,routes,tokens);
        CUDA_CHECK(cudaGetLastError());
        if(dst->src[8]) {
            auto *counts=static_cast<unsigned long long*>(dst->src[7]->data);
            auto *samples=ggml_nelements(dst->src[7])>2*experts?reinterpret_cast<ds41_sample_tail*>(counts+2*experts):nullptr;
            if(cohort) {
                ds41_capture_cohort_rows<GGML_DS41_FFN_COHORT_MAX_ROWS><<<1,capture_threads,0,stream>>>(counts,samples,
                    static_cast<const ds41_sample_row*>(dst->src[8]->data),static_cast<const float*>(dst->src[0]->data),
                    static_cast<const int32_t*>(dst->src[1]->data),static_cast<const float*>(dst->src[2]->data),
                    static_cast<const uint8_t*>(dst->src[4]->data),dim,routes,experts,tokens,
                    static_cast<uint64_t*>(dst->src[9]->data),int(dst->src[9]->ne[1]),ggml_get_op_params_i32(dst,2));
            } else ds41_capture_paged_rows<<<1,capture_threads,0,stream>>>(counts,samples,static_cast<const ds41_sample_row*>(dst->src[8]->data),static_cast<const float*>(dst->src[0]->data),static_cast<const int32_t*>(dst->src[1]->data),static_cast<const float*>(dst->src[2]->data),static_cast<const uint8_t*>(dst->src[4]->data),dim,routes,experts,tokens,
                dst->src[9]?static_cast<uint64_t*>(dst->src[9]->data):nullptr,
                dst->src[9]?int(dst->src[9]->ne[1]):0,ggml_get_op_params_i32(dst,2));
            CUDA_CHECK(cudaGetLastError());
        } else if(dst->src[7]) {
            auto *counts=static_cast<unsigned long long*>(dst->src[7]->data);
            auto *samples=ggml_nelements(dst->src[7])>2*experts?
                reinterpret_cast<ds41_sample_tail*>(counts+2*experts):nullptr;
            ds41_capture_contiguous_rows<<<1,256,0,stream>>>(counts,samples,
                static_cast<const float*>(dst->src[0]->data),
                static_cast<const int32_t*>(dst->src[1]->data),
                static_cast<const float*>(dst->src[2]->data),
                static_cast<const uint8_t*>(dst->src[4]->data),dim,routes,experts,tokens);
            CUDA_CHECK(cudaGetLastError());
        }
        return;
    }
    const size_t workspace_bytes=ds41_mixed::workspace_bytes(dim,inter,routes);
    const size_t route_offset=(workspace_bytes+255)/256*256;
    GGML_ASSERT(route_offset+size_t(routes)*dim*sizeof(float)<=ggml_nbytes(dst->src[5]));
    auto * allocation=static_cast<uint8_t *>(dst->src[5]->data);
    auto workspace=ds41_mixed::workspace_from_buffer(allocation,dim,inter,routes);
    auto * route_output=reinterpret_cast<float *>(allocation+route_offset);
    auto stream=ctx.stream();
    CUDA_CHECK(ds41_mixed::launch(static_cast<const uint64_t *>(dst->src[3]->data),
        static_cast<const uint8_t *>(dst->src[4]->data),static_cast<const int32_t *>(dst->src[1]->data),
        static_cast<const float *>(dst->src[0]->data),static_cast<const float *>(dst->src[2]->data),
        route_output,workspace,dim,inter,routes,experts,dim,limit,stream));
    ds41_sum_weighted_routes<<<(dim+255)/256,256,0,stream>>>(route_output,
        static_cast<const float *>(dst->src[6]->data),static_cast<const float *>(dst->src[2]->data),static_cast<float *>(dst->data),dim,routes,
        static_cast<const int32_t *>(dst->src[1]->data),
        dst->src[7]&&!dst->src[8]?static_cast<unsigned long long *>(dst->src[7]->data):nullptr,experts,static_cast<const uint8_t *>(dst->src[4]->data),static_cast<const float *>(dst->src[0]->data),
        dst->src[7] && !dst->src[8] && ggml_nelements(dst->src[7])>2*experts?reinterpret_cast<ds41_sample_tail *>(static_cast<uint64_t *>(dst->src[7]->data)+2*experts):nullptr);
    CUDA_CHECK(cudaGetLastError());
    if(dst->src[8]) {
        auto *counts=static_cast<unsigned long long*>(dst->src[7]->data);
        auto *samples=ggml_nelements(dst->src[7])>2*experts?reinterpret_cast<ds41_sample_tail*>(counts+2*experts):nullptr;
        if(cohort) {
            ds41_capture_cohort_rows<GGML_DS41_FFN_COHORT_MAX_ROWS><<<1,capture_threads,0,stream>>>(counts,samples,
                static_cast<const ds41_sample_row*>(dst->src[8]->data),static_cast<const float*>(dst->src[0]->data),
                static_cast<const int32_t*>(dst->src[1]->data),static_cast<const float*>(dst->src[2]->data),
                static_cast<const uint8_t*>(dst->src[4]->data),dim,routes,experts,1,
                static_cast<uint64_t*>(dst->src[9]->data),int(dst->src[9]->ne[1]),ggml_get_op_params_i32(dst,2));
        } else ds41_capture_paged_rows<<<1,capture_threads,0,stream>>>(counts,samples,static_cast<const ds41_sample_row*>(dst->src[8]->data),static_cast<const float*>(dst->src[0]->data),static_cast<const int32_t*>(dst->src[1]->data),static_cast<const float*>(dst->src[2]->data),static_cast<const uint8_t*>(dst->src[4]->data),dim,routes,experts,1,
            dst->src[9]?static_cast<uint64_t*>(dst->src[9]->data):nullptr,
            dst->src[9]?int(dst->src[9]->ne[1]):0,ggml_get_op_params_i32(dst,2));
        CUDA_CHECK(cudaGetLastError());
    }
}

#include "ds41-prefill-journal.cuh"
bool ggml_cuda_ds41_prefill_capture_supported(const ggml_tensor *dst) {
    if(!dst||dst->type!=GGML_TYPE_I32||ggml_nelements(dst)!=1)return false;
    for(int i=0;i<6;++i)if(!dst->src[i])return false;
    const auto*x=dst->src[1];const auto*ids=dst->src[2];const auto*w=dst->src[3];const auto*j=dst->src[4];
    int experts=0;memcpy(&experts,dst->op_params,sizeof(experts));
    const auto *formats=dst->src[5];
    const auto *producer=dst->src[0];
    while(producer->view_src)producer=producer->view_src;
    const int policy=ggml_get_op_params_i32(dst,1);
    if(policy<0 || policy>3 || (policy &&
       ggml_ds41_bulk_capture_profile(dst->src[0],experts)!=policy-1))return false;
    return producer->op==GGML_OP_DS41_BULK_FFN&&producer->src[4]==formats&&formats->type==GGML_TYPE_I8&&ggml_is_contiguous(formats)&&ggml_nelements(formats)==(policy?3*experts:experts)&&
        dst->src[0]->type==GGML_TYPE_F32&&ggml_are_same_shape(dst->src[0],x)&&experts>=6&&experts<=4096&&x->type==GGML_TYPE_F32&&ggml_is_contiguous(x)&&
        x->ne[0]==DS41_SAMPLE_WIDTH&&x->ne[1]>=1&&x->ne[1]<=16384&&x->ne[2]==1&&x->ne[3]==1&&
        ids->type==GGML_TYPE_I32&&ggml_is_contiguous(ids)&&ids->ne[0]==DS41_SAMPLE_ROUTES&&ids->ne[1]==x->ne[1]&&ggml_nelements(ids)==DS41_SAMPLE_ROUTES*x->ne[1]&&
        w->type==GGML_TYPE_F32&&ggml_is_contiguous(w)&&ggml_nelements(w)==ggml_nelements(ids)&&
        j->type==GGML_TYPE_I64&&ggml_is_contiguous(j)&&ggml_nelements(j)==2*experts+sizeof(ds41_sample_tail)/8;
}
static __global__ void ds41_complete_fast_prefill(int *completed) {
    *completed=1;
}
void ggml_cuda_op_ds41_prefill_capture(ggml_backend_cuda_context&ctx,ggml_tensor*dst) {
    GGML_ASSERT(ggml_cuda_ds41_prefill_capture_supported(dst));
    int experts=0;memcpy(&experts,dst->op_params,sizeof(experts));
    // Keep the completed FFN dependency, but never turn fast traffic into
    // full-model promotion or calibration evidence.
    if(ggml_get_op_params_i32(dst,1)>1) {
        ds41_complete_fast_prefill<<<1,1,0,ctx.stream()>>>(static_cast<int*>(dst->data));
        CUDA_CHECK(cudaGetLastError());
        return;
    }
    auto*counts=static_cast<uint64_t*>(dst->src[4]->data);
    ds41_capture_prefill_slice<<<1,256,0,ctx.stream()>>>(counts,
        reinterpret_cast<ds41_sample_tail*>(counts+2*experts),
        static_cast<const float*>(dst->src[1]->data),static_cast<const int32_t*>(dst->src[2]->data),
        static_cast<const float*>(dst->src[3]->data),static_cast<const uint8_t*>(dst->src[5]->data),experts,int(dst->src[1]->ne[1]),static_cast<int*>(dst->data));
    CUDA_CHECK(cudaGetLastError());
}

bool ggml_cuda_ds41_commit_prefill(ggml_backend_cuda_context&ctx,void*committed,
    const void*tentative,size_t stride,int experts,int layers,uint64_t rows,
    const void*epochs,void*device_status,int*host_status){
    if(!committed||!tentative||committed==tentative||!epochs||!device_status||!host_status||
       experts<6||experts>4096||layers<1||layers>128||rows<6||rows>16384||
       stride!=size_t(2*experts)+sizeof(ds41_sample_tail)/8)return false;
    auto stream=ctx.stream();auto*invalid=static_cast<int*>(device_status);
    CUDA_CHECK(cudaMemsetAsync(invalid,0,sizeof(int),stream));
    ds41_validate_prefill_journal<<<1,256,0,stream>>>(static_cast<const uint64_t*>(tentative),stride,experts,layers,rows,static_cast<const uint64_t*>(epochs),invalid);
    CUDA_CHECK(cudaGetLastError());
    ds41_merge_prefill_journal<<<layers,256,0,stream>>>(static_cast<uint64_t*>(committed),static_cast<const uint64_t*>(tentative),stride,experts,invalid);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpyAsync(host_status,invalid,sizeof(int),cudaMemcpyDeviceToHost,stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));
    return *host_status==0;
}
#endif
