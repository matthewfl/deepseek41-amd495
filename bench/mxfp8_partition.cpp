// Bounded native MXFP8 q5: split4+1 versus one five-column graph. No model payload.
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include "common/cuda_graph_overrides.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#define H(call) do { auto e=(call); if(e!=hipSuccess){fprintf(stderr,"HIP %s\n",hipGetErrorString(e));abort();} } while(0)
struct Shape {const char *name;int k,n,groups;bool permuted;};
struct Graph {
    ggml_context *ctx=nullptr;ggml_cgraph *graph=nullptr;
    ggml_gallocr_t allocator=nullptr;ggml_tensor *out=nullptr;
    ~Graph(){if(allocator)ggml_gallocr_free(allocator);if(ctx)ggml_free(ctx);}
};
static void make(Graph &g,ggml_backend_t backend,ggml_tensor *w,ggml_tensor *x,int q,int columns) {
    g.ctx=ggml_init({ggml_tensor_overhead()*128+ggml_graph_overhead_custom(128,false),nullptr,true});
    assert(g.ctx);g.graph=ggml_new_graph_custom(g.ctx,128,false);
    for(int first=0;first<q;first+=columns) {
        const int count=std::min(columns,q-first);
        auto *part=ggml_view_3d(g.ctx,x,x->ne[0],count,x->ne[2],x->nb[1],x->nb[2],size_t(first)*x->nb[1]);
        // The real q1 grouped output projection materializes its input once.
        if(count==1 && x->ne[2]>1)part=ggml_cont(g.ctx,part);
        auto *out=ggml_mul_mat(g.ctx,w,part);
        g.out=g.out?ggml_concat(g.ctx,g.out,out,1):out;
    }
    ggml_set_output(g.out);ggml_build_forward_expand(g.graph,g.out);
    g.allocator=ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(g.allocator && ggml_gallocr_alloc_graph(g.allocator,g.graph));
}
static double time(Graph &g,ggml_backend_t backend) {
    for(int i=0;i<3;++i)assert(ggml_backend_graph_compute(backend,g.graph)==GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    hipEvent_t begin,end;H(hipEventCreate(&begin));H(hipEventCreate(&end));
    auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
    H(hipEventRecord(begin,stream));
    constexpr int repeat=100;
    for(int i=0;i<repeat;++i)assert(ggml_backend_graph_compute(backend,g.graph)==GGML_STATUS_SUCCESS);
    H(hipEventRecord(end,stream));H(hipEventSynchronize(end));
    float ms;H(hipEventElapsedTime(&ms,begin,end));H(hipEventDestroy(begin));H(hipEventDestroy(end));
    return ms/repeat;
}
static void check(ggml_backend_t backend,Shape s) {
    auto ctx=ggml_init({ggml_tensor_overhead()*16,nullptr,true});assert(ctx);
    auto *w=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP8,s.k,s.n,s.groups);
    auto *storage=s.permuted?ggml_new_tensor_3d(ctx,GGML_TYPE_F32,s.k,s.groups,5)
                            :ggml_new_tensor_3d(ctx,GGML_TYPE_F32,s.k,5,s.groups);
    auto *x=s.permuted?ggml_view_3d(ctx,storage,s.k,5,s.groups,storage->nb[2],storage->nb[1],0):storage;
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
    std::vector<block_mxfp8> encoded(size_t(s.k)*s.n*s.groups/QK_MXFP8);
    std::vector<float> row(s.k);std::mt19937 rng(4951017);
    for(int r=0;r<s.n*s.groups;++r) {
        for(auto &v:row)v=(float(int(rng()%20001)-10000)/10000.f)*.02f;
        quantize_row_mxfp8_ref(row.data(),encoded.data()+size_t(r)*s.k/QK_MXFP8,s.k);
    }
    ggml_backend_tensor_set(w,encoded.data(),0,encoded.size()*sizeof(block_mxfp8));
    std::vector<float> input(ggml_nelements(storage));
    for(auto &v:input)v=(float(int(rng()%20001)-10000)/10000.f)*.1f;
    ggml_backend_tensor_set(storage,input.data(),0,input.size()*4);
    for(int alt=0;alt<4;++alt) for(int v=0;v<2;++v) {
        const int q=5, columns=((alt+v)%2)?5:4;
        Graph production,reference;make(production,backend,w,x,q,columns);make(reference,backend,w,x,q,1);
        assert(ggml_backend_graph_compute(backend,production.graph)==GGML_STATUS_SUCCESS);
        assert(ggml_backend_graph_compute(backend,reference.graph)==GGML_STATUS_SUCCESS);
        std::vector<float> a(size_t(s.n)*q*s.groups),b(a.size());
        ggml_backend_tensor_get(production.out,a.data(),0,a.size()*4);
        ggml_backend_tensor_get(reference.out,b.data(),0,b.size()*4);
        double error=0,energy=0,maxabs=0;size_t different=0;
        for(size_t i=0;i<a.size();++i){assert(std::isfinite(a[i])&&std::isfinite(b[i]));
            const double delta=double(a[i])-b[i];error+=delta*delta;energy+=double(b[i])*b[i];
            maxabs=std::max(maxabs,std::abs(delta));different+=a[i]!=b[i];}
        double f64error=0,f64energy=0;
        for(int group=0;group<s.groups;++group) for(int sample=0;sample<8;++sample) {
            const int row=(sample*(s.n-1))/7;
            for(int col=0;col<q;++col) {
                double expected=0;
                for(int ki=0;ki<s.k;++ki) {
                    const auto &block=encoded[(size_t(group)*s.n+row)*(s.k/QK_MXFP8)+ki/QK_MXFP8];
                    const unsigned code=block.qs[ki%QK_MXFP8], mag=code&127, exponent=mag>>3, mantissa=mag&7;
                    const double weight=(code&128?-1.:1.)*std::ldexp(double(exponent?8+mantissa:mantissa),int(block.e[(ki%QK_MXFP8)/32])+(exponent?int(exponent)-137:-136));
                    expected+=weight*input[(group*x->nb[2]+col*x->nb[1])/4+ki];
                }
                const double actual=a[(size_t(group)*q+col)*s.n+row],delta=actual-expected;
                f64error+=delta*delta;f64energy+=expected*expected;
            }
        }
        printf("alt=%d columns=%d independent_f64_nmse=%.12g\n",alt,columns,f64error/std::max(f64energy,1e-30));
        assert(f64error/std::max(f64energy,1e-30)<1e-12);
        const double ms=time(production,backend),reference_ms=0;
        printf("{\"shape\":\"%s\",\"K\":%d,\"N\":%d,\"groups\":%d,\"q\":%d,\"weight_bytes\":%zu,\"production_partition\":\"%s\",\"ms_per_burst\":%.9f,\"ms_per_row\":%.9f,\"q1_burst_ms\":%.9f,\"different\":%zu,\"nmse\":%.12g,\"max_abs\":%.12g}\n",s.name,s.k,s.n,s.groups,q,ggml_nbytes(w),columns==4?"4+1":"5",ms,ms/q,reference_ms,different,error/std::max(energy,1e-30),maxabs);
        fflush(stdout);assert(different==0);
    }
    ggml_backend_synchronize(backend);ggml_backend_buffer_free(buffer);ggml_free(ctx);
    ggml_backend_cuda_trim_pool(backend);
}
int main(){
    // Match deepseek4_paged_gathered_step, including its calling-thread TLS.
    // Apply to BOTH production and independent-q1 graphs and their timings.
    luce::common::ScopedCudaGraphOverrides production_scope(
        true,0,false,GGML_CUDA_DS4_MIX_MMV_PAGED_MAX_TOKENS,true);
    auto backend=ggml_backend_cuda_init(0);assert(backend);
    for(auto s:{Shape{"q_b",1280,32768,1,false},Shape{"out_a",4096,1024,8,true},Shape{"out_b",8192,5120,1,false}})check(backend,s);
    ggml_backend_free(backend);puts("mxfp8-partition PASS 24 graph cases, exact q1 and sampled decoded F64");}
