/*
MIT License

Copyright (c) 2026 gufo contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

*/
// Bounded component experiment, not a production dispatch or model-quality claim.
// WMMA fragment/layout adapted from local Gufo minimax_h3/dense.hip (see README).
#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include "common/cuda_graph_overrides.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <hip/hip_runtime.h>
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#define H(call) do {auto err=(call);if(err!=hipSuccess){fprintf(stderr,"HIP %s:%d %s\n",__FILE__,__LINE__,hipGetErrorString(err));abort();}}while(0)
using Fragment=unsigned short __attribute__((ext_vector_type(16)));
using Accumulator=float __attribute__((ext_vector_type(8)));
// Host admission requires every nonzero decoded weight to be a finite BF16
// NORMAL value exactly representable in BF16. Zero codes are also supported.
// Branchless normal/subnormal-E4M3 normalization avoids 16 divergent range
// fallbacks per fragment; unsupported scale ranges never enter this prototype.
__device__ __forceinline__ unsigned short decoded_bf16(unsigned code,unsigned scale) {
    const unsigned mag=code&127, exponent=mag>>3, mantissa=mag&7, sign=(code&128)<<8;
    const int high=31-__clz(mantissa|1);
    const int be=int(scale)+(exponent?int(exponent)-7:high-9);
    const unsigned bm=exponent?mantissa<<4:(mantissa<<(7-high))&127;
    const unsigned bits=sign|(unsigned(be)<<7)|bm;
    return static_cast<unsigned short>(mag?bits:sign);
}
template<int Q> __global__ __launch_bounds__(128)
void fused_mxfp8_bf16_wmma(const block_mxfp8 *__restrict__ weights,
    const float *__restrict__ input,float *__restrict__ output,int k,int rows,
    int64_t col_stride,int64_t group_stride) {
    const int wave=threadIdx.x/32,lane=threadIdx.x%32,sl=lane%16;
    const int first=int(blockIdx.x)*64+wave*16,row=first+sl,group=blockIdx.y;
    const int blocks=k/256;
    weights+=size_t(group)*rows*blocks;
    input+=group*group_stride;output+=size_t(group)*Q*rows;
    Accumulator acc{};
    for(int ks=0;ks<k;ks+=16) {
        Fragment a{},b{};
        if(row<rows) {
            const auto &block=weights[size_t(row)*blocks+ks/256];
            const unsigned scale=block.e[(ks%256)/32];
            const auto *codes=reinterpret_cast<const uint2 *>(block.qs+ks%256);
            const uint2 lo=codes[0],hi=codes[1];
            const unsigned words[4]={lo.x,lo.y,hi.x,hi.y};
#pragma unroll
            for(int z=0;z<16;++z)a[z]=decoded_bf16((words[z/4]>>(8*(z%4)))&255,scale);
        }
        if(sl<Q) {
#pragma unroll
            for(int z=0;z<16;++z)b[z]=hip_bfloat16(input[sl*col_stride+ks+z]).data;
        }
        acc=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a,b,acc);
    }
    if(sl<Q) {
#pragma unroll
        for(int z=0;z<8;++z) {
            const int outrow=first+2*z+(lane/16);
            if(outrow<rows)output[size_t(sl)*rows+outrow]=acc[z];
        }
    }
}
struct Shape {const char *name;int k,m,groups;bool permuted;};
static double weight(const block_mxfp8 &b,int index) {
    const unsigned c=b.qs[index],mag=c&127,ex=mag>>3,man=mag&7;
    assert(mag!=127);
    return (c&128?-1.:1.)*std::ldexp(double(ex?8+man:man),int(b.e[index/32])+(ex?int(ex)-137:-136));
}
static float bf16(float value){return ggml_bf16_to_fp32(ggml_fp32_to_bf16(value));}
struct TimedGraph {
    hipGraph_t graph=nullptr;hipGraphExec_t exec=nullptr;
    ~TimedGraph(){if(exec)H(hipGraphExecDestroy(exec));if(graph)H(hipGraphDestroy(graph));}
    template<class F>void capture(hipStream_t stream,F call){call();H(hipStreamSynchronize(stream));H(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal));call();H(hipStreamEndCapture(stream,&graph));H(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));}
    double time(hipStream_t stream) {
        for(int i=0;i<8;++i)H(hipGraphLaunch(exec,stream));H(hipStreamSynchronize(stream));
        hipEvent_t a,b;H(hipEventCreate(&a));H(hipEventCreate(&b));H(hipEventRecord(a,stream));
        constexpr int repeat=100;
        for(int i=0;i<repeat;++i)H(hipGraphLaunch(exec,stream));
        H(hipEventRecord(b,stream));H(hipEventSynchronize(b));float ms;H(hipEventElapsedTime(&ms,a,b));H(hipEventDestroy(a));H(hipEventDestroy(b));return ms/repeat;
    }
};
static void check(ggml_backend_t backend,Shape s) {
    auto ctx=ggml_init({ggml_tensor_overhead()*32+ggml_graph_overhead_custom(32,false),nullptr,true});assert(ctx);
    auto *w=ggml_new_tensor_3d(ctx,GGML_TYPE_MXFP8,s.k,s.m,s.groups);
    auto *storage=s.permuted?ggml_new_tensor_3d(ctx,GGML_TYPE_F32,s.k,s.groups,5):ggml_new_tensor_3d(ctx,GGML_TYPE_F32,s.k,5,s.groups);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);assert(buffer);
    std::mt19937 rng(4951017);
    std::vector<block_mxfp8> packed(size_t(s.k)*s.m*s.groups/256);
    for(auto &b:packed){for(auto &e:b.e)e=uint8_t(108+rng()%8);for(auto &c:b.qs){c=uint8_t(rng());if((c&127)==127)c=0;}}
    // Independent physical-format decode and exact BF16 representability gate.
    double max_weight=0;
    for(const auto &b:packed)for(int i=0;i<256;++i){const float f=float(weight(b,i));assert(std::isfinite(f)&&bf16(f)==f && (f==0 || std::abs(f)>=std::ldexp(1.f,-126)));max_weight=std::max(max_weight,std::abs(double(f)));}
    std::vector<float> input(ggml_nelements(storage));for(auto &v:input)v=float(int(rng()%20001)-10000)/10000.f;
    ggml_backend_tensor_set(w,packed.data(),0,packed.size()*sizeof(block_mxfp8));ggml_backend_tensor_set(storage,input.data(),0,input.size()*4);
    const auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
    for(int q:{2,3,5}) {
        auto gc=ggml_init({ggml_tensor_overhead()*32+ggml_graph_overhead_custom(32,false),nullptr,true});assert(gc);
        auto *x=s.permuted?ggml_view_3d(gc,storage,s.k,q,s.groups,storage->nb[2],storage->nb[1],0):ggml_view_3d(gc,storage,s.k,q,s.groups,storage->nb[1],storage->nb[2],0);
        auto *out=ggml_mul_mat(gc,w,x);ggml_set_output(out);auto *graph=ggml_new_graph_custom(gc,32,false);ggml_build_forward_expand(graph,out);
        auto allocator=ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));assert(ggml_gallocr_alloc_graph(allocator,graph));
        float *result=nullptr;H(hipMalloc(&result,size_t(s.m)*q*s.groups*4));
        auto native=[&]{assert(ggml_backend_graph_compute_async(backend,graph)==GGML_STATUS_SUCCESS);};
        auto fused=[&]{const dim3 grid((s.m+63)/64,s.groups);const int64_t cs=x->nb[1]/4,gs=x->nb[2]/4;
            if(q==2)fused_mxfp8_bf16_wmma<2><<<grid,128,0,stream>>>((const block_mxfp8*)w->data,(const float*)x->data,result,s.k,s.m,cs,gs);
            if(q==3)fused_mxfp8_bf16_wmma<3><<<grid,128,0,stream>>>((const block_mxfp8*)w->data,(const float*)x->data,result,s.k,s.m,cs,gs);
            if(q==5)fused_mxfp8_bf16_wmma<5><<<grid,128,0,stream>>>((const block_mxfp8*)w->data,(const float*)x->data,result,s.k,s.m,cs,gs);
            H(hipGetLastError());};
        native();fused();H(hipStreamSynchronize(stream));
        std::vector<float> a(size_t(s.m)*q*s.groups),n(a.size());H(hipMemcpy(a.data(),result,a.size()*4,hipMemcpyDeviceToHost));ggml_backend_tensor_get(out,n.data(),0,n.size()*4);
        double err=0,energy=0,nativeerr=0,nativeenergy=0,bf_vs_f32=0,f32energy=0,maxerr=0;
        for(int group=0;group<s.groups;++group)for(int sample=0;sample<16;++sample) {
            const int row=sample*(s.m-1)/15;
            for(int col=0;col<q;++col) {
                double ref=0,ref32=0;
                for(int i=0;i<s.k;++i){const auto &b=packed[(size_t(group)*s.m+row)*(s.k/256)+i/256];const double wv=weight(b,i%256);const float xv=input[(group*x->nb[2]+col*x->nb[1])/4+i];ref+=wv*bf16(xv);ref32+=wv*xv;}
                const size_t at=(size_t(group)*q+col)*s.m+row;assert(std::isfinite(a[at])&&std::isfinite(n[at]));
                err+=(a[at]-ref)*(a[at]-ref);energy+=ref*ref;nativeerr+=(n[at]-ref32)*(n[at]-ref32);nativeenergy+=ref32*ref32;bf_vs_f32+=(ref-ref32)*(ref-ref32);f32energy+=ref32*ref32;maxerr=std::max(maxerr,std::abs(a[at]-ref));
            }
        }
        printf("check shape=%s q=%d bf16_f64_nmse=%.12g native_f64_nmse=%.12g bf16_round_vs_f32_nmse=%.12g max_abs=%.12g exact_weight_max=%.9g\n",s.name,q,err/std::max(energy,1e-30),nativeerr/std::max(nativeenergy,1e-30),bf_vs_f32/std::max(f32energy,1e-30),maxerr,max_weight);fflush(stdout);
        assert(err/std::max(energy,1e-30)<1e-6);assert(nativeerr/std::max(nativeenergy,1e-30)<1e-11);
        {TimedGraph ng,fg;ng.capture(stream,native);fg.capture(stream,fused);
            for(int alt=0;alt<2;++alt){double nt,ft;if(alt){ft=fg.time(stream);nt=ng.time(stream);}else{nt=ng.time(stream);ft=fg.time(stream);}
                printf("{\"shape\":\"%s\",\"q\":%d,\"alt\":%d,\"weight_bytes\":%zu,\"native_ms\":%.9f,\"fused_bf16_wmma_ms\":%.9f,\"speedup\":%.6f}\n",s.name,q,alt,packed.size()*sizeof(block_mxfp8),nt,ft,nt/ft);fflush(stdout);}}
        H(hipFree(result));ggml_gallocr_free(allocator);ggml_free(gc);
    }
    ggml_backend_buffer_free(buffer);ggml_free(ctx);ggml_backend_cuda_trim_pool(backend);
}
int main(){setenv("GGML_CUDA_EAGER_REPLAY","0",1);setenv("GGML_CUDA_EAGER_POOL_ARENA","0",1);
    luce::common::ScopedCudaGraphOverrides scope(true,0,false,GGML_CUDA_DS4_MIX_MMV_PAGED_MAX_TOKENS,true);
    auto backend=ggml_backend_cuda_init(0);assert(backend);
    for(auto s:{Shape{"q_b",1280,32768,1,false},Shape{"out_a",4096,1024,8,true},Shape{"out_b",8192,5120,1,false}})check(backend,s);
    ggml_backend_free(backend);puts("MXFP8 BF16 WMMA bounded screen complete; BF16 reference criterion1e-6, model quality unqualified");}
