#include "deepseek4/deepseek4_engram.h"
#include "deepseek4/deepseek4_internal.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include "ggml-quants.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <iostream>
#include <vector>

// No checkpoint: exercise native row264 projection through the ordinary Engram
// graph, including the wide-column BF16 GEMM fallback (no kv_pre bypass).
static std::vector<float> evaluate(ggml_backend_t backend, int tokens, int mode) {
    using namespace luce::common;
    const bool native = mode == 1;
    constexpr int width=32, copies=4, key_width=256, projected_width=width*(copies+1);
    ggml_init_params params{256*ggml_tensor_overhead()+ggml_graph_overhead_custom(256,false),nullptr,true};
    auto *ctx=ggml_init(params);
    DeepSeek4Layer layer{};
    layer.engram_wkv=ggml_new_tensor_2d(ctx,native?GGML_TYPE_MXFP8:GGML_TYPE_F32,key_width,projected_width);
    layer.engram_q=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,copies);
    layer.engram_k=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,width,copies);
    auto *h=ggml_new_tensor_3d(ctx,GGML_TYPE_F32,width,copies,tokens);
    auto *keys=ggml_new_tensor_2d(ctx,GGML_TYPE_F32,key_width,tokens);
    auto buffer=ggml_backend_alloc_ctx_tensors(ctx,backend);
    assert(buffer);
    std::vector<block_mxfp8> packed(projected_width);
    std::vector<float> decoded(projected_width*key_width);
    for(int r=0;r<projected_width;++r) {
        for(int b=0;b<8;++b) packed[r].e[b]=uint8_t(121+(r+b)%4);
        for(int c=0;c<key_width;++c) {
            const int v=(r*13+c*7)%96;
            packed[r].qs[c]=uint8_t(8+v%48) | (v>=48?0x80:0);
        }
        dequantize_row_mxfp8(&packed[r],decoded.data()+r*key_width,key_width);
    }
    ggml_backend_tensor_set(layer.engram_wkv,native?static_cast<void*>(packed.data()):static_cast<void*>(decoded.data()),0,ggml_nbytes(layer.engram_wkv));
    std::vector<float> affine(width*copies), hidden(width*copies*tokens), input(key_width*tokens);
    for(size_t i=0;i<affine.size();++i) affine[i]=float(int(i%9)-4)*.125f;
    for(size_t i=0;i<hidden.size();++i) hidden[i]=float(int(i%23)-11)*.0625f;
    for(size_t i=0;i<input.size();++i) input[i]=std::sin(float(i)*.17f)*.3f;
    // Wide native MXFP8 GEMM explicitly rounds activations to BF16. Match that
    // arithmetic in the independent F32-weight oracle; GEMV uses F32 inputs.
    if(tokens>8) for(auto &x:input) x=ggml_bf16_to_fp32(ggml_fp32_to_bf16(x));
    for(auto *tensor:{layer.engram_q,layer.engram_k}) ggml_backend_tensor_set(tensor,affine.data(),0,ggml_nbytes(tensor));
    ggml_backend_tensor_set(h,hidden.data(),0,ggml_nbytes(h));
    ggml_backend_tensor_set(keys,input.data(),0,ggml_nbytes(keys));
    auto *projection=ggml_mul_mat(ctx,layer.engram_wkv,keys);
    // Independent decoded-weight oracle: keep F32 accumulation, then impose
    // the native wide result rounding before the complete nonlinear apply.
    if (native) deepseek4_engram_projection_precision(projection, layer.engram_wkv);
    else ggml_mul_mat_set_prec(projection, GGML_PREC_F32);
    if (mode == 2 && tokens > 8) {
        projection = ggml_cast(ctx, ggml_cast(ctx, projection, GGML_TYPE_BF16), GGML_TYPE_F32);
    }
    ggml_set_output(projection);
    auto *out=deepseek4_build_engram_apply(ctx,h,keys,layer,width,copies,1e-6f,nullptr,
                                         native ? nullptr : projection);
    auto *graph=ggml_new_graph_custom(ctx,256,false);
    ggml_build_forward_expand(graph,projection);
    ggml_build_forward_expand(graph,out);
    auto allocator=ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(ggml_gallocr_alloc_graph(allocator,graph));
    assert(ggml_backend_graph_compute(backend,graph)==GGML_STATUS_SUCCESS);
    std::vector<float> result(projected_width*tokens+hidden.size());
    ggml_backend_tensor_get(projection,result.data(),0,projected_width*tokens*sizeof(float));
    ggml_backend_tensor_get(out,result.data()+projected_width*tokens,0,hidden.size()*sizeof(float));
    ggml_gallocr_free(allocator);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    return result;
}
int main() {
    std::cout << std::unitbuf;
    auto backend=ggml_backend_cuda_init(0);
    assert(backend);
    for (int tokens : {1, 8, 9, 32, 513}) {
        const auto legacy = evaluate(backend, tokens, 0);
        const auto reference = evaluate(backend, tokens, 2);
        const auto actual = evaluate(backend, tokens, 1);
        const size_t projection_size = 160 * tokens;
        for (int comparison = 0; comparison < 2; ++comparison) {
            const auto & expected = comparison ? legacy : reference;
            for (int part = 0; part < 2; ++part) {
                double error = 0, energy = 0;
                float max_error = 0, reference_peak = 0;
                const size_t begin = part ? projection_size : 0;
                const size_t end = part ? actual.size() : projection_size;
                for (size_t i = begin; i < end; ++i) {
                    assert(std::isfinite(actual[i]) && std::isfinite(expected[i]));
                    const float delta = actual[i] - expected[i];
                    error += double(delta) * delta;
                    energy += double(expected[i]) * expected[i];
                    max_error = std::max(max_error, std::abs(delta));
                    reference_peak = std::max(reference_peak, std::abs(expected[i]));
                }
                const double nmse = error / std::max(energy, 1e-20);
                std::cout << "Engram tokens=" << tokens
                          << " reference=" << (comparison ? "old-F32" : "rounded-oracle")
                          << " component=" << (part ? "apply" : "projection")
                          << " NMSE=" << nmse << " max_error=" << max_error
                          << " reference_peak=" << reference_peak << '\n';
                if (!comparison || tokens <= 8) {
                    assert(nmse < 1e-8 && max_error < 1e-3f);
                } else {
                    // BF16 rounding budget screened separately from the exact
                    // rounded oracle; never relax the complete-apply oracle.
                    assert(nmse < 1e-5);
                    assert(max_error < .01f * std::max(reference_peak, 1e-6f));
                }
            }
        }
    }
    ggml_backend_free(backend);
}
