// Gufo HC4 scalar split/Sinkhorn, preserved verbatim under its MIT license.
// Provenance and original function: third_party/gufo/hc4-split.provenance.json.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>
#include "../../third_party/gufo/hc4_split_reference.hpp"
// Adapted Gufo function: preserve the measured Torch reduction association.
__device__ static void hc4_split_torch(float *out, const float *mix, const float *scale, const float *base, uint32_t sinkhorn_iters, float epsv) {
    const float pre_scale = scale[0];
    const float post_scale = scale[1];
    const float comb_scale = scale[2];
    for (int i = 0; i < 4; i++) {
        float z = mix[i] * pre_scale + base[i];
        out[i] = 1.0f / (1.0f + expf(-z)) + epsv;
    }
    for (int i = 0; i < 4; i++) {
        float z = mix[4 + i] * post_scale + base[4 + i];
        out[4 + i] = 2.0f / (1.0f + expf(-z));
    }
    float c[16];
    for (int r = 0; r < 4; r++) {
        float m = -INFINITY;
        for (int col = 0; col < 4; col++) {
            float v = mix[8 + r * 4 + col] * comb_scale + base[8 + r * 4 + col];
            c[r * 4 + col] = v;
            m = fmaxf(m, v);
        }
        for (int col = 0; col < 4; col++)
            c[r * 4 + col] = expf(c[r * 4 + col] - m);
        // Torch's 4-element softmax warp reduction: alternate-pair tree.
        float s = (c[r*4] + c[r*4+2]) + (c[r*4+1] + c[r*4+3]);
        for (int col = 0; col < 4; col++) c[r * 4 + col] = c[r * 4 + col] / s + epsv;
    }
    for (int col = 0; col < 4; col++) {
        // Strided column sum is an ascending fold, then epsilon.
        float s = ((c[col] + c[4+col]) + c[8+col]) + c[12+col];
        s += epsv;
        for (int r = 0; r < 4; r++) c[r * 4 + col] /= s;
    }
    for (uint32_t iter = 1; iter < sinkhorn_iters; iter++) {
        for (int r = 0; r < 4; r++) {
            // Contiguous Torch sum uses adjacent pairs, then epsilon.
            float s = (c[r*4] + c[r*4+1]) + (c[r*4+2] + c[r*4+3]);
            s += epsv;
            for (int col = 0; col < 4; col++) c[r * 4 + col] /= s;
        }
        for (int col = 0; col < 4; col++) {
            float s = ((c[col] + c[4+col]) + c[8+col]) + c[12+col];
            s += epsv;
            for (int r = 0; r < 4; r++) c[r * 4 + col] /= s;
        }
    }
    for (int i = 0; i < 16; i++) out[8 + i] = c[i];
}

namespace {
__global__ void split_rows(float* out, const float* mix, const float* scale,
                           const float* base, int rows, unsigned iters, float eps, bool torch_order) {
    unsigned row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < unsigned(rows)) {
        if (torch_order) hc4_split_torch(out + std::size_t(row)*24, mix + std::size_t(row)*24, scale, base, iters, eps);
        else hc4_split_one(out + std::size_t(row)*24, mix + std::size_t(row)*24, scale, base, iters, eps);
    }
}
}
extern "C" __attribute__((visibility("default")))
int ds41_hc4_split(float* out, const float* mix, const float* scale,
                   const float* base, int rows, int iters, float eps, int torch_order, void* stream) {
    if (!out || !mix || !scale || !base || rows < 1 || rows > 1048576
        || (torch_order != 0 && torch_order != 1) || iters < 1 || iters > 128 || !std::isfinite(eps) || eps <= 0)
        return int(hipErrorInvalidValue);
    split_rows<<<(rows+63)/64,64,0,reinterpret_cast<hipStream_t>(stream)>>>(
        out,mix,scale,base,rows,unsigned(iters),eps,torch_order);
    return int(hipGetLastError());
}
