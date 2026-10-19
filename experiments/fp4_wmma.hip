// Experimental packed E2M1/FP8 projection using rocWMMA. No serving dispatch.
#include <hip/hip_runtime.h>
#include <rocwmma/rocwmma.hpp>
#include "native_kernels.cuh"

namespace {
template<bool Packed, bool Repacked>
__global__ void project(const unsigned char *x, const unsigned char *xs,
                        const unsigned char *w, const unsigned char *ws,
                        unsigned short *out, int n, int k) {
    using B = rocwmma::bfloat16_t;
    __shared__ B a[256], b[16];
    __shared__ float c[256];
    const int lane = threadIdx.x;
    const int base = blockIdx.x * 16;
    const int token = blockIdx.y;
    float total = 0;
    constexpr float values[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int group = 0; group < k / 32; ++group) {
        rocwmma::fragment<rocwmma::matrix_a,16,16,16,B,rocwmma::row_major> fa;
        rocwmma::fragment<rocwmma::matrix_b,16,16,16,B,rocwmma::col_major> fb;
        rocwmma::fragment<rocwmma::accumulator,16,16,16,float> fc;
        rocwmma::fill_fragment(fc, 0.0f);
        for (int half = 0; half < 2; ++half) {
            if constexpr (Packed) {
                const int row = base + lane / 2;
                const int offset = group * 16 + half * 8 + (lane % 2) * 4;
                const auto *source = Repacked
                    ? w + (std::size_t(blockIdx.x)*(k/32)+group)*256 + half*128 + lane*4
                    : w + std::size_t(row)*(k/2)+offset;
                unsigned packed = *reinterpret_cast<const unsigned*>(source);
                auto *target = reinterpret_cast<unsigned*>(a) + (lane/2)*8+(lane%2)*4;
                #pragma unroll
                for (int pair = 0; pair < 4; ++pair) {
                    unsigned output = 0;
                    #pragma unroll
                    for (int element = 0; element < 2; ++element) {
                        const unsigned code = (packed >> (8*pair+4*element)) & 15;
                        const unsigned magnitude = code & 7;
                        const unsigned bf16 = (magnitude < 2 ? magnitude*0x3f00u : (magnitude+252u)*64u) | ((code&8u)<<12);
                        output |= bf16 << (16*element);
                    }
                    target[pair] = output;
                }
            } else {
                for (int index = lane; index < 256; index += 32) {
                    const int row = base + index / 16;
                    const int col = group * 32 + half * 16 + index % 16;
                    unsigned code = (unsigned(w[std::size_t(row)*(k/2)+col/2]) >> (4*(col&1))) & 15;
                    a[index] = B((code&8) ? -values[code&7] : values[code&7]);
                }
            }
            if (lane < 16)
                b[lane] = B(ds41::gpu::fp8(x[std::size_t(token)*k+group*32+half*16+lane]));
            __syncthreads();
            rocwmma::load_matrix_sync(fa, a, 16);
            // Zero column stride broadcasts the same input vector to all columns.
            rocwmma::load_matrix_sync(fb, b, 0);
            rocwmma::mma_sync(fc, fa, fb, fc);
            __syncthreads();
        }
        rocwmma::store_matrix_sync(c, fc, 16, rocwmma::mem_row_major);
        __syncthreads();
        if (lane < 16)
            total = fmaf(c[lane*16] * ds41::gpu::scale8(xs[token*(k/32)+group]),
                         ds41::gpu::scale8(ws[(base+lane)*(k/32)+group]), total);
        __syncthreads();
    }
    if (lane < 16) {
        unsigned bits = __float_as_uint(total);
        bits += 0x7fff + ((bits>>16)&1);
        out[token*n+base+lane] = (unsigned short)(bits>>16);
    }
}
}
extern "C" __attribute__((visibility("default")))
int ds41_fp4_wmma(const unsigned char *x, const unsigned char *xs,
                  const unsigned char *w, const unsigned char *ws,
                  unsigned short *out, int rows, int n, int k, void *stream) {
    if (!x || !xs || !w || !ws || !out || rows < 1 || rows > 65535 || n < 16 || n%16 || k < 32 || k%32)
        return (int)hipErrorInvalidValue;
    hipLaunchKernelGGL((project<false, false>), dim3(n/16, rows), dim3(32), 0,
                      reinterpret_cast<hipStream_t>(stream), x,xs,w,ws,out,n,k);
    return (int)hipGetLastError();
}

extern "C" __attribute__((visibility("default")))
int ds41_fp4_wmma_packed(const unsigned char *x, const unsigned char *xs,
                         const unsigned char *w, const unsigned char *ws,
                         unsigned short *out, int rows, int n, int k, void *stream) {
    if (!x || !xs || !w || !ws || !out || rows < 1 || rows > 65535 || n < 16 || n%16 || k < 32 || k%32)
        return (int)hipErrorInvalidValue;
    hipLaunchKernelGGL((project<true, false>), dim3(n/16, rows), dim3(32), 0,
                      reinterpret_cast<hipStream_t>(stream), x,xs,w,ws,out,n,k);
    return (int)hipGetLastError();
}

extern "C" __attribute__((visibility("default")))
int ds41_fp4_wmma_repacked(const unsigned char *x, const unsigned char *xs,
                           const unsigned char *w, const unsigned char *ws,
                           unsigned short *out, int rows, int n, int k, void *stream) {
    if (!x || !xs || !w || !ws || !out || rows < 1 || rows > 65535 || n < 16 || n%16 || k < 32 || k%32)
        return (int)hipErrorInvalidValue;
    hipLaunchKernelGGL((project<true, true>), dim3(n/16, rows), dim3(32), 0,
                      reinterpret_cast<hipStream_t>(stream), x,xs,w,ws,out,n,k);
    return (int)hipGetLastError();
}
