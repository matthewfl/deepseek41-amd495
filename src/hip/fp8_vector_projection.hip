// Four adjacent source bytes per lane, eight lanes per output. No repacking.
// The three width-eight shuffles on each component correspond to reference
// width-32 offsets 16/8/4; local (p0+p2)+(p1+p3) preserves offsets 2/1.
#include <hip/hip_runtime.h>
#include "native_kernels.cuh"

namespace {
template<int Tile>
__global__ void fp8_vector(const unsigned* x, const unsigned char* xs,
                          const unsigned* w, const unsigned char* ws,
                          unsigned short* out, int n, int k) {
    const int row = blockIdx.x * 16 + threadIdx.x / 8;
    const int lane = threadIdx.x % 8;
    if (row >= n) return;
    const int token = blockIdx.y, groups = k / 32;
    float total = 0;
    for (int first = 0; first < groups; first += Tile) {
        float p[Tile][4];
        #pragma unroll
        for (int item = 0; item < Tile; ++item) {
            const int group = first + item;
            unsigned a = 0, b = 0;
            if (group < groups) {
                a = x[std::size_t(token) * (k / 4) + group * 8 + lane];
                b = w[std::size_t(row) * (k / 4) + group * 8 + lane];
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                p[item][j] = ds41::gpu::fp8((a >> (8*j)) & 255)
                           * ds41::gpu::fp8((b >> (8*j)) & 255);
        }
        #pragma unroll
        for (int offset = 4; offset; offset /= 2) {
            #pragma unroll
            for (int item = 0; item < Tile; ++item) {
                #pragma unroll
                for (int j = 0; j < 4; ++j)
                    p[item][j] += __shfl_down(p[item][j], offset, 8);
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int item = 0; item < Tile; ++item) {
                const int group = first + item;
                if (group < groups) {
                    const float dot = (p[item][0] + p[item][2]) + (p[item][1] + p[item][3]);
                    total = fmaf(dot * ds41::gpu::scale8(xs[token * groups + group]),
                                 ds41::gpu::scale8(ws[std::size_t(row / 32) * groups + group]), total);
                }
            }
        }
    }
    if (lane == 0) {
        unsigned bits = __float_as_uint(total);
        bits += 0x7fff + ((bits >> 16) & 1);
        out[std::size_t(token) * n + row] = (unsigned short)(bits >> 16);
    }
}
}

extern "C" __attribute__((visibility("default")))
int ds41_fp8_vector(const unsigned char* x, const unsigned char* xs,
                    const unsigned char* w, const unsigned char* ws,
                    unsigned short* out, int rows, int n, int k,
                    int tile, void* stream) {
    if (!x || !xs || !w || !ws || !out || rows < 1 || rows > 65535
        || n < 1 || n > 2147483632 || k < 32 || k % 32
        || std::size_t(rows)*k > 2147483647u
        || (reinterpret_cast<std::uintptr_t>(x) & 3)
        || (reinterpret_cast<std::uintptr_t>(w) & 3)) return int(hipErrorInvalidValue);
    const dim3 grid((n+15)/16, rows), block(128);
    auto s = reinterpret_cast<hipStream_t>(stream);
    #define CALL(T) fp8_vector<T><<<grid,block,0,s>>>(reinterpret_cast<const unsigned*>(x),xs,reinterpret_cast<const unsigned*>(w),ws,out,n,k)
    switch(tile) {
        case 1: CALL(1); break;
        case 2: CALL(2); break;
        case 4: CALL(4); break;
        case 8: CALL(8); break;
        default: return int(hipErrorInvalidValue);
    }
    #undef CALL
    return int(hipGetLastError());
}
