#include "common.cuh"

#define DS4_HC_SINKHORN_EPS 1.0e-6f
#define DS4_HC_MAX_HC 8
#define DS4_HC_MAX_MIX (2*DS4_HC_MAX_HC + DS4_HC_MAX_HC*DS4_HC_MAX_HC)

static __device__ __forceinline__ float ds4_hc_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

static __device__ void ds4_hc_sinkhorn_split(
        const float * mix,
        const float * base,
        float         pre_scale,
        float         post_scale,
        float         comb_scale,
        int           n_hc,
        int           iters,
        float       * split) {
    for (int i = 0; i < n_hc; ++i) {
        split[i] = ds4_hc_sigmoid(mix[i] * pre_scale + base[i]) + DS4_HC_SINKHORN_EPS;
    }
    for (int i = 0; i < n_hc; ++i) {
        split[n_hc + i] = 2.0f * ds4_hc_sigmoid(mix[n_hc + i] * post_scale + base[n_hc + i]);
    }

    float c[DS4_HC_MAX_HC * DS4_HC_MAX_HC];
    for (int dst_i = 0; dst_i < n_hc; ++dst_i) {
        float row_max = -1.0e30f;
        for (int src_i = 0; src_i < n_hc; ++src_i) {
            const int idx = src_i + dst_i * n_hc;
            const float v = mix[2 * n_hc + idx] * comb_scale + base[2 * n_hc + idx];
            c[idx] = v;
            row_max = v > row_max ? v : row_max;
        }
        float row_sum = 0.0f;
        for (int src_i = 0; src_i < n_hc; ++src_i) {
            const int idx = src_i + dst_i * n_hc;
            c[idx] = expf(c[idx] - row_max);
            row_sum += c[idx];
        }
        const float inv = 1.0f / row_sum;
        for (int src_i = 0; src_i < n_hc; ++src_i) {
            c[src_i + dst_i * n_hc] = c[src_i + dst_i * n_hc] * inv + DS4_HC_SINKHORN_EPS;
        }
    }
    for (int src_i = 0; src_i < n_hc; ++src_i) {
        float sum = 0.0f;
        for (int dst_i = 0; dst_i < n_hc; ++dst_i) sum += c[src_i + dst_i * n_hc];
        const float inv = 1.0f / (sum + DS4_HC_SINKHORN_EPS);
        for (int dst_i = 0; dst_i < n_hc; ++dst_i) c[src_i + dst_i * n_hc] *= inv;
    }
    for (int iter = 1; iter < iters; ++iter) {
        for (int dst_i = 0; dst_i < n_hc; ++dst_i) {
            float sum = 0.0f;
            for (int src_i = 0; src_i < n_hc; ++src_i) sum += c[src_i + dst_i * n_hc];
            const float inv = 1.0f / (sum + DS4_HC_SINKHORN_EPS);
            for (int src_i = 0; src_i < n_hc; ++src_i) c[src_i + dst_i * n_hc] *= inv;
        }
        for (int src_i = 0; src_i < n_hc; ++src_i) {
            float sum = 0.0f;
            for (int dst_i = 0; dst_i < n_hc; ++dst_i) sum += c[src_i + dst_i * n_hc];
            const float inv = 1.0f / (sum + DS4_HC_SINKHORN_EPS);
            for (int dst_i = 0; dst_i < n_hc; ++dst_i) c[src_i + dst_i * n_hc] *= inv;
        }
    }
    for (int i = 0; i < n_hc * n_hc; ++i) {
        split[2 * n_hc + i] = c[i];
    }
}

// Fully-unrolled variant: with compile-time NHC the c[] matrix lives in
// registers. The generic version's runtime-bound loops force c[] into scratch
// (private, VRAM-backed) memory, making the serial sinkhorn ~20x slower
// (97us vs 5us measured on gfx1151).
template<int NHC>
static __device__ void ds4_hc_sinkhorn_split_t(
        const float * mix,
        const float * base,
        float         pre_scale,
        float         post_scale,
        float         comb_scale,
        int           iters,
        float       * split) {
    #pragma unroll
    for (int i = 0; i < NHC; ++i) {
        split[i] = ds4_hc_sigmoid(mix[i] * pre_scale + base[i]) + DS4_HC_SINKHORN_EPS;
    }
    #pragma unroll
    for (int i = 0; i < NHC; ++i) {
        split[NHC + i] = 2.0f * ds4_hc_sigmoid(mix[NHC + i] * post_scale + base[NHC + i]);
    }
    float c[NHC * NHC];
    #pragma unroll
    for (int dst_i = 0; dst_i < NHC; ++dst_i) {
        float row_max = -1.0e30f;
        #pragma unroll
        for (int src_i = 0; src_i < NHC; ++src_i) {
            const int idx = src_i + dst_i * NHC;
            const float v = mix[2 * NHC + idx] * comb_scale + base[2 * NHC + idx];
            c[idx] = v;
            row_max = v > row_max ? v : row_max;
        }
        float row_sum = 0.0f;
        #pragma unroll
        for (int src_i = 0; src_i < NHC; ++src_i) {
            const int idx = src_i + dst_i * NHC;
            c[idx] = expf(c[idx] - row_max);
            row_sum += c[idx];
        }
        const float inv = 1.0f / row_sum;
        #pragma unroll
        for (int src_i = 0; src_i < NHC; ++src_i) {
            c[src_i + dst_i * NHC] = c[src_i + dst_i * NHC] * inv + DS4_HC_SINKHORN_EPS;
        }
    }
    #pragma unroll
    for (int src_i = 0; src_i < NHC; ++src_i) {
        float sum = 0.0f;
        #pragma unroll
        for (int dst_i = 0; dst_i < NHC; ++dst_i) sum += c[src_i + dst_i * NHC];
        const float inv = 1.0f / (sum + DS4_HC_SINKHORN_EPS);
        #pragma unroll
        for (int dst_i = 0; dst_i < NHC; ++dst_i) c[src_i + dst_i * NHC] *= inv;
    }
    for (int iter = 1; iter < iters; ++iter) {
        #pragma unroll
        for (int dst_i = 0; dst_i < NHC; ++dst_i) {
            float sum = 0.0f;
            #pragma unroll
            for (int src_i = 0; src_i < NHC; ++src_i) sum += c[src_i + dst_i * NHC];
            const float inv = 1.0f / (sum + DS4_HC_SINKHORN_EPS);
            #pragma unroll
            for (int src_i = 0; src_i < NHC; ++src_i) c[src_i + dst_i * NHC] *= inv;
        }
        #pragma unroll
        for (int src_i = 0; src_i < NHC; ++src_i) {
            float sum = 0.0f;
            #pragma unroll
            for (int dst_i = 0; dst_i < NHC; ++dst_i) sum += c[src_i + dst_i * NHC];
            const float inv = 1.0f / (sum + DS4_HC_SINKHORN_EPS);
            #pragma unroll
            for (int dst_i = 0; dst_i < NHC; ++dst_i) c[src_i + dst_i * NHC] *= inv;
        }
    }
    #pragma unroll
    for (int i = 0; i < NHC * NHC; ++i) {
        split[2 * NHC + i] = c[i];
    }
}

template<int NHC>
static __global__ void ds4_hc_pre_kernel_t(
        const float * __restrict__ mix,
        const float * __restrict__ base,
        const float * __restrict__ hc_state,
        float       * __restrict__ dst,
        int   n_embd,
        int   iters,
        float pre_scale,
        float post_scale,
        float comb_scale,
        size_t mix_stride,
        size_t hc_stride,
        size_t dst_stride) {
    const int token = (int) blockIdx.y;
    mix     += (size_t) token * mix_stride;
    hc_state += (size_t) token * hc_stride;
    dst     += (size_t) token * dst_stride;

    __shared__ float split[DS4_HC_MAX_MIX];
    __shared__ float s_mix[DS4_HC_MAX_MIX];
    __shared__ float s_base[DS4_HC_MAX_MIX];
    constexpr int mix_dim = 2 * NHC + NHC * NHC;
    const int tid = threadIdx.x;

    if (tid < mix_dim) {
        s_mix[tid]  = mix[tid];
        s_base[tid] = base[tid];
    }
    __syncthreads();

    if (tid == 0) {
        ds4_hc_sinkhorn_split_t<NHC>(s_mix, s_base, pre_scale, post_scale, comb_scale, iters, split);
        if (blockIdx.x == 0) {
            #pragma unroll
            for (int i = 0; i < mix_dim; ++i) {
                dst[n_embd + i] = split[i];
            }
        }
    }
    __syncthreads();

    const int d = (int) blockIdx.x * blockDim.x + tid;
    if (d < n_embd) {
        float acc = 0.0f;
        #pragma unroll
        for (int h = 0; h < NHC; ++h) {
            acc += split[h] * hc_state[(size_t) h * n_embd + d];
        }
        dst[d] = acc;
    }
}

// Large prefill batches already expose thousands of token blocks, so they do
// not need every embedding tile to recompute the same serial Sinkhorn. Split
// it into one deterministic solve per token followed by the parallel mixing
// pass. The small-token path keeps the fused kernel above to avoid an extra
// launch during decode and speculative verification.
template<int NHC>
static __global__ void ds4_hc_pre_split_kernel_t(
        const float * __restrict__ mix,
        const float * __restrict__ base,
        float       * __restrict__ dst,
        int   n_embd,
        int   iters,
        float pre_scale,
        float post_scale,
        float comb_scale,
        size_t mix_stride,
        size_t dst_stride) {
    const int token = (int) blockIdx.x;
    mix += (size_t) token * mix_stride;
    dst += (size_t) token * dst_stride;

    __shared__ float split[DS4_HC_MAX_MIX];
    __shared__ float s_mix[DS4_HC_MAX_MIX];
    __shared__ float s_base[DS4_HC_MAX_MIX];
    constexpr int mix_dim = 2 * NHC + NHC * NHC;
    const int tid = (int) threadIdx.x;

    if (tid < mix_dim) {
        s_mix[tid] = mix[tid];
        s_base[tid] = base[tid];
    }
    __syncthreads();

    if (tid == 0) {
        ds4_hc_sinkhorn_split_t<NHC>(
            s_mix, s_base, pre_scale, post_scale, comb_scale, iters, split);
#pragma unroll
        for (int i = 0; i < mix_dim; ++i) {
            dst[n_embd + i] = split[i];
        }
    }
}


static __global__ void ds4_hc_post_vec4_kernel(
        const float * residual, const float * block_out, const float * split,
        float * dst, int n_embd, size_t residual_stride,
        size_t block_out_stride, size_t split_stride, size_t dst_stride) {
    const int token=blockIdx.y,d=blockIdx.x*blockDim.x+threadIdx.x;
    if(d>=n_embd)return;
    residual+=(size_t)token*residual_stride;block_out+=(size_t)token*block_out_stride;
    split+=(size_t)token*split_stride;dst+=(size_t)token*dst_stride;
    float old[4];
#pragma unroll
    for(int src=0;src<4;++src)old[src]=residual[(size_t)src*n_embd+d];
    const float value=block_out[d];
#pragma unroll
    for(int h=0;h<4;++h){
        float acc=__fmul_rn(value,split[4+h]);
#pragma unroll
        for(int src=0;src<4;++src)acc=__fmaf_rn(split[8+h+src*4],old[src],acc);
        dst[(size_t)h*n_embd+d]=acc;
    }
}

static __global__ void ds4_hc_collapse_kernel(
        const float * __restrict__ hc, const float * __restrict__ pre, float * __restrict__ dst,
        int n_embd, int n_hc, int n_tokens, size_t hc_stride, size_t pre_stride, size_t dst_stride) {
#pragma clang fp contract(off)
    const int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= n_embd) return;
    // grid.y is capped at 65535: a longer batch strides over its tokens.
    for (int t = blockIdx.y; t < n_tokens; t += gridDim.y) {
        const float * h = hc + (size_t) t * hc_stride + d;
        const float * p = pre + (size_t) t * pre_stride;
        if (n_hc == 4) {
            const float v0 = __fmul_rn(h[0], p[0]);
            const float v1 = __fmul_rn(h[(size_t) n_embd], p[1]);
            const float v2 = __fmul_rn(h[2 * (size_t) n_embd], p[2]);
            const float v3 = __fmul_rn(h[3 * (size_t) n_embd], p[3]);
            dst[(size_t) t * dst_stride + d] = (v0 + v2) + (v1 + v3);
            continue;
        }
        float v[32];
#pragma unroll
        for (int l = 0; l < 32; ++l) v[l] = l < n_hc ? __fmul_rn(h[(size_t) l * n_embd], p[l]) : 0.0f;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float n[32];
#pragma unroll
            for (int l = 0; l < 32; ++l) n[l] = v[l] + v[l ^ off];
#pragma unroll
            for (int l = 0; l < 32; ++l) v[l] = n[l];
        }
        dst[(size_t) t * dst_stride + d] = v[0];
    }
}

template <int block_size, bool do_multiply = false, bool do_add = false, bool do_q8 = false>
static __global__ void rms_norm_f32(const float * x,
                                    float *       dst,
                                    const int     ncols,
                                    const int64_t stride_row,
                                    const int64_t stride_channel,
                                    const int64_t stride_sample,
                                    const float   eps,
                                    const float * mul                  = nullptr,
                                    const int64_t mul_stride_row       = 0,
                                    const int64_t mul_stride_channel   = 0,
                                    const int64_t mul_stride_sample    = 0,
                                    const uint3   mul_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   mul_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   mul_nsamples_packed  = make_uint3(0, 0, 0),
                                    const float * add                  = nullptr,
                                    const int64_t add_stride_row       = 0,
                                    const int64_t add_stride_channel   = 0,
                                    const int64_t add_stride_sample    = 0,
                                    const uint3   add_ncols_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nrows_packed     = make_uint3(0, 0, 0),
                                    const uint3   add_nchannels_packed = make_uint3(0, 0, 0),
                                    const uint3   add_nsamples_packed  = make_uint3(0, 0, 0),
                                    block_q8_1 *  q8                   = nullptr,
                                    const int     ncols_q8             = 0) {
    const int nrows     = gridDim.x;
    const int nchannels = gridDim.y;

    const int row       = blockIdx.x;
    const int channel   = blockIdx.y;
    const int sample    = blockIdx.z;
    const int tid       = threadIdx.x;

    static_assert(!do_add || do_multiply, "fusing add is not supported without multiplying");

    x   += sample*stride_sample + channel*stride_channel + row*stride_row;
    dst += ((sample*nchannels + channel)*nrows + row)*ncols;

    if constexpr (do_multiply) {
        const uint32_t mul_row     = fastmodulo(row, mul_nrows_packed);
        const uint32_t mul_channel = fastmodulo(channel, mul_nchannels_packed);
        const uint32_t mul_sample  = fastmodulo(sample, mul_nsamples_packed);
        mul += mul_sample * mul_stride_sample + mul_channel * mul_stride_channel + mul_row * mul_stride_row;
    }

    if constexpr (do_add) {
        const int add_row     = fastmodulo(row, add_nrows_packed);
        const int add_channel = fastmodulo(channel, add_nchannels_packed);
        const int add_sample  = fastmodulo(sample, add_nsamples_packed);
        add += add_sample * add_stride_sample + add_channel * add_stride_channel + add_row * add_stride_row;
    }

    float tmp = 0.0f; // partial sum for thread in warp

    for (int col = tid; col < ncols; col += block_size) {
        const float xi = x[col];
        tmp += xi * xi;
    }

    // sum up partial sums
    extern __shared__ float s_sum[];
    tmp = block_reduce<block_reduce_method::SUM, block_size>(tmp, s_sum);

    const float mean = tmp / ncols;
    const float scale = rsqrtf(mean + eps);

    if constexpr (do_q8) {
        // The output's q8_1 form as quantize_q8_1 writes it for MMVQ (rows
        // padded with zero blocks to ncols_q8): a warp holds one 32-wide
        // block, reduced in the same butterfly order.
        static_assert(do_multiply && !do_add, "q8 output is fused with rms_norm * w only");
        block_q8_1 * yrow = q8 + (int64_t) ((sample*nchannels + channel)*nrows + row) * (ncols_q8 / QK8_1);
        for (int col = tid; col < ncols_q8; col += block_size) {
            float v = 0.0f;
            if (col < ncols) {
                const int mul_col = fastmodulo(col, mul_ncols_packed);
                v                 = scale * x[col] * mul[mul_col];
                dst[col]          = v;
            }
            float amax = fabsf(v);
            float sum  = v;
            amax = warp_reduce_max<QK8_1>(amax);
            sum  = warp_reduce_sum<QK8_1>(sum);
            const float  d = amax / 127.0f;
            const int8_t q = amax == 0.0f ? 0 : roundf(v / d);
            yrow[col / QK8_1].qs[col % QK8_1] = q;
            if (col % QK8_1 == 0) {
                yrow[col / QK8_1].ds = make_half2(d, sum);
            }
        }
        return;
    }
    for (int col = tid; col < ncols; col += block_size) {
        if constexpr (do_multiply && do_add) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            const int add_col = fastmodulo(col, add_ncols_packed);
            dst[col]          = scale * x[col] * mul[mul_col] + add[add_col];
        } else if constexpr (do_multiply) {
            const int mul_col = fastmodulo(col, mul_ncols_packed);
            dst[col]          = scale * x[col] * mul[mul_col];
        } else {
            dst[col] = scale * x[col];
        }
    }
}
