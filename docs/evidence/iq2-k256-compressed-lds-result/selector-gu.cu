#include "mmb.cuh"
#include "qwen4exp-common.cuh"
#include "unary.cuh"
#include "convert.cuh"
#include <unordered_map>
#include "mmid.cuh"
#include <vector>
#include <unordered_set>

#if defined(__gfx1151__) || !defined(__HIP_DEVICE_COMPILE__)

namespace {

typedef short v16s __attribute__((ext_vector_type(16)));
typedef float v8f  __attribute__((ext_vector_type(8)));
constexpr int MMB_BK = 64, MMB_NT = 256, MMB_LDS_STRIDE = MMB_BK + 8;

__constant__ int8_t mmb_kv_iq4nl[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
__device__ __forceinline__ float mmb_h2f(uint16_t h) { return (float) __builtin_bit_cast(_Float16, h); }

__global__ void mmb_cvt_f32_bf16(const float * __restrict__ x, uint16_t * __restrict__ y, const size_t n) {
    size_t i = ((size_t)blockIdx.x * blockDim.x + threadIdx.x) * 8;
    if (i + 8 <= n) {
        const float4 a = *(const float4 *)(x + i), b = *(const float4 *)(x + i + 4);
        uint4 o; o.x = q4x_pack2(a.x, a.y); o.y = q4x_pack2(a.z, a.w); o.z = q4x_pack2(b.x, b.y); o.w = q4x_pack2(b.z, b.w);
        *(uint4 *)(y + i) = o;
    } else {
        for (; i < n; ++i) y[i] = q4x_f2bf(x[i]);
    }
}

}
#include "mmb-quant.cuh"
#include "mmb-q8f16.cuh"
#include "mmb-w8a8.cuh"
#include "mmb-small-m.cuh"
namespace {

// dequantize one weight row's two consecutive IQ4_NL blocks (36 bytes) into 64 bf16 in LDS.
// LUT held in registers as (kv + 128) bytes and applied with v_perm_b32 (4 nibbles per op pair) instead of a per-lane
// indexed constant array (which lowers to one scalar-byte memory load per element). The value kv*d is produced as
// fma(kv+128, d, -128*d): -128*d is exact, so the single rounding equals RN(kv*d) -> bitwise the same BF16 as before.
__device__ __forceinline__ void mmb_dq_row36(const uint4 w0, const uint4 w1, const uint32_t w2, uint32_t * arow) {
    const uint32_t ws[9] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w, w2};
    const float d0 = mmb_h2f((uint16_t)(ws[0] & 0xffff)), d1 = mmb_h2f((uint16_t)(ws[4] >> 16));
    const uint32_t q0[4] = { (ws[0] >> 16) | (ws[1] << 16), (ws[1] >> 16) | (ws[2] << 16), (ws[2] >> 16) | (ws[3] << 16), (ws[3] >> 16) | (ws[4] << 16) };
    const uint32_t q1[4] = { ws[5], ws[6], ws[7], ws[8] };
    // kv + 128 = {1,24,45,63,79,93,106,118,129,141,153,166,181,197,217,241} packed little-endian, 4 per dword
    const uint32_t L0 = 0x3f2d1801u, L1 = 0x766a5d4fu, L2 = 0xa6998d81u, L3 = 0xf1d9c5b5u;
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float d = blk ? d1 : d0; const float md = -128.0f * d; const uint32_t * q = blk ? q1 : q0; uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const uint32_t v = q[w];
            const uint32_t nib[2] = { v & 0x0F0F0F0Fu, (v >> 4) & 0x0F0F0F0Fu };
            float x[2][4];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const uint32_t n = nib[h];
                const uint32_t sel = n & 0x07070707u;
                const uint32_t pA = __builtin_amdgcn_perm(L1, L0, sel);   // entries 0..7
                const uint32_t pB = __builtin_amdgcn_perm(L3, L2, sel);   // entries 8..15
                const uint32_t m  = ((n >> 3) & 0x01010101u) * 0xFFu;      // 0xFF where the nibble >= 8
                const uint32_t u  = (pA & ~m) | (pB & m);
                x[h][0] = fmaf((float)(u & 0xFFu), d, md);
                x[h][1] = fmaf((float)((u >> 8) & 0xFFu), d, md);
                x[h][2] = fmaf((float)((u >> 16) & 0xFFu), d, md);
                x[h][3] = fmaf((float)(u >> 24), d, md);
            }
            out[2*w] = q4x_pack2(x[0][0], x[0][1]); out[2*w + 1] = q4x_pack2(x[0][2], x[0][3]);
            out[8 + 2*w] = q4x_pack2(x[1][0], x[1][1]); out[8 + 2*w + 1] = q4x_pack2(x[1][2], x[1][3]);
        }
    }
}

// dequantize one weight row's two consecutive Q8_0 blocks (68 bytes: d0 qs0[32] d1 qs1[32]) into 64 bf16 in LDS
__device__ __forceinline__ void mmb_dq_row68(const uint4 w0, const uint4 w1, const uint4 w2, const uint4 w3, const uint32_t w4, uint32_t * arow) {
    const uint32_t ws[17] = {w0.x,w0.y,w0.z,w0.w, w1.x,w1.y,w1.z,w1.w, w2.x,w2.y,w2.z,w2.w, w3.x,w3.y,w3.z,w3.w, w4};
    const float d0 = mmb_h2f((uint16_t)(ws[0] & 0xffff)), d1 = mmb_h2f((uint16_t)(ws[8] >> 16));
#pragma unroll
    for (int blk = 0; blk < 2; ++blk) {
        const float d = blk ? d1 : d0; uint32_t * out = arow + blk * 16;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const uint32_t v = blk ? ws[9 + w] : ((ws[w] >> 16) | (ws[w + 1] << 16));
            const float e0 = d * (float)(int8_t)(v      ), e1 = d * (float)(int8_t)(v >>  8);
            const float e2 = d * (float)(int8_t)(v >> 16), e3 = d * (float)(int8_t)(v >> 24);
            out[2*w] = q4x_pack2(e0, e1); out[2*w + 1] = q4x_pack2(e2, e3);
        }
    }
}

template <bool DH_F16 = false, typename DRowFn>
__device__ __forceinline__ void mmb_store_tile(const v8f & acc, float * __restrict__ stg, float * __restrict__ D, uint16_t * __restrict__ Dh,
        const bool store_f32, const int M, DRowFn drow, const int n_base, const int m_base, const int lane) {
    const int cm = lane & 15, cn = lane >> 4;
#pragma unroll
    for (int e = 0; e < 8; ++e) { stg[(2 * e + cn) * 16 + cm] = acc[e]; }
    __syncthreads();
    const int n = lane >> 1, half = lane & 1;
    const int dr = drow(n_base + n);
    if (dr >= 0) {
        const float4 v0 = *(const float4 *)(stg + n * 16 + half * 8), v1 = *(const float4 *)(stg + n * 16 + half * 8 + 4);
        const size_t base = (size_t)dr * M + m_base + half * 8;
        const bool full = m_base + 16 <= M;
        if (store_f32) {
            if (full && (M & 3) == 0) { *(float4 *)(D + base) = v0; *(float4 *)(D + base + 4) = v1; }
            else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                   for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) D[base + k] = vv[k]; } }
        }
        if (Dh) {
            // DH_F16: the half copy is F16 (saturating, as the Q8F16 activations) instead of bf16.
            auto pk = [](const float a, const float b) -> uint32_t {
                if constexpr (DH_F16) return (uint32_t) __builtin_bit_cast(uint16_t, mq_f2h_sat(a)) | ((uint32_t) __builtin_bit_cast(uint16_t, mq_f2h_sat(b)) << 16);
                else return q4x_pack2(a, b);
            };
            if (full && (M & 7) == 0) { *(uint4 *)(Dh + base) = make_uint4(pk(v0.x, v0.y), pk(v0.z, v0.w), pk(v1.x, v1.y), pk(v1.z, v1.w)); }
            else { const float vv[8] = {v0.x, v0.y, v0.z, v0.w, v1.x, v1.y, v1.z, v1.w};
#pragma unroll
                   for (int k = 0; k < 8; ++k) { if (m_base + half * 8 + k < M) Dh[base + k] = (uint16_t) (pk(vv[k], 0.0f) & 0xffffu); } }
        }
    }
    __syncthreads();
}
// Canonical native E2M1 payload and separate per-32 E8M0 scales. Decode
// directly into the existing WMMA LDS tile; no expanded/repacked weight owner.
// Canonical eight-value native FP4 packet: keep the BF16 boundary shared by
// raw-packet register prefetch. Keep the existing direct loader source intact:
// extracting its decoder changes unrelated SMALL/down compiler schedules.
__device__ __forceinline__ uint4 mmb_decode_native_fp4_packet(uint32_t packet, unsigned exponent) {
    constexpr float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    const float scale=__uint_as_float(exponent==255?0x7fc00000u:exponent?exponent<<23:0x00400000u);
    uint32_t pairs[4];
#pragma unroll
    for(int j=0;j<4;++j) {
        const unsigned a=(packet>>(8*j))&15,b=(packet>>(8*j+4))&15;
        const float x=scale*((a&8)?-levels[a&7]:levels[a&7]);
        const float y=scale*((b&8)?-levels[b&7]:levels[b&7]);
        pairs[j]=uint32_t(q4x_f2bf(x))|(uint32_t(q4x_f2bf(y))<<16);
    }
    return make_uint4(pairs[0],pairs[1],pairs[2],pairs[3]);
}

template <int BM>
__device__ __forceinline__ void mmb_load_native_fp4_tile(
        const uint8_t *weights, const uint8_t *scales, int rows, int ks,
        int K, uint16_t *tile) {
    // Qualified native DS41 dimensions/full M tiles. Preserve the scalar
    // decoder for other shapes or noncanonical pointer alignment.
    if ((K == 5120 || K == 2304) && rows >= BM &&
            (reinterpret_cast<uintptr_t>(weights) & 3u) == 0 &&
            (reinterpret_cast<uintptr_t>(tile) & 15u) == 0 && MMB_LDS_STRIDE % 8 == 0) {
        constexpr float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
        for (int row = threadIdx.x / 8; row < BM; row += blockDim.x / 8) {
            const int column = (threadIdx.x % 8) * 8;
            uint4 result = make_uint4(0, 0, 0, 0);
            if (row < rows) {
                const int k = ks * MMB_BK + column;
                const uint32_t packet = *reinterpret_cast<const uint32_t *>(weights + size_t(row) * (K / 2) + k / 2);
                const unsigned exponent = scales[size_t(row) * (K / 32) + k / 32];
                const float scale = __uint_as_float(exponent == 255 ? 0x7fc00000u : exponent ? exponent << 23 : 0x00400000u);
                uint32_t pairs[4];
    #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const unsigned a = (packet >> (8*j)) & 15, b = (packet >> (8*j+4)) & 15;
                    const float x = scale * ((a & 8) ? -levels[a & 7] : levels[a & 7]);
                    const float y = scale * ((b & 8) ? -levels[b & 7] : levels[b & 7]);
                    pairs[j] = uint32_t(q4x_f2bf(x)) | (uint32_t(q4x_f2bf(y)) << 16);
                }
                result = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);
            }
            *reinterpret_cast<uint4 *>(tile + row * MMB_LDS_STRIDE + column) = result;
        }
        return;
    }
    constexpr float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    for (int row = threadIdx.x / 8; row < BM; row += blockDim.x / 8) {
        for (int column = threadIdx.x % 8; column < MMB_BK; column += 8) {
            float value = 0;
            if (row < rows) {
                const int k = ks * MMB_BK + column;
                const unsigned code = (weights[size_t(row) * (K / 2) + k / 2] >> (4 * (k & 1))) & 15;
                const unsigned exponent = scales[size_t(row) * (K / 32) + k / 32];
                const float scale = __uint_as_float(exponent == 255 ? 0x7fc00000u : exponent ? exponent << 23 : 0x00400000u);
                value = scale * ((code & 8) ? -levels[code & 7] : levels[code & 7]);
            }
            tile[row * MMB_LDS_STRIDE + column] = q4x_f2bf(value);
        }
    }
}

template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DH_F16 = false, bool LOW_RESIDUAL = false, typename XRowFn, typename DRowFn>
__device__ __forceinline__ void mmb_tile_gemm(const uint8_t * __restrict__ Wbase, const size_t wrow_bytes, const int a_rows,
        const uint16_t * __restrict__ Xh, const int K, XRowFn xrow, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, DRowFn drow, const int m0,
        const int n_cols, uint16_t * As, uint16_t * Bs,
        const uint8_t *native_scales = nullptr, const uint16_t *Xlo = nullptr, uint16_t *BsLo = nullptr) {
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int A_ITEMS = (BM + MMB_NT - 1) / MMB_NT;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % WAVES_M, wn = wave / WAVES_M;
    uint4 a0[A_ITEMS], a1[A_ITEMS], a3[A_ITEMS], a4[A_ITEMS], a5[A_ITEMS], a6[A_ITEMS], a7[A_ITEMS], a8[A_ITEMS]; uint32_t a2[A_ITEMS];
    uint4 bst[B_ITEMS], bst_lo[B_ITEMS];
    int brow[B_ITEMS];
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; brow[i] = xrow(c >> 3); }

    int weight_ks = 0;
// Keep the existing WMMA pipeline; these guarded experiments move packed
    // weight reads into its register-prefetch stage without an expanded shadow.
#if defined(DS41_MMB_Q2_PREFETCH)
    constexpr int Q2_ROWS = (BM + MMB_NT / 8 - 1) / (MMB_NT / 8);
    // Keep packets as SSA values: conditional array writes otherwise create
    // addressable private storage in the gfx1151 compiler.
    using q2_packet = uint32_t __attribute__((ext_vector_type(Q2_ROWS)));
    q2_packet q2_q{}, q2_dm{}, q2_scales{};
#endif
#if defined(DS41_MMB_IQ2_PREFETCH)
    constexpr int IQ2_ROWS = (BM + MMB_NT / 8 - 1) / (MMB_NT / 8);
    uint2 iq2_q[IQ2_ROWS]; half iq2_d[IQ2_ROWS];
#endif
    // Q5_1 with 2*BM == MMB_NT: two threads per row, one 32-element block each (was BM of 256 threads decoding both).
    constexpr bool Q51_SPLIT = WTYPE == 32 + GGML_TYPE_Q5_1 && 2 * BM == MMB_NT;
    auto load_regs = [&](const int ks) {
        weight_ks = ks;
#if defined(DS41_MMB_Q2_PREFETCH)
        if constexpr (WTYPE == 32 + GGML_TYPE_Q2_K) {
#pragma unroll
            for (int i = 0; i < Q2_ROWS; ++i) {
                const int row = tid / 8 + i * (MMB_NT / 8);
                uint32_t next_q = 0, next_dm = 0, next_scales = 0;
                if (row < BM && row < a_rows) {
                    const auto * block = (const block_q2_K *)(Wbase + (size_t)row * wrow_bytes) + ks / 4;
                    const int n = (ks & 3) / 2, l = (tid & 7) * 4;
                    next_q = *(const uint32_t *)(block->qs + 32 * n + l);
                    const int is = 8 * n + l / 16 + 4 * (ks & 1);
                    next_scales = uint32_t(block->scales[is]) | uint32_t(block->scales[is + 2]) << 8;
                    next_dm = __builtin_bit_cast(uint32_t, block->dm);
                }
                q2_q[i] = next_q;
                q2_dm[i] = next_dm;
                q2_scales[i] = next_scales;
            }
        }
#endif
#if defined(DS41_MMB_IQ2_PREFETCH)
        if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS) {
#pragma unroll
            for (int i = 0; i < IQ2_ROWS; ++i) {
                const int row = tid / 8 + i * (MMB_NT / 8);
                if (row < BM && row < a_rows) {
                    const auto * block = (const block_iq2_xxs *)(Wbase + (size_t)row * wrow_bytes) + ks / 4;
                    const int ib = (ks & 3) * 2 + (tid & 1);
                    const uint16_t * q = block->qs + 4 * ib;
                    iq2_q[i] = make_uint2(uint32_t(q[0]) | uint32_t(q[1]) << 16, uint32_t(q[2]) | uint32_t(q[3]) << 16);
                    iq2_d[i] = block->d;
                } else { iq2_q[i] = make_uint2(0,0); iq2_d[i] = half(0); }
            }
        }
#endif
        if constexpr (Q51_SPLIT) {
            const int row = tid >> 1;
            if (row < a_rows) {
                const uint2 * p = (const uint2 *)(Wbase + (size_t)row * wrow_bytes + (size_t)ks * 48 + (tid & 1) * 24);
                const uint2 w0 = p[0], w1 = p[1], w2 = p[2];
                a0[0] = make_uint4(w0.x, w0.y, w1.x, w1.y); a2[0] = w2.x; a3[0].x = w2.y;
            } else { a0[0] = make_uint4(0,0,0,0); a2[0] = 0; a3[0].x = 0; }
        } else
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = tid + i * MMB_NT;
            if (row < BM && row < a_rows) {
                if constexpr (WTYPE == 0) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 36;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a2[i] = *(const uint32_t *)(p + 32); }
                else if constexpr (WTYPE == 1) { const uint8_t * p = Wbase + (size_t)row * wrow_bytes + (size_t)ks * 68;
                    a0[i] = *(const uint4 *)(p); a1[i] = *(const uint4 *)(p + 16); a3[i] = *(const uint4 *)(p + 32); a4[i] = *(const uint4 *)(p + 48); a2[i] = *(const uint32_t *)(p + 64); }
                else if constexpr (WTYPE == 32 + GGML_TYPE_Q5_1) {
                    const uint4 * p = (const uint4 *)(Wbase + (size_t)row * wrow_bytes + (size_t)ks * 48);
                    a0[i] = p[0]; a1[i] = p[1]; a3[i] = p[2];
                }
                else if constexpr (WTYPE == 2) { const uint4 * p = (const uint4 *)(Wbase + (size_t)row * wrow_bytes + (size_t)ks * 128);
                    a0[i] = p[0]; a1[i] = p[1]; a3[i] = p[2]; a4[i] = p[3]; a5[i] = p[4]; a6[i] = p[5]; a7[i] = p[6]; a8[i] = p[7]; }
            } else { a0[i] = make_uint4(0,0,0,0); a1[i] = make_uint4(0,0,0,0); a3[i] = make_uint4(0,0,0,0); a4[i] = make_uint4(0,0,0,0); a5[i] = a6[i] = a7[i] = a8[i] = make_uint4(0,0,0,0); a2[i] = 0; }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Xh + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0);
            if constexpr (LOW_RESIDUAL) bst_lo[i] = (brow[i] >= 0) ? *(const uint4 *)(Xlo + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0);
        }
    };
    auto store_lds = [&]() {
#if defined(DS41_MMB_Q2_PREFETCH)
        if constexpr (WTYPE == 32 + GGML_TYPE_Q2_K) {
#pragma unroll
            for (int i = 0; i < Q2_ROWS; ++i) {
                const int row = tid / 8 + i * (MMB_NT / 8);
                if (row < BM) {
                    // Materialize the vector component before bitcast: a direct
                    // component-lvalue bitcast can incorrectly reuse lane zero.
                    const uint32_t dm_bits = q2_dm[i];
                    const half2 dm = __builtin_bit_cast(half2, dm_bits);
                    const float dall = __low2half(dm), dmin = __high2half(dm);
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const uint8_t q = q2_q[i] >> (8 * j);
#pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const uint8_t scale = q2_scales[i] >> (8 * h);
                            const int shift = 4 * (weight_ks & 1) + 2 * h;
                            As[row * MMB_LDS_STRIDE + (tid & 7) * 4 + j + 32 * h] = q4x_f2bf(dall * (scale & 0xF) * ((q >> shift) & 3) - dmin * (scale >> 4));
                        }
                    }
                }
            }
        } else
#endif
#if defined(DS41_MMB_IQ2_PREFETCH)
        if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS) {
#pragma unroll
            for (int i = 0; i < IQ2_ROWS; ++i) {
                const int row = tid / 8 + i * (MMB_NT / 8);
                if (row < BM) {
                    const int il = (tid & 7) >> 1;
                    const uint8_t * grid = (const uint8_t *)(iq2xxs_grid + ((iq2_q[i].x >> (8 * il)) & 255));
                    const uint32_t aux32 = iq2_q[i].y;
                    // Same scalar expression/order as dequantize_iq2_xxs<float>.
                    const float d = float(iq2_d[i]) * (0.5f + (aux32 >> 28)) * 0.25f;
                    const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * il)) & 127];
#pragma unroll
                    for (int j = 0; j < 8; ++j) As[row * MMB_LDS_STRIDE + (tid & 1) * 32 + il * 8 + j] = q4x_f2bf(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
                }
            }
        } else
#endif
        if constexpr (WTYPE == -4) mmb_load_native_fp4_tile<BM>(Wbase, native_scales, a_rows, weight_ks, K, As);
        else if constexpr (WTYPE >= 32 && WTYPE != 32 + GGML_TYPE_Q5_1) mmb_load_quant_tile<WTYPE, BM, MMB_LDS_STRIDE>(Wbase, wrow_bytes, a_rows, weight_ks, As);
        if constexpr (Q51_SPLIT) {
            const uint32_t w[6] = {a0[0].x, a0[0].y, a0[0].z, a0[0].w, a2[0], a3[0].x};
            mmb_dq_q51_one(w, (uint32_t *)(As + (tid >> 1) * MMB_LDS_STRIDE) + 16 * (tid & 1));
        } else
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) { const int row = tid + i * MMB_NT; if (row < BM) {
            if constexpr (WTYPE == 0) mmb_dq_row36(a0[i], a1[i], a2[i], (uint32_t *)(As + row * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 1) mmb_dq_row68(a0[i], a1[i], a3[i], a4[i], a2[i], (uint32_t *)(As + row * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 32 + GGML_TYPE_Q5_1) mmb_dq_q51_pair(a0[i], a1[i], a3[i], (uint32_t *)(As + row * MMB_LDS_STRIDE));
            else if constexpr (WTYPE == 2) { uint4 * d = (uint4 *)(As + row * MMB_LDS_STRIDE); d[0] = a0[i]; d[1] = a1[i]; d[2] = a3[i]; d[3] = a4[i]; d[4] = a5[i]; d[5] = a6[i]; d[6] = a7[i]; d[7] = a8[i]; } } }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; if constexpr (LOW_RESIDUAL) *(uint4 *)(BsLo + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst_lo[i]; }
    };

    v8f acc[TM][TN], acc_lo[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) { acc[i][j][e] = 0.f; if constexpr (LOW_RESIDUAL) acc_lo[i][j][e] = 0.f; }

    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = !TAIL || (wn * WTN + j * 16) < n_cols;   // whole fragments past the valid columns are never stored
    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#pragma unroll
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            v16s a[TM], b[TN], b_lo[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const uint16_t * p = As + (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8); a[i] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8); b[j] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1});
                if constexpr (LOW_RESIDUAL) { const uint16_t *lo = BsLo + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                    b_lo[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)lo, *(const uint4 *)(lo + 8)}); } }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } acc[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], a[i], acc[i][j]); if constexpr (LOW_RESIDUAL) acc_lo[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b_lo[j], a[i], acc_lo[i][j]); }
        }
        __syncthreads();
        if (ks + 1 < nks) store_lds();
        __syncthreads();
    }
    // epilogue through LDS (per-wave 1 KB stage in the now-free A/B tile area); tiles are 16 rows, a_rows is a
    // multiple of 32 in this model, so whole tiles are either valid or beyond a_rows
    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= MMB_NT / 32 * 1024) ? Bs : As) + wave * 256;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) { if constexpr (LOW_RESIDUAL) acc[i][j] += acc_lo[i][j]; mmb_store_tile<DH_F16>(acc[i][j], stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane); }
            else { __syncthreads(); __syncthreads(); }
        }
    }
}

template <int BM, int BN, int WTM, int WTN, int WTYPE>
__global__ void __launch_bounds__(MMB_NT, 2)
mmb_dense_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Xh, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, const int K, const int T) {
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const int m0 = blockIdx.x * BM, t0 = blockIdx.y * BN;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    mmb_tile_gemm<BM, BN, WTM, WTN, WTYPE, false>(W + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, D, Dh, store_f32, M, [&](int i) { return (t0 + i < T) ? t0 + i : -1; }, m0, T - t0, As, Bs);
}


template <int HC, int WTYPE = 0, int CH = 32, int TN = 2>
__global__ void __launch_bounds__(MMB_NT, 2)
hc_gate_mix_kernel(const uint8_t * __restrict__ W, const uint16_t * __restrict__ Lo, const uint16_t * __restrict__ Xn, float * __restrict__ Out,
        uint16_t * __restrict__ OutH, const bool store_f32,
        const int E, const int K, const int T, const float scale, const float bias) {
    constexpr int BN = 128, BM = HC * CH;
    static_assert((CH / 16) * (BN / (TN * 16)) == MMB_NT / 32, "wave coverage");
    static_assert(BM <= MMB_NT, "one A row per thread");
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % (CH / 16), wn = wave / (CH / 16);                 // wave: 16 channels (all HC streams) x 32 tokens
    const int e0 = blockIdx.x * CH, t0 = blockIdx.y * BN;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    uint4 a0 = make_uint4(0,0,0,0), a1 = make_uint4(0,0,0,0); uint32_t a2 = 0; uint4 bst[B_ITEMS]; int brow[B_ITEMS];
    const uint8_t * arow = W;
    if (tid < BM) { const int c = tid / CH, i = tid - c * CH; arow = W + (size_t)(c * E + e0 + i) * wrow_bytes; }
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; const int t = t0 + (c >> 3); brow[i] = t < T ? t : -1; }
    int weight_ks = 0;
    auto load_regs = [&](const int ks) {
        weight_ks = ks;
        if constexpr (WTYPE == 0) if (tid < BM) { const uint8_t * p = arow + (size_t)ks * 36; a0 = *(const uint4 *)(p); a1 = *(const uint4 *)(p + 16); a2 = *(const uint32_t *)(p + 32); }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Lo + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0); }
    };
    auto store_lds = [&]() {
        if constexpr (WTYPE == 0) { if (tid < BM) mmb_dq_row36(a0, a1, a2, (uint32_t *)(As + tid * MMB_LDS_STRIDE)); }
        else {
            constexpr int TYPE = WTYPE == 1 ? GGML_TYPE_Q8_0 : WTYPE - 32;
            for (int row = tid / 8; row < BM; row += MMB_NT / 8) {
                const int c = row / CH, ch = row % CH;
                mmb_decode_slice<(ggml_type)TYPE>(W + (size_t)(c * E + e0 + ch) * wrow_bytes, weight_ks * 64, As + row * MMB_LDS_STRIDE, tid % 8);
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; }
    };
    v8f acc[HC][TN];
#pragma unroll
    for (int c = 0; c < HC; ++c)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[c][j][e] = 0.f;
    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#pragma unroll 1   // unrolled k16 steps and epilogue pushed this kernel to 256 VGPRs with spills
        for (int kk = 0; kk < MMB_BK; kk += 16) {
            v16s a[HC], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int c = 0; c < HC; ++c) { const uint16_t * p = As + (c * CH + wm * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8); a[c] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { const uint16_t * p = Bs + (wn * (TN * 16) + j * 16 + r) * MMB_LDS_STRIDE + kk;
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)(p + 8); b[j] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1}); }
#pragma unroll
            for (int c = 0; c < HC; ++c)
#pragma unroll
                for (int j = 0; j < TN; ++j) acc[c][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], a[c], acc[c][j]);
        }
        __syncthreads();
        if (ks + 1 < nks) store_lds();
        __syncthreads();
    }
    // epilogue: lane holds channel (lane & 15) of the wave's 16 and tokens 2e + (lane >> 4) of each 16-token fragment
    const int cm = lane & 15, cn = lane >> 4; const int ch = e0 + wm * 16 + cm;
#pragma unroll
    for (int j = 0; j < TN; ++j) {
#pragma unroll 1
        for (int e = 0; e < 8; ++e) {
            const int t = t0 + wn * (TN * 16) + j * 16 + 2 * e + cn;
            if (t >= T) continue;
            const uint16_t * xr = Xn + (size_t)t * ((size_t)HC * E) + ch;
            float s = 0.f;
#pragma unroll
            for (int c = 0; c < HC; ++c) {
                const float g = __uint_as_float(((uint32_t) q4x_f2bf(acc[c][j][e])) << 16);   // the gate GEMM's BF16 epilogue rounding
                const float term = q4x_mul_rn(q4x_bf2f(xr[(size_t)c * E]), q4x_sigmoid(g));
                s = (c == 0) ? term : q4x_add_rn(s, term);
            }
            const float o = scale * s + bias;
            if (store_f32) Out[(size_t)t * E + ch] = o;
            if (OutH) OutH[(size_t)t * E + ch] = q4x_f2bf(o);
        }
    }
}

// A registered table is total. Missing entries are visible invalid results,
// never a silent read from an obsolete/unmapped canonical expert allocation.
template<int BM,int BN,bool DH_F16=false>
__device__ __forceinline__ void mmb_invalid_expert_tile(float *D,uint16_t *Dh,
        bool store_f32,const int32_t *ids_dst,int r0,int cnt,int M,int m0) {
    for(int i=threadIdx.x;i<BM*BN;i+=blockDim.x) {
        const int n=i/BM,m=i%BM;
        if(n>=cnt||m0+m>=M)continue;
        const int dr=ids_dst[r0+n];if(dr<0)continue;
        const size_t offset=size_t(dr)*M+m0+m;
        if(store_f32)reinterpret_cast<uint32_t*>(D)[offset]=0x7fc00000u;
        if(Dh)Dh[offset]=DH_F16?0x7e00u:0x7fc0u;
    }
}

template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DH_F16 = false>
__global__ void __launch_bounds__(MMB_NT, 2)
mmb_routed_kernel(const uint8_t * __restrict__ W, const void * const * __restrict__ expert_pointers, const size_t expert_bytes, const uint16_t * __restrict__ Xh, float * __restrict__ D,
        uint16_t * __restrict__ Dh, const bool store_f32,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ bounds,
        const uint32_t * __restrict__ desc, const int M, const int K,
        const uint8_t *formats = nullptr) {
    __shared__ __align__(16) uint16_t As[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const uint32_t dsc = desc[blockIdx.y];
    if (dsc == UINT32_MAX) return;   // uniform across the block, before any barrier
    const int e = dsc & 0xffff, jt = dsc >> 16;
    if (formats && formats[e] != 16) return;
    const int r0 = bounds[e] + jt * BN, cnt = bounds[e + 1] - r0;
    const int m0 = blockIdx.x * BM;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    const uint8_t *expert_weight = expert_pointers
        ? static_cast<const uint8_t *>(expert_pointers[e]) : W + (size_t)e * expert_bytes;
    if(!expert_weight) {
        mmb_invalid_expert_tile<BM,BN,DH_F16>(D,Dh,store_f32,ids_dst,r0,cnt,M,m0);
        return;
    }
    mmb_tile_gemm<BM, BN, WTM, WTN, WTYPE, true, DH_F16>(expert_weight + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (i < cnt) ? ids_src[r0 + i] : -1; }, D, Dh, store_f32, M, [&](int i) { return (i < cnt) ? ids_dst[r0 + i] : -1; }, m0, cnt, As, Bs);
}

template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4, typename XRowFn, typename DRowFn>
__device__ __forceinline__ void mmb_tile_gemm_glu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, const size_t wrow_bytes, const int a_rows,
        const uint16_t * __restrict__ Xh, const int K, XRowFn xrow, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, DRowFn drow, const int m0,
        const int n_cols, uint16_t * Ag, uint16_t * Au, uint16_t * Bs, const float limit,
        const uint8_t *gate_scales = nullptr, const uint8_t *up_scales = nullptr,
        const float *native_routing = nullptr) {
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int A_ITEMS = (BM + MMB_NT - 1) / MMB_NT;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % WAVES_M, wn = wave / WAVES_M;
    uint4 g0[A_ITEMS], g1[A_ITEMS], u0[A_ITEMS], u1[A_ITEMS]; uint32_t g2[A_ITEMS], u2[A_ITEMS];
    uint4 gm[A_ITEMS], um[A_ITEMS];
    uint4 bst[B_ITEMS];
    int brow[B_ITEMS];
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; brow[i] = xrow(c >> 3); }
    // Prefetch raw packets only for the qualified BM64/BN128 native GU path.
    // Keep raw exponent bytes until LDS publication; converting them early
    // would introduce a dependent completion wait before current-stage WMMA.
    const bool native_raw_prefetch = WTYPE == -4 && BM == 64 && BN == 128 &&
        (K==5120 || K==2304) && a_rows>=BM &&
        (reinterpret_cast<uintptr_t>(Wg)&3u)==0 && (reinterpret_cast<uintptr_t>(Wu)&3u)==0 &&
        (reinterpret_cast<uintptr_t>(Ag)&15u)==0 && (reinterpret_cast<uintptr_t>(Au)&15u)==0 && MMB_LDS_STRIDE%8==0;
    uint2 npg0,npg1,npu0,npu1;
    int weight_ks = 0;
    // Q4_K: two threads per gate/up row, each owning 16 packed bytes of every 64-value slice. Keep the full
    // compressed block in registers across four K steps: 128 payload + 2*16 header bytes instead of 4*2*(32+16).
    // BF16 tiles and the per-output WMMA K order stay unchanged; no expanded weights go through DRAM.
    constexpr bool Q4K_SPLIT = WTYPE == 32 + GGML_TYPE_Q4_K && 4 * BM == MMB_NT;
    const int s_mat = tid / (2 * BM), s_row = (tid >> 1) % BM, s_half = tid & 1;
    uint4 sq0, sq1, sq2, sq3, sqm;
#if defined(DS41_MMB_IQ2_PREFETCH)
    constexpr int IQ2_ROWS = (BM + MMB_NT / 8 - 1) / (MMB_NT / 8);
    uint2 iq2_g[IQ2_ROWS], iq2_u[IQ2_ROWS]; half iq2_gd[IQ2_ROWS], iq2_ud[IQ2_ROWS];
#endif
    auto load_regs = [&](const int ks) {
        weight_ks = ks;
        if constexpr(WTYPE==-4 && BM==64 && BN==128) {
            if(native_raw_prefetch) {
                const int row=tid/8,col=(tid&7)*8,k=ks*MMB_BK+col;
                auto raw=[&](const uint8_t *w,const uint8_t *sc,int r) {
                    return make_uint2(*reinterpret_cast<const uint32_t*>(w+size_t(r)*(K/2)+k/2),
                                      unsigned(sc[size_t(r)*(K/32)+k/32]));
                };
                npg0=raw(Wg,gate_scales,row);npu0=raw(Wu,up_scales,row);
                npg1=raw(Wg,gate_scales,row+MMB_NT/8);npu1=raw(Wu,up_scales,row+MMB_NT/8);
            }
        }
#if defined(DS41_MMB_IQ2_PREFETCH)
        if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS) {
#pragma unroll
            for (int i=0;i<IQ2_ROWS;++i) {
                const int row=tid/8+i*(MMB_NT/8), ib=(ks&3)*2+(tid&1);
                if(row<BM && row<a_rows) {
                    const auto *g=(const block_iq2_xxs *)(Wg+(size_t)row*wrow_bytes)+ks/4;
                    const auto *u=(const block_iq2_xxs *)(Wu+(size_t)row*wrow_bytes)+ks/4;
                    const uint16_t *qg=g->qs+4*ib,*qu=u->qs+4*ib;
                    iq2_g[i]=make_uint2(uint32_t(qg[0])|uint32_t(qg[1])<<16,uint32_t(qg[2])|uint32_t(qg[3])<<16);
                    iq2_u[i]=make_uint2(uint32_t(qu[0])|uint32_t(qu[1])<<16,uint32_t(qu[2])|uint32_t(qu[3])<<16);
                    iq2_gd[i]=g->d;iq2_ud[i]=u->d;
                } else {iq2_g[i]=iq2_u[i]=make_uint2(0,0);iq2_gd[i]=iq2_ud[i]=half(0);}
            }
        }
#endif
        if constexpr (Q4K_SPLIT) {
            if ((ks & 3) == 0) {
                if (s_row < a_rows) {
                    const uint8_t * p = (s_mat ? Wu : Wg) + (size_t)s_row * wrow_bytes + (size_t)(ks / 4) * sizeof(block_q4_K);
                    sqm = *(const uint4 *)p;
                    p += 16 + s_half * 16;
                    sq0 = *(const uint4 *)(p);      sq1 = *(const uint4 *)(p + 32);
                    sq2 = *(const uint4 *)(p + 64); sq3 = *(const uint4 *)(p + 96);
                } else { sqm = sq0 = sq1 = sq2 = sq3 = make_uint4(0,0,0,0); }
            }
        } else
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = tid + i * MMB_NT;
            if constexpr (WTYPE == 0) {
            if (row < BM && row < a_rows) {
                const uint8_t * pg = Wg + (size_t)row * wrow_bytes + (size_t)ks * 36;
                const uint8_t * pu = Wu + (size_t)row * wrow_bytes + (size_t)ks * 36;
                g0[i] = *(const uint4 *)(pg); g1[i] = *(const uint4 *)(pg + 16); g2[i] = *(const uint32_t *)(pg + 32);
                u0[i] = *(const uint4 *)(pu); u1[i] = *(const uint4 *)(pu + 16); u2[i] = *(const uint32_t *)(pu + 32);
            } else { g0[i] = g1[i] = u0[i] = u1[i] = make_uint4(0,0,0,0); g2[i] = u2[i] = 0; }
            } else if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
                if (row < BM && row < a_rows) {
                    const uint8_t * pg = Wg + (size_t)row * wrow_bytes + (size_t)(ks / 4) * sizeof(block_q4_K);
                    const uint8_t * pu = Wu + (size_t)row * wrow_bytes + (size_t)(ks / 4) * sizeof(block_q4_K);
                    gm[i] = *(const uint4 *)pg; um[i] = *(const uint4 *)pu;
                    const int offset = 16 + (ks & 3) * 32;
                    g0[i] = *(const uint4 *)(pg + offset); g1[i] = *(const uint4 *)(pg + offset + 16);
                    u0[i] = *(const uint4 *)(pu + offset); u1[i] = *(const uint4 *)(pu + offset + 16);
                } else { gm[i] = um[i] = g0[i] = g1[i] = u0[i] = u1[i] = make_uint4(0,0,0,0); }
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Xh + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0);
        }
    };
    auto store_lds = [&]() {
#if defined(DS41_MMB_IQ2_PREFETCH)
        if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS) {
#pragma unroll
            for(int i=0;i<IQ2_ROWS;++i) {
                const int row=tid/8+i*(MMB_NT/8),il=(tid&7)>>1;
                if(row<BM) {
                    auto decode=[&](uint2 q,half scale,uint16_t *dst) {
                        const uint8_t *grid=(const uint8_t *)(iq2xxs_grid+((q.x>>(8*il))&255));
                        const float d=float(scale)*(0.5f+(q.y>>28))*0.25f;
                        const uint8_t signs=ksigns_iq2xs[(q.y>>(7*il))&127];
#pragma unroll
                        for(int j=0;j<8;++j)dst[row*MMB_LDS_STRIDE+(tid&1)*32+il*8+j]=q4x_f2bf(d*grid[j]*(signs&kmask_iq2xs[j]?-1.f:1.f));
                    };
                    decode(iq2_g[i],iq2_gd[i],Ag);decode(iq2_u[i],iq2_ud[i],Au);
                }
            }
        } else
#endif
        if constexpr (WTYPE == -4) {
            if constexpr(BM==64) {
                if(native_raw_prefetch) {
                    const int row=tid/8,col=(tid&7)*8;
                    *reinterpret_cast<uint4*>(Ag+row*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npg0.x, npg0.y);
                    *reinterpret_cast<uint4*>(Au+row*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npu0.x, npu0.y);
                    *reinterpret_cast<uint4*>(Ag+(row+MMB_NT/8)*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npg1.x, npg1.y);
                    *reinterpret_cast<uint4*>(Au+(row+MMB_NT/8)*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npu1.x, npu1.y);
                } else {
            mmb_load_native_fp4_tile<BM>(Wg, gate_scales, a_rows, weight_ks, K, Ag);
            mmb_load_native_fp4_tile<BM>(Wu, up_scales, a_rows, weight_ks, K, Au);
                }
            } else {
            mmb_load_native_fp4_tile<BM>(Wg, gate_scales, a_rows, weight_ks, K, Ag);
            mmb_load_native_fp4_tile<BM>(Wu, up_scales, a_rows, weight_ks, K, Au);
            }
        } else if constexpr(WTYPE==2){
            for(int i=threadIdx.x;i<BM*8;i+=blockDim.x){
                const int row=i/8,col=(i%8)*8;const size_t off=size_t(row)*K+size_t(weight_ks)*64+col;
                *(uint4*)(Ag+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wg+off*2):make_uint4(0,0,0,0);
                *(uint4*)(Au+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wu+off*2):make_uint4(0,0,0,0);
            }
        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {
            constexpr int LOAD_TYPE = WTYPE == 1 ? 32 + GGML_TYPE_Q8_0 : WTYPE;
            mmb_load_quant_tile<LOAD_TYPE, BM, MMB_LDS_STRIDE>(Wg, wrow_bytes, a_rows, weight_ks, Ag);
            mmb_load_quant_tile<LOAD_TYPE, BM, MMB_LDS_STRIDE>(Wu, wrow_bytes, a_rows, weight_ks, Au);
        }

        if constexpr (Q4K_SPLIT) {
            const int slice = weight_ks & 3;
            const uint4 q = slice == 0 ? sq0 : slice == 1 ? sq1 : slice == 2 ? sq2 : sq3;
            mmb_dq_q4k_stripe(q, sqm, slice, (uint32_t *)((s_mat ? Au : Ag) + s_row * MMB_LDS_STRIDE) + 8 * s_half);
        } else
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = tid + i * MMB_NT;
            if (row < BM) {
                if constexpr (WTYPE == 0) {
                    mmb_dq_row36(g0[i], g1[i], g2[i], (uint32_t *)(Ag + row * MMB_LDS_STRIDE));
                    mmb_dq_row36(u0[i], u1[i], u2[i], (uint32_t *)(Au + row * MMB_LDS_STRIDE));
                } else if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
                    mmb_dq_q4k_slice(g0[i], g1[i], gm[i], weight_ks & 3, (uint32_t *)(Ag + row * MMB_LDS_STRIDE));
                    mmb_dq_q4k_slice(u0[i], u1[i], um[i], weight_ks & 3, (uint32_t *)(Au + row * MMB_LDS_STRIDE));
                }
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; }
    };
    v8f accg[TM][TN], accu[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) { accg[i][j][e] = 0.f; accu[i][j][e] = 0.f; }
    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = !TAIL || (wn * WTN + j * 16) < n_cols;
    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#if defined(DS41_MMB_PAIRED_K16_LOOP)
        auto mma_step=[&](const int kk){

#if defined(DS41_MMB_PAIRED_SHORT_A)
            if constexpr(DS4 && BM==128){
            v16s b[TN]; const int r=lane&15;
#pragma unroll
            for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}const uint16_t *p=Bs+(wn*WTN+j*16+r)*MMB_LDS_STRIDE+kk;
                b[j]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)p,*(const uint4*)(p+8)});}
#pragma unroll
            for(int i=0;i<TM;++i){
                const int off=(wm*WTM+i*16+r)*MMB_LDS_STRIDE+kk;
                const v16s ag=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Ag+off),*(const uint4*)(Ag+off+8)});
                const v16s au=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Au+off),*(const uint4*)(Au+off+8)});
#pragma unroll
                for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}
                    accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],ag,accg[i][j]);
                    accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],au,accu[i][j]);}
            }
            } else
#endif
            {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8)});
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)p, *(const uint4 *)(p + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if constexpr (TAIL) { if (!jact[j]) continue; }
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
            }
        };
        if constexpr(DS4 && BM==128){
#pragma unroll 1
            for(int kk=0;kk<MMB_BK;kk+=16)mma_step(kk);
        } else {
#pragma unroll
            for(int kk=0;kk<MMB_BK;kk+=16)mma_step(kk);
        }
#else
#pragma unroll
        for(int kk=0;kk<MMB_BK;kk+=16){

#if defined(DS41_MMB_PAIRED_SHORT_A)
            if constexpr(DS4 && BM==128){
            v16s b[TN]; const int r=lane&15;
#pragma unroll
            for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}const uint16_t *p=Bs+(wn*WTN+j*16+r)*MMB_LDS_STRIDE+kk;
                b[j]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)p,*(const uint4*)(p+8)});}
#pragma unroll
            for(int i=0;i<TM;++i){
                const int off=(wm*WTM+i*16+r)*MMB_LDS_STRIDE+kk;
                const v16s ag=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Ag+off),*(const uint4*)(Ag+off+8)});
                const v16s au=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Au+off),*(const uint4*)(Au+off+8)});
#pragma unroll
                for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}
                    accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],ag,accg[i][j]);
                    accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],au,accu[i][j]);}
            }
            } else
#endif
            {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8)});
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)p, *(const uint4 *)(p + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if constexpr (TAIL) { if (!jact[j]) continue; }
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
            }
        }
#endif
        __syncthreads();
        if (ks + 1 < nks) store_lds();
        __syncthreads();
    }
    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= MMB_NT / 32 * 1024) ? Bs : Ag) + wave * 256;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) {
                v8f v;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if constexpr (WTYPE == -4) {
                        const float g = __uint_as_float(unsigned(q4x_f2bf(accg[i][j][e])) << 16);
                        const float u = __uint_as_float(unsigned(q4x_f2bf(accu[i][j][e])) << 16);
                        const int row = drow(wn * WTN + j * 16 + 2 * e + (lane >> 4));
                        const float gate = fminf(g, limit);
                        const float up = fminf(fmaxf(u, -limit), limit);
                        v[e] = row < 0 ? 0.f : (gate / (1.f + expf(-gate))) * up * native_routing[row];
                    } else if constexpr (DS4) {
                        v[e] = ggml_cuda_op_swiglu_ds4_single(accg[i][j][e], accu[i][j][e], limit);
                    } else {
                        v[e] = ggml_cuda_op_silu_single(accg[i][j][e]) * accu[i][j][e];
                    }
                }
                mmb_store_tile(v, stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            } else { __syncthreads(); __syncthreads(); }
        }
    }
}

template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DS4 = false>
__global__ void __launch_bounds__(MMB_NT, (DS4 && BM == 128 ? 1 : 2))
mmb_routed_glu_kernel(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
        const void * const * __restrict__ gate_pointers, const void * const * __restrict__ up_pointers, const size_t expert_bytes, const uint16_t * __restrict__ Xh,
        float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ bounds,
        const uint32_t * __restrict__ desc, const int M, const int K, const float limit,
        const uint8_t *formats = nullptr) {
    __shared__ __align__(16) uint16_t Ag[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Au[BM * MMB_LDS_STRIDE];
    __shared__ __align__(16) uint16_t Bs[BN * MMB_LDS_STRIDE];
    const uint32_t dsc = desc[blockIdx.y];
    if (dsc == UINT32_MAX) return;
    const int e = dsc & 0xffff, jt = dsc >> 16;
    if (formats && formats[e] != 16) return;
    const int r0 = bounds[e] + jt * BN, cnt = bounds[e + 1] - r0;
    const int m0 = blockIdx.x * BM;
    const size_t wrow_bytes = mmb_row_bytes<WTYPE>(K);
    const uint8_t *gate_weight = gate_pointers
        ? static_cast<const uint8_t *>(gate_pointers[e]) : Wg + (size_t)e * expert_bytes;
    const uint8_t *up_weight = up_pointers
        ? static_cast<const uint8_t *>(up_pointers[e]) : Wu + (size_t)e * expert_bytes;
    if(!gate_weight||!up_weight) {
        mmb_invalid_expert_tile<BM,BN>(D,Dh,store_f32,ids_dst,r0,cnt,M,m0);
        return;
    }
    mmb_tile_gemm_glu<BM, BN, WTM, WTN, WTYPE, true, DS4>(gate_weight + (size_t)m0 * wrow_bytes, up_weight + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (i < cnt) ? ids_src[r0 + i] : -1; }, D, Dh, store_f32, M, [&](int i) { return (i < cnt) ? ids_dst[r0 + i] : -1; }, m0, cnt, Ag, Au, Bs, limit);
}


} // namespace
#endif

#include "/home/llm-server/.cache/ds41-runs/iq2-k256-compressed-lds-compile-v1/selector-codebooks.inc"
template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4, typename XRowFn, typename DRowFn>
__device__ __forceinline__ void selector_codebook_tile_gemm_glu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, const size_t wrow_bytes, const int a_rows,
        const uint16_t * __restrict__ Xh, const int K, XRowFn xrow, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, DRowFn drow, const int m0,
        const int n_cols, uint16_t * Ag, uint16_t * Au, uint16_t * Bs, const float limit,
        const uint8_t *gate_scales = nullptr, const uint8_t *up_scales = nullptr,
        const float *native_routing = nullptr) {
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int A_ITEMS = (BM + MMB_NT - 1) / MMB_NT;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % WAVES_M, wn = wave / WAVES_M;
    uint4 g0[A_ITEMS], g1[A_ITEMS], u0[A_ITEMS], u1[A_ITEMS]; uint32_t g2[A_ITEMS], u2[A_ITEMS];
    uint4 gm[A_ITEMS], um[A_ITEMS];
    uint4 bst[B_ITEMS];
    int brow[B_ITEMS];
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; brow[i] = xrow(c >> 3); }
    // Prefetch raw packets only for the qualified BM64/BN128 native GU path.
    // Keep raw exponent bytes until LDS publication; converting them early
    // would introduce a dependent completion wait before current-stage WMMA.
    const bool native_raw_prefetch = WTYPE == -4 && BM == 64 && BN == 128 &&
        (K==5120 || K==2304) && a_rows>=BM &&
        (reinterpret_cast<uintptr_t>(Wg)&3u)==0 && (reinterpret_cast<uintptr_t>(Wu)&3u)==0 &&
        (reinterpret_cast<uintptr_t>(Ag)&15u)==0 && (reinterpret_cast<uintptr_t>(Au)&15u)==0 && MMB_LDS_STRIDE%8==0;
    uint2 npg0,npg1,npu0,npu1;
    int weight_ks = 0;
    // Q4_K: two threads per gate/up row, each owning 16 packed bytes of every 64-value slice. Keep the full
    // compressed block in registers across four K steps: 128 payload + 2*16 header bytes instead of 4*2*(32+16).
    // BF16 tiles and the per-output WMMA K order stay unchanged; no expanded weights go through DRAM.
    constexpr bool Q4K_SPLIT = WTYPE == 32 + GGML_TYPE_Q4_K && 4 * BM == MMB_NT;
    const int s_mat = tid / (2 * BM), s_row = (tid >> 1) % BM, s_half = tid & 1;
    uint4 sq0, sq1, sq2, sq3, sqm;
#if defined(DS41_MMB_IQ2_PREFETCH)
    constexpr int IQ2_ROWS = (BM + MMB_NT / 8 - 1) / (MMB_NT / 8);
    uint2 iq2_g[IQ2_ROWS], iq2_u[IQ2_ROWS]; half iq2_gd[IQ2_ROWS], iq2_ud[IQ2_ROWS];
#endif
    auto load_regs = [&](const int ks) {
        weight_ks = ks;
        if constexpr(WTYPE==-4 && BM==64 && BN==128) {
            if(native_raw_prefetch) {
                const int row=tid/8,col=(tid&7)*8,k=ks*MMB_BK+col;
                auto raw=[&](const uint8_t *w,const uint8_t *sc,int r) {
                    return make_uint2(*reinterpret_cast<const uint32_t*>(w+size_t(r)*(K/2)+k/2),
                                      unsigned(sc[size_t(r)*(K/32)+k/32]));
                };
                npg0=raw(Wg,gate_scales,row);npu0=raw(Wu,up_scales,row);
                npg1=raw(Wg,gate_scales,row+MMB_NT/8);npu1=raw(Wu,up_scales,row+MMB_NT/8);
            }
        }
#if defined(DS41_MMB_IQ2_PREFETCH)
        if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS) {
#pragma unroll
            for (int i=0;i<IQ2_ROWS;++i) {
                const int row=tid/8+i*(MMB_NT/8), ib=(ks&3)*2+(tid&1);
                if(row<BM && row<a_rows) {
                    const auto *g=(const block_iq2_xxs *)(Wg+(size_t)row*wrow_bytes)+ks/4;
                    const auto *u=(const block_iq2_xxs *)(Wu+(size_t)row*wrow_bytes)+ks/4;
                    const uint16_t *qg=g->qs+4*ib,*qu=u->qs+4*ib;
                    iq2_g[i]=make_uint2(uint32_t(qg[0])|uint32_t(qg[1])<<16,uint32_t(qg[2])|uint32_t(qg[3])<<16);
                    iq2_u[i]=make_uint2(uint32_t(qu[0])|uint32_t(qu[1])<<16,uint32_t(qu[2])|uint32_t(qu[3])<<16);
                    iq2_gd[i]=g->d;iq2_ud[i]=u->d;
                } else {iq2_g[i]=iq2_u[i]=make_uint2(0,0);iq2_gd[i]=iq2_ud[i]=half(0);}
            }
        }
#endif
        if constexpr (Q4K_SPLIT) {
            if ((ks & 3) == 0) {
                if (s_row < a_rows) {
                    const uint8_t * p = (s_mat ? Wu : Wg) + (size_t)s_row * wrow_bytes + (size_t)(ks / 4) * sizeof(block_q4_K);
                    sqm = *(const uint4 *)p;
                    p += 16 + s_half * 16;
                    sq0 = *(const uint4 *)(p);      sq1 = *(const uint4 *)(p + 32);
                    sq2 = *(const uint4 *)(p + 64); sq3 = *(const uint4 *)(p + 96);
                } else { sqm = sq0 = sq1 = sq2 = sq3 = make_uint4(0,0,0,0); }
            }
        } else
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = tid + i * MMB_NT;
            if constexpr (WTYPE == 0) {
            if (row < BM && row < a_rows) {
                const uint8_t * pg = Wg + (size_t)row * wrow_bytes + (size_t)ks * 36;
                const uint8_t * pu = Wu + (size_t)row * wrow_bytes + (size_t)ks * 36;
                g0[i] = *(const uint4 *)(pg); g1[i] = *(const uint4 *)(pg + 16); g2[i] = *(const uint32_t *)(pg + 32);
                u0[i] = *(const uint4 *)(pu); u1[i] = *(const uint4 *)(pu + 16); u2[i] = *(const uint32_t *)(pu + 32);
            } else { g0[i] = g1[i] = u0[i] = u1[i] = make_uint4(0,0,0,0); g2[i] = u2[i] = 0; }
            } else if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
                if (row < BM && row < a_rows) {
                    const uint8_t * pg = Wg + (size_t)row * wrow_bytes + (size_t)(ks / 4) * sizeof(block_q4_K);
                    const uint8_t * pu = Wu + (size_t)row * wrow_bytes + (size_t)(ks / 4) * sizeof(block_q4_K);
                    gm[i] = *(const uint4 *)pg; um[i] = *(const uint4 *)pu;
                    const int offset = 16 + (ks & 3) * 32;
                    g0[i] = *(const uint4 *)(pg + offset); g1[i] = *(const uint4 *)(pg + offset + 16);
                    u0[i] = *(const uint4 *)(pu + offset); u1[i] = *(const uint4 *)(pu + offset + 16);
                } else { gm[i] = um[i] = g0[i] = g1[i] = u0[i] = u1[i] = make_uint4(0,0,0,0); }
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Xh + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0);
        }
    };
    auto store_lds = [&]() {
#if defined(DS41_MMB_IQ2_PREFETCH)
        if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS) {
#pragma unroll
            for(int i=0;i<IQ2_ROWS;++i) {
                const int row=tid/8+i*(MMB_NT/8),il=(tid&7)>>1;
                if(row<BM) {
                    auto decode=[&](uint2 q,half scale,uint16_t *dst) {
                        const uint4 selectors=iq2_selector_grid[(q.x>>(8*il))&255];
                        const uint4 signs=iq2_selector_sign[(q.y>>(7*il))&127];
                        const float d=float(scale)*(0.5f+(q.y>>28))*0.25f;
                        const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16);
                        const uint32_t hi=uint32_t(q4x_f2bf(d*43.f));
                        uint4 packet;
                        packet.x=__builtin_amdgcn_perm(hi,lo,selectors.x)^signs.x;
                        packet.y=__builtin_amdgcn_perm(hi,lo,selectors.y)^signs.y;
                        packet.z=__builtin_amdgcn_perm(hi,lo,selectors.z)^signs.z;
                        packet.w=__builtin_amdgcn_perm(hi,lo,selectors.w)^signs.w;
                        *reinterpret_cast<uint4*>(dst+row*MMB_LDS_STRIDE+(tid&1)*32+il*8)=packet;
                    };
                    decode(iq2_g[i],iq2_gd[i],Ag);decode(iq2_u[i],iq2_ud[i],Au);
                }
            }
        } else
#endif
        if constexpr (WTYPE == -4) {
            if constexpr(BM==64) {
                if(native_raw_prefetch) {
                    const int row=tid/8,col=(tid&7)*8;
                    *reinterpret_cast<uint4*>(Ag+row*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npg0.x, npg0.y);
                    *reinterpret_cast<uint4*>(Au+row*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npu0.x, npu0.y);
                    *reinterpret_cast<uint4*>(Ag+(row+MMB_NT/8)*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npg1.x, npg1.y);
                    *reinterpret_cast<uint4*>(Au+(row+MMB_NT/8)*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npu1.x, npu1.y);
                } else {
            mmb_load_native_fp4_tile<BM>(Wg, gate_scales, a_rows, weight_ks, K, Ag);
            mmb_load_native_fp4_tile<BM>(Wu, up_scales, a_rows, weight_ks, K, Au);
                }
            } else {
            mmb_load_native_fp4_tile<BM>(Wg, gate_scales, a_rows, weight_ks, K, Ag);
            mmb_load_native_fp4_tile<BM>(Wu, up_scales, a_rows, weight_ks, K, Au);
            }
        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {
            constexpr int LOAD_TYPE = WTYPE == 1 ? 32 + GGML_TYPE_Q8_0 : WTYPE;
            mmb_load_quant_tile<LOAD_TYPE, BM, MMB_LDS_STRIDE>(Wg, wrow_bytes, a_rows, weight_ks, Ag);
            mmb_load_quant_tile<LOAD_TYPE, BM, MMB_LDS_STRIDE>(Wu, wrow_bytes, a_rows, weight_ks, Au);
        }

        if constexpr (Q4K_SPLIT) {
            const int slice = weight_ks & 3;
            const uint4 q = slice == 0 ? sq0 : slice == 1 ? sq1 : slice == 2 ? sq2 : sq3;
            mmb_dq_q4k_stripe(q, sqm, slice, (uint32_t *)((s_mat ? Au : Ag) + s_row * MMB_LDS_STRIDE) + 8 * s_half);
        } else
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = tid + i * MMB_NT;
            if (row < BM) {
                if constexpr (WTYPE == 0) {
                    mmb_dq_row36(g0[i], g1[i], g2[i], (uint32_t *)(Ag + row * MMB_LDS_STRIDE));
                    mmb_dq_row36(u0[i], u1[i], u2[i], (uint32_t *)(Au + row * MMB_LDS_STRIDE));
                } else if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
                    mmb_dq_q4k_slice(g0[i], g1[i], gm[i], weight_ks & 3, (uint32_t *)(Ag + row * MMB_LDS_STRIDE));
                    mmb_dq_q4k_slice(u0[i], u1[i], um[i], weight_ks & 3, (uint32_t *)(Au + row * MMB_LDS_STRIDE));
                }
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; }
    };
    v8f accg[TM][TN], accu[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) { accg[i][j][e] = 0.f; accu[i][j][e] = 0.f; }
    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = !TAIL || (wn * WTN + j * 16) < n_cols;
    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#if defined(DS41_MMB_PAIRED_K16_LOOP)
        auto mma_step=[&](const int kk){

#if defined(DS41_MMB_PAIRED_SHORT_A)
            if constexpr(DS4 && BM==128){
            v16s b[TN]; const int r=lane&15;
#pragma unroll
            for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}const uint16_t *p=Bs+(wn*WTN+j*16+r)*MMB_LDS_STRIDE+kk;
                b[j]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)p,*(const uint4*)(p+8)});}
#pragma unroll
            for(int i=0;i<TM;++i){
                const int off=(wm*WTM+i*16+r)*MMB_LDS_STRIDE+kk;
                const v16s ag=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Ag+off),*(const uint4*)(Ag+off+8)});
                const v16s au=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Au+off),*(const uint4*)(Au+off+8)});
#pragma unroll
                for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}
                    accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],ag,accg[i][j]);
                    accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],au,accu[i][j]);}
            }
            } else
#endif
            {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8)});
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)p, *(const uint4 *)(p + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if constexpr (TAIL) { if (!jact[j]) continue; }
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
            }
        };
        if constexpr(DS4 && BM==128){
#pragma unroll 1
            for(int kk=0;kk<MMB_BK;kk+=16)mma_step(kk);
        } else {
#pragma unroll
            for(int kk=0;kk<MMB_BK;kk+=16)mma_step(kk);
        }
#else
#pragma unroll
        for(int kk=0;kk<MMB_BK;kk+=16){

#if defined(DS41_MMB_PAIRED_SHORT_A)
            if constexpr(DS4 && BM==128){
            v16s b[TN]; const int r=lane&15;
#pragma unroll
            for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}const uint16_t *p=Bs+(wn*WTN+j*16+r)*MMB_LDS_STRIDE+kk;
                b[j]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)p,*(const uint4*)(p+8)});}
#pragma unroll
            for(int i=0;i<TM;++i){
                const int off=(wm*WTM+i*16+r)*MMB_LDS_STRIDE+kk;
                const v16s ag=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Ag+off),*(const uint4*)(Ag+off+8)});
                const v16s au=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Au+off),*(const uint4*)(Au+off+8)});
#pragma unroll
                for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}
                    accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],ag,accg[i][j]);
                    accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],au,accu[i][j]);}
            }
            } else
#endif
            {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8)});
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)p, *(const uint4 *)(p + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if constexpr (TAIL) { if (!jact[j]) continue; }
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
            }
        }
#endif
        __syncthreads();
        if (ks + 1 < nks) store_lds();
        __syncthreads();
    }
    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= MMB_NT / 32 * 1024) ? Bs : Ag) + wave * 256;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) {
                v8f v;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if constexpr (WTYPE == -4) {
                        const float g = __uint_as_float(unsigned(q4x_f2bf(accg[i][j][e])) << 16);
                        const float u = __uint_as_float(unsigned(q4x_f2bf(accu[i][j][e])) << 16);
                        const int row = drow(wn * WTN + j * 16 + 2 * e + (lane >> 4));
                        const float gate = fminf(g, limit);
                        const float up = fminf(fmaxf(u, -limit), limit);
                        v[e] = row < 0 ? 0.f : (gate / (1.f + expf(-gate))) * up * native_routing[row];
                    } else if constexpr (DS4) {
                        v[e] = ggml_cuda_op_swiglu_ds4_single(accg[i][j][e], accu[i][j][e], limit);
                    } else {
                        v[e] = ggml_cuda_op_silu_single(accg[i][j][e]) * accu[i][j][e];
                    }
                }
                mmb_store_tile(v, stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            } else { __syncthreads(); __syncthreads(); }
        }
    }
}


__global__ void __launch_bounds__(256,1) selector_codebook_gu(
 const uint8_t*g,const uint8_t*u,size_t expert_bytes,const uint16_t*x,float*out,uint16_t*hidden,bool store_f32,
 const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,float limit){
 __shared__ __align__(16) uint16_t ag[128*MMB_LDS_STRIDE],au[128*MMB_LDS_STRIDE],bs[128*MMB_LDS_STRIDE];
 const uint32_t d=desc[blockIdx.y];if(d==UINT32_MAX)return;
 const int e=d&65535,j=d>>16,r0=bounds[e]+j*128,cnt=bounds[e+1]-r0,m0=blockIdx.x*128;
 constexpr int WT=32+GGML_TYPE_IQ2_XXS;const size_t rowbytes=mmb_row_bytes<WT>(K);
 selector_codebook_tile_gemm_glu<128,128,32,64,WT,true,true>(g+size_t(e)*expert_bytes+size_t(m0)*rowbytes,u+size_t(e)*expert_bytes+size_t(m0)*rowbytes,rowbytes,M-m0,x,K,
  [&](int i){return i<cnt?src[r0+i]:-1;},out,hidden,store_f32,M,[&](int i){return i<cnt?dst[r0+i]:-1;},m0,cnt,ag,au,bs,limit);
}
const void *ds41_selector_codebook_function(){return (const void*)selector_codebook_gu;}
hipError_t ds41_selector_codebook_launch(const uint8_t*g,const uint8_t*u,size_t eb,const uint16_t*x,float*out,uint16_t*hidden,bool sf,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,int descriptors,float limit){
 selector_codebook_gu<<<dim3((M+127)/128,descriptors),256>>>(g,u,eb,x,out,hidden,sf,src,dst,bounds,desc,M,K,limit);return hipGetLastError();
}

template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4, typename XRowFn, typename DRowFn>
__device__ __forceinline__ void selector_scale_reuse_tile_gemm_glu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, const size_t wrow_bytes, const int a_rows,
        const uint16_t * __restrict__ Xh, const int K, XRowFn xrow, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, DRowFn drow, const int m0,
        const int n_cols, uint16_t * Ag, uint16_t * Au, uint16_t * Bs, const float limit,
        const uint8_t *gate_scales = nullptr, const uint8_t *up_scales = nullptr,
        const float *native_routing = nullptr) {
    constexpr int WAVES_M = BM / WTM, TM = WTM / 16, TN = WTN / 16;
    constexpr int A_ITEMS = (BM + MMB_NT - 1) / MMB_NT;
    constexpr int B_ITEMS = (BN * 8) / MMB_NT;
    const int tid = threadIdx.x, lane = tid & 31, wave = tid >> 5;
    const int wm = wave % WAVES_M, wn = wave / WAVES_M;
    uint4 g0[A_ITEMS], g1[A_ITEMS], u0[A_ITEMS], u1[A_ITEMS]; uint32_t g2[A_ITEMS], u2[A_ITEMS];
    uint4 gm[A_ITEMS], um[A_ITEMS];
    uint4 bst[B_ITEMS];
    int brow[B_ITEMS];
#pragma unroll
    for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; brow[i] = xrow(c >> 3); }
    // Prefetch raw packets only for the qualified BM64/BN128 native GU path.
    // Keep raw exponent bytes until LDS publication; converting them early
    // would introduce a dependent completion wait before current-stage WMMA.
    const bool native_raw_prefetch = WTYPE == -4 && BM == 64 && BN == 128 &&
        (K==5120 || K==2304) && a_rows>=BM &&
        (reinterpret_cast<uintptr_t>(Wg)&3u)==0 && (reinterpret_cast<uintptr_t>(Wu)&3u)==0 &&
        (reinterpret_cast<uintptr_t>(Ag)&15u)==0 && (reinterpret_cast<uintptr_t>(Au)&15u)==0 && MMB_LDS_STRIDE%8==0;
    uint2 npg0,npg1,npu0,npu1;
    int weight_ks = 0;
    // Q4_K: two threads per gate/up row, each owning 16 packed bytes of every 64-value slice. Keep the full
    // compressed block in registers across four K steps: 128 payload + 2*16 header bytes instead of 4*2*(32+16).
    // BF16 tiles and the per-output WMMA K order stay unchanged; no expanded weights go through DRAM.
    constexpr bool Q4K_SPLIT = WTYPE == 32 + GGML_TYPE_Q4_K && 4 * BM == MMB_NT;
    const int s_mat = tid / (2 * BM), s_row = (tid >> 1) % BM, s_half = tid & 1;
    uint4 sq0, sq1, sq2, sq3, sqm;
#if defined(DS41_MMB_IQ2_PREFETCH)
    constexpr int IQ2_ROWS = (BM + MMB_NT / 8 - 1) / (MMB_NT / 8);
    uint2 iq2_g[IQ2_ROWS], iq2_u[IQ2_ROWS]; half iq2_gd[IQ2_ROWS], iq2_ud[IQ2_ROWS];
#endif
    auto load_regs = [&](const int ks) {
        weight_ks = ks;
        if constexpr(WTYPE==-4 && BM==64 && BN==128) {
            if(native_raw_prefetch) {
                const int row=tid/8,col=(tid&7)*8,k=ks*MMB_BK+col;
                auto raw=[&](const uint8_t *w,const uint8_t *sc,int r) {
                    return make_uint2(*reinterpret_cast<const uint32_t*>(w+size_t(r)*(K/2)+k/2),
                                      unsigned(sc[size_t(r)*(K/32)+k/32]));
                };
                npg0=raw(Wg,gate_scales,row);npu0=raw(Wu,up_scales,row);
                npg1=raw(Wg,gate_scales,row+MMB_NT/8);npu1=raw(Wu,up_scales,row+MMB_NT/8);
            }
        }
#if defined(DS41_MMB_IQ2_PREFETCH)
        if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS) {
#pragma unroll
            for (int i=0;i<IQ2_ROWS;++i) {
                const int row=tid/8+i*(MMB_NT/8), ib=(ks&3)*2+(tid&1);
                if(row<BM && row<a_rows) {
                    const auto *g=(const block_iq2_xxs *)(Wg+(size_t)row*wrow_bytes)+ks/4;
                    const auto *u=(const block_iq2_xxs *)(Wu+(size_t)row*wrow_bytes)+ks/4;
                    const uint16_t *qg=g->qs+4*ib,*qu=u->qs+4*ib;
                    iq2_g[i]=make_uint2(uint32_t(qg[0])|uint32_t(qg[1])<<16,uint32_t(qg[2])|uint32_t(qg[3])<<16);
                    iq2_u[i]=make_uint2(uint32_t(qu[0])|uint32_t(qu[1])<<16,uint32_t(qu[2])|uint32_t(qu[3])<<16);
                    if((ks&3)==0){iq2_gd[i]=g->d;iq2_ud[i]=u->d;}
                } else {iq2_g[i]=iq2_u[i]=make_uint2(0,0);if((ks&3)==0){iq2_gd[i]=iq2_ud[i]=half(0);}}
            }
        }
#endif
        if constexpr (Q4K_SPLIT) {
            if ((ks & 3) == 0) {
                if (s_row < a_rows) {
                    const uint8_t * p = (s_mat ? Wu : Wg) + (size_t)s_row * wrow_bytes + (size_t)(ks / 4) * sizeof(block_q4_K);
                    sqm = *(const uint4 *)p;
                    p += 16 + s_half * 16;
                    sq0 = *(const uint4 *)(p);      sq1 = *(const uint4 *)(p + 32);
                    sq2 = *(const uint4 *)(p + 64); sq3 = *(const uint4 *)(p + 96);
                } else { sqm = sq0 = sq1 = sq2 = sq3 = make_uint4(0,0,0,0); }
            }
        } else
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = tid + i * MMB_NT;
            if constexpr (WTYPE == 0) {
            if (row < BM && row < a_rows) {
                const uint8_t * pg = Wg + (size_t)row * wrow_bytes + (size_t)ks * 36;
                const uint8_t * pu = Wu + (size_t)row * wrow_bytes + (size_t)ks * 36;
                g0[i] = *(const uint4 *)(pg); g1[i] = *(const uint4 *)(pg + 16); g2[i] = *(const uint32_t *)(pg + 32);
                u0[i] = *(const uint4 *)(pu); u1[i] = *(const uint4 *)(pu + 16); u2[i] = *(const uint32_t *)(pu + 32);
            } else { g0[i] = g1[i] = u0[i] = u1[i] = make_uint4(0,0,0,0); g2[i] = u2[i] = 0; }
            } else if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
                if (row < BM && row < a_rows) {
                    const uint8_t * pg = Wg + (size_t)row * wrow_bytes + (size_t)(ks / 4) * sizeof(block_q4_K);
                    const uint8_t * pu = Wu + (size_t)row * wrow_bytes + (size_t)(ks / 4) * sizeof(block_q4_K);
                    gm[i] = *(const uint4 *)pg; um[i] = *(const uint4 *)pu;
                    const int offset = 16 + (ks & 3) * 32;
                    g0[i] = *(const uint4 *)(pg + offset); g1[i] = *(const uint4 *)(pg + offset + 16);
                    u0[i] = *(const uint4 *)(pu + offset); u1[i] = *(const uint4 *)(pu + offset + 16);
                } else { gm[i] = um[i] = g0[i] = g1[i] = u0[i] = u1[i] = make_uint4(0,0,0,0); }
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) {
            const int c = tid + i * MMB_NT; const int off = (c & 7) * 8;
            bst[i] = (brow[i] >= 0) ? *(const uint4 *)(Xh + (size_t)brow[i] * K + ks * MMB_BK + off) : make_uint4(0,0,0,0);
        }
    };
    auto store_lds = [&]() {
#if defined(DS41_MMB_IQ2_PREFETCH)
        if constexpr (WTYPE == 32 + GGML_TYPE_IQ2_XXS) {
#pragma unroll
            for(int i=0;i<IQ2_ROWS;++i) {
                const int row=tid/8+i*(MMB_NT/8),il=(tid&7)>>1;
                if(row<BM) {
                    auto decode=[&](uint2 q,half scale,uint16_t *dst) {
                        const uint4 selectors=iq2_selector_grid[(q.x>>(8*il))&255];
                        const uint4 signs=iq2_selector_sign[(q.y>>(7*il))&127];
                        const float d=float(scale)*(0.5f+(q.y>>28))*0.25f;
                        const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16);
                        const uint32_t hi=uint32_t(q4x_f2bf(d*43.f));
                        uint4 packet;
                        packet.x=__builtin_amdgcn_perm(hi,lo,selectors.x)^signs.x;
                        packet.y=__builtin_amdgcn_perm(hi,lo,selectors.y)^signs.y;
                        packet.z=__builtin_amdgcn_perm(hi,lo,selectors.z)^signs.z;
                        packet.w=__builtin_amdgcn_perm(hi,lo,selectors.w)^signs.w;
                        *reinterpret_cast<uint4*>(dst+row*MMB_LDS_STRIDE+(tid&1)*32+il*8)=packet;
                    };
                    decode(iq2_g[i],iq2_gd[i],Ag);decode(iq2_u[i],iq2_ud[i],Au);
                }
            }
        } else
#endif
        if constexpr (WTYPE == -4) {
            if constexpr(BM==64) {
                if(native_raw_prefetch) {
                    const int row=tid/8,col=(tid&7)*8;
                    *reinterpret_cast<uint4*>(Ag+row*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npg0.x, npg0.y);
                    *reinterpret_cast<uint4*>(Au+row*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npu0.x, npu0.y);
                    *reinterpret_cast<uint4*>(Ag+(row+MMB_NT/8)*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npg1.x, npg1.y);
                    *reinterpret_cast<uint4*>(Au+(row+MMB_NT/8)*MMB_LDS_STRIDE+col)=mmb_decode_native_fp4_packet(npu1.x, npu1.y);
                } else {
            mmb_load_native_fp4_tile<BM>(Wg, gate_scales, a_rows, weight_ks, K, Ag);
            mmb_load_native_fp4_tile<BM>(Wu, up_scales, a_rows, weight_ks, K, Au);
                }
            } else {
            mmb_load_native_fp4_tile<BM>(Wg, gate_scales, a_rows, weight_ks, K, Ag);
            mmb_load_native_fp4_tile<BM>(Wu, up_scales, a_rows, weight_ks, K, Au);
            }
        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {
            constexpr int LOAD_TYPE = WTYPE == 1 ? 32 + GGML_TYPE_Q8_0 : WTYPE;
            mmb_load_quant_tile<LOAD_TYPE, BM, MMB_LDS_STRIDE>(Wg, wrow_bytes, a_rows, weight_ks, Ag);
            mmb_load_quant_tile<LOAD_TYPE, BM, MMB_LDS_STRIDE>(Wu, wrow_bytes, a_rows, weight_ks, Au);
        }

        if constexpr (Q4K_SPLIT) {
            const int slice = weight_ks & 3;
            const uint4 q = slice == 0 ? sq0 : slice == 1 ? sq1 : slice == 2 ? sq2 : sq3;
            mmb_dq_q4k_stripe(q, sqm, slice, (uint32_t *)((s_mat ? Au : Ag) + s_row * MMB_LDS_STRIDE) + 8 * s_half);
        } else
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) {
            const int row = tid + i * MMB_NT;
            if (row < BM) {
                if constexpr (WTYPE == 0) {
                    mmb_dq_row36(g0[i], g1[i], g2[i], (uint32_t *)(Ag + row * MMB_LDS_STRIDE));
                    mmb_dq_row36(u0[i], u1[i], u2[i], (uint32_t *)(Au + row * MMB_LDS_STRIDE));
                } else if constexpr (WTYPE == 32 + GGML_TYPE_Q4_K) {
                    mmb_dq_q4k_slice(g0[i], g1[i], gm[i], weight_ks & 3, (uint32_t *)(Ag + row * MMB_LDS_STRIDE));
                    mmb_dq_q4k_slice(u0[i], u1[i], um[i], weight_ks & 3, (uint32_t *)(Au + row * MMB_LDS_STRIDE));
                }
            }
        }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + (c >> 3) * MMB_LDS_STRIDE + (c & 7) * 8) = bst[i]; }
    };
    v8f accg[TM][TN], accu[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) { accg[i][j][e] = 0.f; accu[i][j][e] = 0.f; }
    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = !TAIL || (wn * WTN + j * 16) < n_cols;
    const int nks = K / MMB_BK;
    load_regs(0); store_lds(); __syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        if (ks + 1 < nks) load_regs(ks + 1);
#if defined(DS41_MMB_PAIRED_K16_LOOP)
        auto mma_step=[&](const int kk){

#if defined(DS41_MMB_PAIRED_SHORT_A)
            if constexpr(DS4 && BM==128){
            v16s b[TN]; const int r=lane&15;
#pragma unroll
            for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}const uint16_t *p=Bs+(wn*WTN+j*16+r)*MMB_LDS_STRIDE+kk;
                b[j]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)p,*(const uint4*)(p+8)});}
#pragma unroll
            for(int i=0;i<TM;++i){
                const int off=(wm*WTM+i*16+r)*MMB_LDS_STRIDE+kk;
                const v16s ag=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Ag+off),*(const uint4*)(Ag+off+8)});
                const v16s au=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Au+off),*(const uint4*)(Au+off+8)});
#pragma unroll
                for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}
                    accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],ag,accg[i][j]);
                    accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],au,accu[i][j]);}
            }
            } else
#endif
            {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8)});
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)p, *(const uint4 *)(p + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if constexpr (TAIL) { if (!jact[j]) continue; }
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
            }
        };
        if constexpr(DS4 && BM==128){
#pragma unroll 1
            for(int kk=0;kk<MMB_BK;kk+=16)mma_step(kk);
        } else {
#pragma unroll
            for(int kk=0;kk<MMB_BK;kk+=16)mma_step(kk);
        }
#else
#pragma unroll
        for(int kk=0;kk<MMB_BK;kk+=16){

#if defined(DS41_MMB_PAIRED_SHORT_A)
            if constexpr(DS4 && BM==128){
            v16s b[TN]; const int r=lane&15;
#pragma unroll
            for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}const uint16_t *p=Bs+(wn*WTN+j*16+r)*MMB_LDS_STRIDE+kk;
                b[j]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)p,*(const uint4*)(p+8)});}
#pragma unroll
            for(int i=0;i<TM;++i){
                const int off=(wm*WTM+i*16+r)*MMB_LDS_STRIDE+kk;
                const v16s ag=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Ag+off),*(const uint4*)(Ag+off+8)});
                const v16s au=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Au+off),*(const uint4*)(Au+off+8)});
#pragma unroll
                for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}
                    accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],ag,accg[i][j]);
                    accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],au,accu[i][j]);}
            }
            } else
#endif
            {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * MMB_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8)});
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * MMB_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)p, *(const uint4 *)(p + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if constexpr (TAIL) { if (!jact[j]) continue; }
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
            }
        }
#endif
        __syncthreads();
        if (ks + 1 < nks) store_lds();
        __syncthreads();
    }
    float * stg = (float *)((BN * MMB_LDS_STRIDE * 2 >= MMB_NT / 32 * 1024) ? Bs : Ag) + wave * 256;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) {
                v8f v;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if constexpr (WTYPE == -4) {
                        const float g = __uint_as_float(unsigned(q4x_f2bf(accg[i][j][e])) << 16);
                        const float u = __uint_as_float(unsigned(q4x_f2bf(accu[i][j][e])) << 16);
                        const int row = drow(wn * WTN + j * 16 + 2 * e + (lane >> 4));
                        const float gate = fminf(g, limit);
                        const float up = fminf(fmaxf(u, -limit), limit);
                        v[e] = row < 0 ? 0.f : (gate / (1.f + expf(-gate))) * up * native_routing[row];
                    } else if constexpr (DS4) {
                        v[e] = ggml_cuda_op_swiglu_ds4_single(accg[i][j][e], accu[i][j][e], limit);
                    } else {
                        v[e] = ggml_cuda_op_silu_single(accg[i][j][e]) * accu[i][j][e];
                    }
                }
                mmb_store_tile(v, stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            } else { __syncthreads(); __syncthreads(); }
        }
    }
}



__global__ void __launch_bounds__(256,1) selector_scale_reuse_gu(
 const uint8_t*g,const uint8_t*u,size_t expert_bytes,const uint16_t*x,float*out,uint16_t*hidden,bool store_f32,
 const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,float limit){
 __shared__ __align__(16) uint16_t ag[128*MMB_LDS_STRIDE],au[128*MMB_LDS_STRIDE],bs[128*MMB_LDS_STRIDE];
 const uint32_t d=desc[blockIdx.y];if(d==UINT32_MAX)return;
 const int e=d&65535,j=d>>16,r0=bounds[e]+j*128,cnt=bounds[e+1]-r0,m0=blockIdx.x*128;
 constexpr int WT=32+GGML_TYPE_IQ2_XXS;const size_t rowbytes=mmb_row_bytes<WT>(K);
 selector_scale_reuse_tile_gemm_glu<128,128,32,64,WT,true,true>(g+size_t(e)*expert_bytes+size_t(m0)*rowbytes,u+size_t(e)*expert_bytes+size_t(m0)*rowbytes,rowbytes,M-m0,x,K,
  [&](int i){return i<cnt?src[r0+i]:-1;},out,hidden,store_f32,M,[&](int i){return i<cnt?dst[r0+i]:-1;},m0,cnt,ag,au,bs,limit);
}
const void *ds41_selector_scale_reuse_function(){return (const void*)selector_scale_reuse_gu;}
hipError_t ds41_selector_scale_reuse_launch(const uint8_t*g,const uint8_t*u,size_t eb,const uint16_t*x,float*out,uint16_t*hidden,bool sf,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,int descriptors,float limit){
 selector_scale_reuse_gu<<<dim3((M+127)/128,descriptors),256>>>(g,u,eb,x,out,hidden,sf,src,dst,bounds,desc,M,K,limit);return hipGetLastError();
}


struct __align__(16) Iq2K256RawBank { uint4 qs[1024]; uint16_t d[256]; };
static_assert(sizeof(Iq2K256RawBank)==16896,"exact original block byte capacity");
static_assert(2*sizeof(Iq2K256RawBank)+3*128*40*2==64512,"two raw banks, ONE decoded A/A/B bank");
template<typename XRowFn,typename DRowFn>
__device__ __forceinline__ void iq2_k256_lds_tile_glu(
 const uint8_t*Wg,const uint8_t*Wu,size_t wrow_bytes,int a_rows,const uint16_t*Xh,int K,XRowFn xrow,
 float*D,uint16_t*Dh,bool store_f32,int M,DRowFn drow,int m0,int n_cols,
 uint16_t*Ag,uint16_t*Au,uint16_t*Bs,Iq2K256RawBank*raw,float limit){
 constexpr int BM=128,BN=128,WTM=32,WTN=64,WTYPE=32+GGML_TYPE_IQ2_XXS,K256_LDS_STRIDE=40;
 constexpr bool TAIL=true,DS4=true;constexpr int WAVES_M=4,TM=2,TN=4;
 const int tid=threadIdx.x,lane=tid&31,wave=tid>>5,wm=wave%WAVES_M,wn=wave/WAVES_M;
 const float*native_routing=nullptr; // unused constexpr-native epilogue branch from exact helper
 uint2 copy0,copy1;uint16_t copy_d=0;uint4 bst[2];int brow[2];half gd[2],ud[2];
#pragma unroll
 for(int i=0;i<2;i++){const int c=tid+i*256;brow[i]=xrow(c/4);}
 auto raw_load=[&](int block,int slot){
  const int rr=tid/4+slot*64,row=rr&127,chunk=tid&3;
  copy0=copy1=make_uint2(0,0);copy_d=0;
  if(row<a_rows){
   const uint8_t*w=rr<128?Wg:Wu;
   const auto*p=reinterpret_cast<const block_iq2_xxs*>(w+size_t(row)*wrow_bytes)+block;
   const uint16_t*q=p->qs+chunk*8;
   // Each eight-byte read is original four-u16 construction, source alignment TWO.
   copy0=make_uint2(uint32_t(q[0])|(uint32_t(q[1])<<16),uint32_t(q[2])|(uint32_t(q[3])<<16));
   copy1=make_uint2(uint32_t(q[4])|(uint32_t(q[5])<<16),uint32_t(q[6])|(uint32_t(q[7])<<16));
   if(chunk==0)copy_d=__builtin_bit_cast(uint16_t,p->d);
  }
 };
 auto raw_publish=[&](int bank,int slot){
  const int rr=tid/4+slot*64,chunk=tid&3,physical=chunk^((rr>>1)&3);
  raw[bank].qs[rr*4+physical]=make_uint4(copy0.x,copy0.y,copy1.x,copy1.y);
  if(chunk==0)raw[bank].d[rr]=copy_d;
 };
 auto load_B=[&](int stage){
#pragma unroll
  for(int i=0;i<2;i++){const int c=tid+i*256,off=(c&3)*8;bst[i]=brow[i]>=0?*(const uint4*)(Xh+size_t(brow[i])*K+stage*32+off):make_uint4(0,0,0,0);}
 };
 auto store_B=[&](){
#pragma unroll
  for(int i=0;i<2;i++){const int c=tid+i*256;*(uint4*)(Bs+(c/4)*K256_LDS_STRIDE+(c&3)*8)=bst[i];}
 };
 auto decode_slice=[&](int stage){
  const int bank=(stage>>3)&1,ib=stage&7,il=tid&3;
#pragma unroll
  for(int i=0;i<2;i++){
   const int row=tid/4+i*64;
   if(ib==0){gd[i]=__builtin_bit_cast(half,raw[bank].d[row]);ud[i]=__builtin_bit_cast(half,raw[bank].d[128+row]);}
   auto decode=[&](int rr,half scale,uint16_t*dst){
    const int physical=(ib>>1)^((rr>>1)&3);
    const uint2 q=*(const uint2*)((const uint8_t*)raw[bank].qs+rr*64+physical*16+(ib&1)*8);
    const uint4 selectors=iq2_selector_grid[(q.x>>(8*il))&255],signs=iq2_selector_sign[(q.y>>(7*il))&127];
    const float d=float(scale)*(0.5f+(q.y>>28))*0.25f;
    const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16),hi=uint32_t(q4x_f2bf(d*43.f));
    uint4 packet;packet.x=__builtin_amdgcn_perm(hi,lo,selectors.x)^signs.x;packet.y=__builtin_amdgcn_perm(hi,lo,selectors.y)^signs.y;packet.z=__builtin_amdgcn_perm(hi,lo,selectors.z)^signs.z;packet.w=__builtin_amdgcn_perm(hi,lo,selectors.w)^signs.w;
    *(uint4*)(dst+row*K256_LDS_STRIDE+il*8)=packet;
   };
   decode(row,gd[i],Ag);decode(128+row,ud[i],Au);
  }
 };
    v8f accg[TM][TN], accu[TM][TN];
#pragma unroll
    for (int i = 0; i < TM; ++i)
#pragma unroll
        for (int j = 0; j < TN; ++j)
#pragma unroll
            for (int e = 0; e < 8; ++e) { accg[i][j][e] = 0.f; accu[i][j][e] = 0.f; }
    bool jact[TN];
#pragma unroll
    for (int j = 0; j < TN; ++j) jact[j] = !TAIL || (wn * WTN + j * 16) < n_cols;
    const int nks = K / 32;
    // One full original block primes bank0 before its first K32 decode.
    for(int slot=0;slot<4;slot++){raw_load(0,slot);raw_publish(0,slot);}
    __syncthreads();
    load_B(0);decode_slice(0);store_B();__syncthreads();
    for (int ks = 0; ks < nks; ++ks) {
        const int block=ks>>3,slot=ks&7;
        const bool copy_next=slot<4 && block+1<K/256;
        if(copy_next)raw_load(block+1,slot);
        if(ks+1<nks)load_B(ks+1);
#if defined(DS41_MMB_PAIRED_K16_LOOP)
        auto mma_step=[&](const int kk){

#if defined(DS41_MMB_PAIRED_SHORT_A)
            if constexpr(DS4 && BM==128){
            v16s b[TN]; const int r=lane&15;
#pragma unroll
            for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}const uint16_t *p=Bs+(wn*WTN+j*16+r)*K256_LDS_STRIDE+kk;
                b[j]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)p,*(const uint4*)(p+8)});}
#pragma unroll
            for(int i=0;i<TM;++i){
                const int off=(wm*WTM+i*16+r)*K256_LDS_STRIDE+kk;
                const v16s ag=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Ag+off),*(const uint4*)(Ag+off+8)});
                const v16s au=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Au+off),*(const uint4*)(Au+off+8)});
#pragma unroll
                for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}
                    accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],ag,accg[i][j]);
                    accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],au,accu[i][j]);}
            }
            } else
#endif
            {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * K256_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8)});
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * K256_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)p, *(const uint4 *)(p + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if constexpr (TAIL) { if (!jact[j]) continue; }
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
            }
        };
        if constexpr(DS4 && BM==128){
#pragma unroll 1
            for(int kk=0;kk<32;kk+=16)mma_step(kk);
        } else {
#pragma unroll
            for(int kk=0;kk<32;kk+=16)mma_step(kk);
        }
#else
#pragma unroll
        for(int kk=0;kk<32;kk+=16){

#if defined(DS41_MMB_PAIRED_SHORT_A)
            if constexpr(DS4 && BM==128){
            v16s b[TN]; const int r=lane&15;
#pragma unroll
            for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}const uint16_t *p=Bs+(wn*WTN+j*16+r)*K256_LDS_STRIDE+kk;
                b[j]=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)p,*(const uint4*)(p+8)});}
#pragma unroll
            for(int i=0;i<TM;++i){
                const int off=(wm*WTM+i*16+r)*K256_LDS_STRIDE+kk;
                const v16s ag=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Ag+off),*(const uint4*)(Ag+off+8)});
                const v16s au=__builtin_bit_cast(v16s,(uint4[2]){*(const uint4*)(Au+off),*(const uint4*)(Au+off+8)});
#pragma unroll
                for(int j=0;j<TN;++j){if constexpr(TAIL){if(!jact[j])continue;}
                    accg[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],ag,accg[i][j]);
                    accu[i][j]=__builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j],au,accu[i][j]);}
            }
            } else
#endif
            {
            v16s ag[TM], au[TM], b[TN]; const int r = lane & 15;
#pragma unroll
            for (int i = 0; i < TM; ++i) { const int off = (wm * WTM + i * 16 + r) * K256_LDS_STRIDE + kk;
                ag[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Ag + off), *(const uint4 *)(Ag + off + 8)});
                au[i] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)(Au + off), *(const uint4 *)(Au + off + 8)}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const uint16_t * p = Bs + (wn * WTN + j * 16 + r) * K256_LDS_STRIDE + kk;
                b[j] = __builtin_bit_cast(v16s, (uint4[2]){*(const uint4 *)p, *(const uint4 *)(p + 8)}); }
#pragma unroll
            for (int i = 0; i < TM; ++i)
#pragma unroll
                for (int j = 0; j < TN; ++j) {
                    if constexpr (TAIL) { if (!jact[j]) continue; }
                    accg[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], ag[i], accg[i][j]);
                    accu[i][j] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(b[j], au[i], accu[i][j]);
                }
            }
        }
#endif
        __syncthreads();
        // All old decoded consumers retired before either overwrite or bank flip.
        if(copy_next)raw_publish((block+1)&1,slot);
        if(ks+1<nks){decode_slice(ks+1);store_B();}
        __syncthreads();
    }
    float * stg = (float *)((BN * K256_LDS_STRIDE * 2 >= MMB_NT / 32 * 1024) ? Bs : Ag) + wave * 256;
#pragma unroll
    for (int i = 0; i < TM; ++i) {
        const int ml = wm * WTM + i * 16; const bool ok = ml < a_rows;
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (ok && jact[j]) {
                v8f v;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    if constexpr (WTYPE == -4) {
                        const float g = __uint_as_float(unsigned(q4x_f2bf(accg[i][j][e])) << 16);
                        const float u = __uint_as_float(unsigned(q4x_f2bf(accu[i][j][e])) << 16);
                        const int row = drow(wn * WTN + j * 16 + 2 * e + (lane >> 4));
                        const float gate = fminf(g, limit);
                        const float up = fminf(fmaxf(u, -limit), limit);
                        v[e] = row < 0 ? 0.f : (gate / (1.f + expf(-gate))) * up * native_routing[row];
                    } else if constexpr (DS4) {
                        v[e] = ggml_cuda_op_swiglu_ds4_single(accg[i][j][e], accu[i][j][e], limit);
                    } else {
                        v[e] = ggml_cuda_op_silu_single(accg[i][j][e]) * accu[i][j][e];
                    }
                }
                mmb_store_tile(v, stg, D, Dh, store_f32, M, drow, wn * WTN + j * 16, m0 + ml, lane);
            } else { __syncthreads(); __syncthreads(); }
        }
    }
}




__global__ void __launch_bounds__(256,1) iq2_k256_lds_gu(
 const uint8_t*g,const uint8_t*u,size_t expert_bytes,const uint16_t*x,float*out,uint16_t*hidden,bool store_f32,
 const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,float limit){
 __shared__ __align__(16) uint16_t ag[128*40],au[128*40],bs[128*40];
 __shared__ __align__(16) Iq2K256RawBank raw[2];
 const uint32_t d=desc[blockIdx.y];if(d==UINT32_MAX)return;
 const int e=d&65535,j=d>>16,r0=bounds[e]+j*128,cnt=bounds[e+1]-r0,m0=blockIdx.x*128;
 constexpr int WT=32+GGML_TYPE_IQ2_XXS;const size_t rowbytes=mmb_row_bytes<WT>(K);
 iq2_k256_lds_tile_glu(g+size_t(e)*expert_bytes+size_t(m0)*rowbytes,u+size_t(e)*expert_bytes+size_t(m0)*rowbytes,rowbytes,M-m0,x,K,
  [&](int i){return i<cnt?src[r0+i]:-1;},out,hidden,store_f32,M,[&](int i){return i<cnt?dst[r0+i]:-1;},m0,cnt,ag,au,bs,raw,limit);
}
const void *ds41_iq2_k256_lds_function(){return (const void*)iq2_k256_lds_gu;}
hipError_t ds41_iq2_k256_lds_launch(const uint8_t*g,const uint8_t*u,size_t eb,const uint16_t*x,float*out,uint16_t*hidden,bool sf,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,int descriptors,float limit){
 iq2_k256_lds_gu<<<dim3((M+127)/128,descriptors),256>>>(g,u,eb,x,out,hidden,sf,src,dst,bounds,desc,M,K,limit);return hipGetLastError();
}

#include "/home/llm-server/.cache/ds41-runs/iq2-k256-compressed-lds-compile-v1/fixture.inc"
