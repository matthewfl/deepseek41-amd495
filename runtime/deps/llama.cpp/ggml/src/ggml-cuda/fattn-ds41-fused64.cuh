#pragma once
// SPDX-License-Identifier: MIT
// Copyright (c) 2026 asf0; derived from libstrix ecdd961291f8bc15ff62d239afd409ef3d42713c.
// Private opt-in DS41 adaptation: F16 inputs/P, F32 score partials and output.
// See fattn-ds41-fused64.LICENSE. No allocation or model-state ownership here.
// SPDX-License-Identifier: MIT
// Shared gfx1151 (RDNA3.5, wave32) device helpers.


#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

namespace ds41_fused64_detail {

constexpr int kWave = 32;

// Control words, from the RDNA3.5 ISA encodings.
// DPP quad_perm: lane i of each quad reads lane sel[i] of the same quad.
constexpr int dpp_quad_perm(int s0, int s1, int s2, int s3) {
  return s0 | (s1 << 2) | (s2 << 4) | (s3 << 6);
}
// ds_swizzle bitmask mode (offset bit 15 clear): within each group of 32
// lanes, lane i reads lane ((i & and_mask) | or_mask) ^ xor_mask.
constexpr int swizzle_bitmask(int and_mask, int or_mask, int xor_mask) {
  return and_mask | (or_mask << 5) | (xor_mask << 10);
}
// v_permlanex16 lane selects: lane i reads lane sel_i of the other 16-lane
// half; packed 4 bits per lane, lanes 0-7 in the low word.
constexpr unsigned permlane_identity_lo = 0x76543210u;
constexpr unsigned permlane_identity_hi = 0xfedcba98u;

// x from lane (lane ^ stride) of the wave, as __shfl_xor(x, stride, 32), but
// without ds_bpermute's LDS round trip for the power-of-two strides: strides
// 1 and 2 stay inside a quad (DPP), 4 and 8 inside 32 lanes (swizzle), and
// 16 swaps the two halves (permlanex16 with identity selects).
__device__ __forceinline__ int xor_shuffle_b32(int x, int stride) {
  constexpr int kAllRows = 0xf, kAllBanks = 0xf, kAllLanes = 0x1f;
  if (stride == 1)
    return __builtin_amdgcn_mov_dpp(x, dpp_quad_perm(1, 0, 3, 2), kAllRows,
                                    kAllBanks, false);
  if (stride == 2)
    return __builtin_amdgcn_mov_dpp(x, dpp_quad_perm(2, 3, 0, 1), kAllRows,
                                    kAllBanks, false);
  if (stride == 4)
    return __builtin_amdgcn_ds_swizzle(x, swizzle_bitmask(kAllLanes, 0, 4));
  if (stride == 8)
    return __builtin_amdgcn_ds_swizzle(x, swizzle_bitmask(kAllLanes, 0, 8));
  if (stride == 16)
    return __builtin_amdgcn_permlanex16(x, x, permlane_identity_lo,
                                        permlane_identity_hi, false, false);
  return __shfl_xor(x, stride, kWave);
}

__device__ __forceinline__ float xor_shuffle_f32(float x, int stride) {
  return __int_as_float(xor_shuffle_b32(__float_as_int(x), stride));
}

// Sum over aligned groups of `Width` lanes (a power of two <= 32).
template <int Width = kWave>
__device__ __forceinline__ float group_sum(float x) {
#pragma unroll
  for (int s = Width / 2; s >= 1; s >>= 1) x += xor_shuffle_f32(x, s);
  return x;
}

// Max over aligned groups of `Width` lanes (a power of two <= 32).
template <int Width = kWave>
__device__ __forceinline__ float group_max(float x) {
#pragma unroll
  for (int s = Width / 2; s >= 1; s >>= 1) x = fmaxf(x, xor_shuffle_f32(x, s));
  return x;
}

// Workgroup barrier for LDS hand-offs. In WGP mode a workgroup's waves span
// both CUs, whose LDS queues are not ordered, and the compiler may drop the
// s_waitcnt it places before __syncthreads()'s s_barrier
// (llvm/llvm-project#220357), so a read after the barrier can overtake
// another wave's LDS store. The wait is therefore written out explicitly,
// between release/acquire fences that keep the compiler from moving LDS
// accesses across it.
// gfx11 s_waitcnt simm16: expcnt [2:0], lgkmcnt [9:4], vmcnt [15:10]; a field
// at its maximum does not wait on that counter.
constexpr int gfx11_waitcnt(int vmcnt, int expcnt, int lgkmcnt) {
  return expcnt | (lgkmcnt << 4) | (vmcnt << 10);
}

__device__ __forceinline__ void barrier() {
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
  __builtin_amdgcn_s_waitcnt(gfx11_waitcnt(0x3f, 0x7, 0));  // lgkmcnt(0) only
  __builtin_amdgcn_s_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

__device__ __forceinline__ float bf16_lo(uint32_t p) {
  return __uint_as_float(p << 16);
}
__device__ __forceinline__ float bf16_hi(uint32_t p) {
  return __uint_as_float(p & 0xffff0000u);
}

// Round-to-nearest-even fp32 -> bf16, left in the high half of the word.
__device__ __forceinline__ uint32_t round_bf16_hi(float x) {
  const uint32_t a = __float_as_uint(x);
  return a + 0x7fffu + ((a >> 16) & 1u);
}

// Round-to-nearest-even fp32 -> bf16 pair; gfx1151 has no packed bf16 convert.
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
  uint32_t a = __float_as_uint(lo), b = __float_as_uint(hi);
  a += 0x7fffu + ((a >> 16) & 1u);
  b += 0x7fffu + ((b >> 16) & 1u);
  return __builtin_amdgcn_perm(b, a, 0x07060302u);
}

// Recurrent state (GDN): fp32 or bf16, four values at a time. vLLM's
// --mamba-ssm-cache-dtype picks which, and the state is every GDN layer's
// dominant traffic at decode, so both dtypes have to be native here.
template <typename StateT>
__device__ __forceinline__ float4 load_state4(const StateT* s);
template <>
__device__ __forceinline__ float4 load_state4<float>(const float* s) {
  return *reinterpret_cast<const float4*>(s);
}
template <>
__device__ __forceinline__ float4 load_state4<uint16_t>(const uint16_t* s) {
  const uint2 w = *reinterpret_cast<const uint2*>(s);
  return make_float4(bf16_lo(w.x), bf16_hi(w.x), bf16_lo(w.y), bf16_hi(w.y));
}
template <typename StateT>
__device__ __forceinline__ void store_state4(StateT* s, float4 v);
template <>
__device__ __forceinline__ void store_state4<float>(float* s, float4 v) {
  *reinterpret_cast<float4*>(s) = v;
}
template <>
__device__ __forceinline__ void store_state4<uint16_t>(uint16_t* s, float4 v) {
  *reinterpret_cast<uint2*>(s) =
      make_uint2(pack_bf16x2(v.x, v.y), pack_bf16x2(v.z, v.w));
}

// 8 signed int8 (two packed words) -> 8 bf16, without the scale: |v| <= 127 is
// exact in bf16, so a caller that has one scale for a whole key (int8 KV
// per-token-head) can fold it into the score and the P fragment instead of
// multiplying every element here.
__device__ __forceinline__ void q8x8_to_bf16(uint32_t a, uint32_t b,
                                             uint32_t (&o)[4]) {
  // Bias the bytes to unsigned (one xor per word) so each converts with a
  // single v_cvt_f32_ubyteN; the results are small integers, exact in bf16,
  // so the pair takes the high halves directly (no rounding). ~2.5 VALU ops
  // per byte instead of ~4.5 - the widening was the int8 prefill's largest
  // VALU cost.
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t w = (i ? b : a) ^ 0x80808080u;
    const float f0 = static_cast<float>(w & 0xffu) - 128.f;
    const float f1 = static_cast<float>((w >> 8) & 0xffu) - 128.f;
    const float f2 = static_cast<float>((w >> 16) & 0xffu) - 128.f;
    const float f3 = static_cast<float>(w >> 24) - 128.f;
    o[2 * i] = __builtin_amdgcn_perm(__float_as_uint(f1), __float_as_uint(f0), 0x07060302u);
    o[2 * i + 1] =
        __builtin_amdgcn_perm(__float_as_uint(f3), __float_as_uint(f2), 0x07060302u);
  }
}

// 8 signed int8 (two packed words) -> 8 fp16, without the scale. fp16 has
// the exponent of 1024 + u for every u in 0..255, so the biased byte u = x+128
// drops straight into a mantissa: one v_perm builds two 0x64uu halves (=1024+u)
// and one packed subtract of 1152 leaves x, exact. ~1 VALU op per byte where
// the bf16 route needs a convert per byte.
__device__ __forceinline__ void q8x8_to_f16(uint32_t a, uint32_t b, uint32_t (&o)[4]) {
  typedef _Float16 h2 __attribute__((ext_vector_type(2)));
  const h2 bias = {static_cast<_Float16>(1152.f), static_cast<_Float16>(1152.f)};
#pragma unroll
  for (int i = 0; i < 2; ++i) {
    const uint32_t w = (i ? b : a) ^ 0x80808080u;
    const uint32_t p0 = __builtin_amdgcn_perm(0x64646464u, w, 0x04010400u);
    const uint32_t p1 = __builtin_amdgcn_perm(0x64646464u, w, 0x04030402u);
    o[2 * i] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, p0) - bias);
    o[2 * i + 1] = __builtin_bit_cast(uint32_t, __builtin_bit_cast(h2, p1) - bias);
  }
}

// fp32 -> fp16 bits in the low half of the word (round to nearest even).
__device__ __forceinline__ uint32_t f16_bits(float x) {
  return __builtin_bit_cast(uint16_t, static_cast<_Float16>(x));
}

}  // namespace ds41_fused64_detail

namespace ds41_fused64_detail {

// gfx11 wave32 WMMA, 16x16x16, D = A * B^T + C with both operands K-major:
//  - A fragment: lane l holds A[l % 16][0..15] (16 bf16); lanes 16-31 repeat
//    lanes 0-15.
//  - B fragment: lane l holds B[l % 16][0..15], same replication.
//  - C/D fragment: element e of lane l is D[2 * e + l / 16][l % 16].
typedef short bf16x16 __attribute__((ext_vector_type(16)));
typedef float f32x8 __attribute__((ext_vector_type(8)));

__device__ __forceinline__ f32x8 wmma_bf16(bf16x16 a, bf16x16 b, f32x8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a, b, c);
}

// The same WMMA on fp16 operands; the fragments keep the 16-bit `short`
// containers (and load_frag_bf16), only the instruction reads them as fp16.
typedef _Float16 f16x16 __attribute__((ext_vector_type(16)));
__device__ __forceinline__ f32x8 wmma_f16(bf16x16 a, bf16x16 b, f32x8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(__builtin_bit_cast(f16x16, a),
                                                    __builtin_bit_cast(f16x16, b), c);
}

// Loads row (lane % 16) of a K-major 16x16 tile starting at `base` with row
// pitch `ld` elements; 32-byte aligned rows give two 16-byte loads.
__device__ __forceinline__ bf16x16 load_frag_bf16(const uint16_t* base,
                                                  int64_t ld, int lane) {
  const uint4* p = reinterpret_cast<const uint4*>(base + (lane % 16) * ld);
  const uint4 lo = p[0], hi = p[1];
  bf16x16 f;
  const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    f[2 * i] = static_cast<short>(w[i] & 0xffffu);
    f[2 * i + 1] = static_cast<short>(w[i] >> 16);
  }
  return f;
}

__device__ __forceinline__ int acc_row(int e, int lane) {
  return 2 * e + lane / 16;
}
__device__ __forceinline__ int acc_col(int lane) { return lane % 16; }

}  // namespace ds41_fused64_detail

namespace ds41_prefill_fused64 {
using namespace ds41_fused64_detail;
__global__ __launch_bounds__(512,1) void kernel(float*out,const uint16_t*q,const uint16_t*kc,
 const int32_t*uni,const int32_t*ulen,const int32_t*bt,int rows,int nkv,float scale_log2,const float*sinks){
 const int64_t u_cap=512,sq_t=512,sq_h=int64_t(rows)*512,so_t=64*512,so_h=512;
  constexpr int D=512,BN=16,ROWS=1;constexpr bool F16=true;using XT=float;
  constexpr int kHalf = 128, W = D / kHalf;  // waves per head group
  constexpr int HG = 4;                  // head groups of 4 heads
  constexpr int HPB = 4;       // wave pairs
  constexpr int kThreads = HPB * W * kWave;
  constexpr int kPK = D + 8;    // K tile [key][d] pitch
  constexpr int kPV = BN + 8;   // V^T tile [d][key] pitch
  constexpr int NS = BN / 16;
  __shared__ __attribute__((aligned(16))) uint16_t s_k[BN * kPK];
  __shared__ __attribute__((aligned(16))) uint16_t s_vt[D * kPV];
  // Cross-wave partial scores stay F32, including the log2 scaling.
  // No reduced-precision partial-score shortcut.
  __shared__ XT s_x[W * HPB][NS][kWave][8];
  __shared__ uint16_t s_valid[BN];


  const int group = blockIdx.x;
  const int tid = threadIdx.x, lane = tid % kWave, wave = tid / kWave;
  const int pair = wave / W, half = wave % W, lo = lane % 16, hi = lane / 16;
  // Single query, column lo is head pair*16+lo; all64 heads in one CTA.
  // All64 heads share the same latent KV rows within this CTA.
  const int r = 0;
  const int row = group * ROWS + r;
  const bool row_ok = row < rows;
  const int safe_row = row_ok ? row : rows - 1;
  const int h = pair * 16 + lo;
  const int raw_first=bt[group*4],raw_count=min(128,max(0,bt[group*4+1]-raw_first+1));
  const int n_keys = raw_count + min(512,max(0,ulen[group]));
  const int32_t* guni = uni + int64_t(group) * u_cap;


  bf16x16 qf[kHalf / 16];
  {
    const uint16_t* qrow = q + int64_t(safe_row) * sq_t + h * sq_h + half * kHalf;
#pragma unroll
    for (int kk = 0; kk < kHalf / 16; ++kk) {
      qf[kk] = load_frag_bf16(qrow + kk * 16, 0, 0);

    }
  }
  f32x8 o_acc[kHalf / 16];
#pragma unroll
  for (int i = 0; i < kHalf / 16; ++i) o_acc[i] = f32x8{};
  float m_run = sinks[h] * 1.4426950408889634f, l_run = 1.f;
  // bf16 rounds into the high half of each word, fp16 into the low half.
  const uint32_t p_sel = F16 ? (hi ? 0x01000504u : 0x05040100u)
                            : (hi ? 0x03020706u : 0x07060302u);

  constexpr int kChunks = BN * D / 8;
  constexpr int kLoads = (kChunks + kThreads - 1) / kThreads;
  uint4 rk[kLoads];
  uint16_t rm[kLoads];
  auto fetch = [&](int k0) {
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int ch = tid + i * kThreads;
      uint4 xk = {}, xv = {};
      uint16_t xm = 0;
      if (ch < kChunks) {
        const int koff = ch % BN, kd = (ch / BN) * 8;
        const int voff = ch % BN, vd = (ch / BN) * 8;
        const int ki = k0 + koff, vi = k0 + voff;
        if (ki < n_keys) {
          const int t = ki<raw_count ? raw_first+ki : guni[ki-raw_count];
          // F16: dense compact fp16 row; else the paged bf16 cache.
          if(t>=0&&t<nkv){
            const int64_t a=int64_t(t)*512+kd;
            xk=*reinterpret_cast<const uint4*>(kc+a);
            xm=1;
          }
        }

      }
      rk[i] = xk;

      rm[i] = xm;
    }
  };

  const int n_steps = (n_keys + BN - 1) / BN;
  if (n_steps > 0) fetch(0);
  for (int step = 0; step < n_steps; ++step) {
    const int k0 = step * BN;
    barrier();  // previous step is done with s_k / s_vt / s_x / s_valid
#pragma unroll
    for (int i = 0; i < kLoads; ++i) {
      const int ch = tid + i * kThreads;
      if (ch < kChunks) {
        const int kkey = ch % BN, kd = (ch / BN) * 8;
        const int vkey = kkey, vd = kd;
        *reinterpret_cast<uint4*>(s_k + kkey * kPK + kd) = rk[i];
        if(kd==0)s_valid[kkey]=rm[i];

        const uint32_t w[4] = {rk[i].x, rk[i].y, rk[i].z, rk[i].w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          s_vt[(vd + 2 * e) * kPV + vkey] = static_cast<uint16_t>(w[e] & 0xffffu);
          s_vt[(vd + 2 * e + 1) * kPV + vkey] = static_cast<uint16_t>(w[e] >> 16);
        }
      }
    }
    barrier();
    if (step + 1 < n_steps) fetch(k0 + BN);

    f32x8 s[NS];
#pragma unroll
    for (int j = 0; j < NS; ++j) {
      s[j] = f32x8{};
      bf16x16 kf = load_frag_bf16(s_k + j * 16 * kPK + half * kHalf, kPK, lane);
#pragma unroll
      for (int kk = 0; kk < kHalf / 16 - 1; ++kk) {
        const bf16x16 next_kf = load_frag_bf16(
            s_k + j * 16 * kPK + half * kHalf + (kk + 1) * 16, kPK, lane);
        __builtin_amdgcn_sched_barrier(0); // Issue next LDS fragment before current matrix work.
        s[j] = wmma_f16(kf, qf[kk], s[j]);
        __builtin_amdgcn_sched_barrier(0);
        kf = next_kf;
      }
      s[j] = wmma_f16(kf, qf[kHalf / 16 - 1], s[j]);
      __builtin_amdgcn_sched_barrier(0);
#pragma unroll
      for (int e = 0; e < 8; ++e) s[j][e] *= scale_log2;
    }
#pragma unroll
    for (int j = 0; j < NS; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) s_x[wave][j][lane][e] = static_cast<XT>(s[j][e]);
    barrier();

    // Element e of subtile j is union entry k0 + 16 j + 2 e + hi.
    float m_loc = -INFINITY;
#pragma unroll
    for (int j = 0; j < NS; ++j)
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const int kloc = 16 * j + 2 * e + hi;
        float v = s[j][e];
#pragma unroll
        for (int o = 1; o < W; ++o)
          v += static_cast<float>(s_x[pair * W + (half + o) % W][j][lane][e]);
        const bool seen =
            row_ok && k0 + kloc < n_keys && s_valid[kloc];
        s[j][e] = seen ? v : -INFINITY;
        m_loc = fmaxf(m_loc, s[j][e]);
      }
    m_loc = fmaxf(m_loc, xor_shuffle_f32(m_loc, 16));
    const float m_new = fmaxf(m_run, m_loc);
    const float m_ref = m_new == -INFINITY ? 0.f : m_new;
    const float alpha = __builtin_amdgcn_exp2f(m_run - m_ref);
    if (__any(alpha != 1.f)) {
#pragma unroll
      for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
        for (int e = 0; e < 8; ++e) o_acc[dt][e] *= alpha;
    }
    float l_loc = 0.f;
#pragma unroll
    for (int j = 0; j < NS; ++j) {
      bf16x16 pf;
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const float p = __builtin_amdgcn_exp2f(s[j][e] - m_ref);
        l_loc += p;
        const uint32_t mine = F16 ? f16_bits(p) : round_bf16_hi(p);
        const uint32_t other = __float_as_uint(xor_shuffle_f32(__uint_as_float(mine), 16));
        const uint32_t pk = __builtin_amdgcn_perm(other, mine, p_sel);
        pf[2 * e] = static_cast<short>(pk & 0xffffu);
        pf[2 * e + 1] = static_cast<short>(pk >> 16);
      }
      bf16x16 vf = load_frag_bf16(s_vt + half * kHalf * kPV + j * 16, kPV, lane);
#pragma unroll
      for (int dt = 0; dt < kHalf / 16 - 1; ++dt) {
        const bf16x16 next_vf = load_frag_bf16(
            s_vt + (half * kHalf + (dt + 1) * 16) * kPV + j * 16, kPV, lane);
        __builtin_amdgcn_sched_barrier(0); // Issue next LDS fragment before current matrix work.
        o_acc[dt] = wmma_f16(vf, pf, o_acc[dt]);
        __builtin_amdgcn_sched_barrier(0);
        vf = next_vf;
      }
      o_acc[kHalf / 16 - 1] = wmma_f16(vf, pf, o_acc[kHalf / 16 - 1]);
      __builtin_amdgcn_sched_barrier(0);
    }
    l_loc += xor_shuffle_f32(l_loc, 16);
    l_run = l_run * alpha + l_loc;
    m_run = m_new;
  }

  // O^T[d][column lo]: element e of tile dt is d = dt*16 + 2e + hi. A row
  // that selected nothing gets zeros, like the Triton kernel.
  if (row_ok) {
    const float inv = l_run > 0.f ? 1.f / l_run : 0.f;
    float* orow = out + int64_t(row) * so_t + h * so_h + half * kHalf;
#pragma unroll
    for (int dt = 0; dt < kHalf / 16; ++dt)
#pragma unroll
      for (int e = 0; e < 8; ++e)
        orow[dt * 16 + 2 * e + hi] =
            o_acc[dt][e] * inv;
  }
}



__global__ void inverse_rope(float*out,const float*coeff,int rows){
 const size_t pair=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
 if(pair>=size_t(rows)*64*32)return;
 const int token=pair/(64*32),head=(pair/32)%64,j=pair%32;
 float*dst=out+(size_t(token)*64+head)*512+448+2*j;
 const float a=dst[0],b=dst[1],c=coeff[size_t(token)*64+2*j],s=coeff[size_t(token)*64+2*j+1];
 dst[0]=a*c-b*s;dst[1]=a*s+b*c;
}
} // namespace ds41_prefill_fused64
