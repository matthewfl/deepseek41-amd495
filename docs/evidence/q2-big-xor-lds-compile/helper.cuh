template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DH_F16 = false, bool LOW_RESIDUAL = false, typename XRowFn, typename DRowFn>
__device__ __forceinline__ void q2_xor_tile_gemm(const uint8_t * __restrict__ Wbase, const size_t wrow_bytes, const int a_rows,
        const uint16_t * __restrict__ Xh, const int K, XRowFn xrow, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, DRowFn drow, const int m0,
        const int n_cols, uint16_t * As, uint16_t * Bs,
        const uint8_t *native_scales = nullptr, const uint16_t *Xlo = nullptr, uint16_t *BsLo = nullptr) {
    static_assert(BM==128 && BN==128 && WTM==32 && WTN==64 && WTYPE==42 && !LOW_RESIDUAL);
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
                    uint16_t values[2][4];
#pragma unroll
                    for (int j=0;j<4;++j) {
                        const uint8_t q=q2_q[i]>>(8*j);
#pragma unroll
                        for(int h=0;h<2;++h) {
                            const uint8_t scale=q2_scales[i]>>(8*h);
                            const int shift=4*(weight_ks&1)+2*h;
                            values[h][j]=q4x_f2bf(dall*(scale&0xF)*((q>>shift)&3)-dmin*(scale>>4));
                        }
                    }
                    const uint2 h0=make_uint2(uint32_t(values[0][0])|uint32_t(values[0][1])<<16,uint32_t(values[0][2])|uint32_t(values[0][3])<<16);
                    const uint2 h1=make_uint2(uint32_t(values[1][0])|uint32_t(values[1][1])<<16,uint32_t(values[1][2])|uint32_t(values[1][3])<<16);
                    const bool swap=row&1;
                    const uint2 low=swap?h1:h0, high=swap?h0:h1;
                    const int base=(q2_xor_offset(row,(tid&7)*4)&~32);
                    *reinterpret_cast<uint2*>(As+base)=low;
                    *reinterpret_cast<uint2*>(As+base+32)=high;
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
                    for (int j = 0; j < 8; ++j) As[row * 64 + (tid & 1) * 32 + il * 8 + j] = q4x_f2bf(d * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f));
                }
            }
        } else
#endif
        if constexpr (WTYPE == -4) mmb_load_native_fp4_tile<BM>(Wbase, native_scales, a_rows, weight_ks, K, As);
        else if constexpr (WTYPE >= 32 && WTYPE != 32 + GGML_TYPE_Q5_1) mmb_load_quant_tile<WTYPE, BM, 64>(Wbase, wrow_bytes, a_rows, weight_ks, As);
        if constexpr (Q51_SPLIT) {
            const uint32_t w[6] = {a0[0].x, a0[0].y, a0[0].z, a0[0].w, a2[0], a3[0].x};
            mmb_dq_q51_one(w, (uint32_t *)(As + (tid >> 1) * 64) + 16 * (tid & 1));
        } else
#pragma unroll
        for (int i = 0; i < A_ITEMS; ++i) { const int row = tid + i * MMB_NT; if (row < BM) {
            if constexpr (WTYPE == 0) mmb_dq_row36(a0[i], a1[i], a2[i], (uint32_t *)(As + row * 64));
            else if constexpr (WTYPE == 1) mmb_dq_row68(a0[i], a1[i], a3[i], a4[i], a2[i], (uint32_t *)(As + row * 64));
            else if constexpr (WTYPE == 32 + GGML_TYPE_Q5_1) mmb_dq_q51_pair(a0[i], a1[i], a3[i], (uint32_t *)(As + row * 64));
            else if constexpr (WTYPE == 2) { uint4 * d = (uint4 *)(As + row * 64); d[0] = a0[i]; d[1] = a1[i]; d[2] = a3[i]; d[3] = a4[i]; d[4] = a5[i]; d[5] = a6[i]; d[6] = a7[i]; d[7] = a8[i]; } } }
#pragma unroll
        for (int i = 0; i < B_ITEMS; ++i) { const int c = tid + i * MMB_NT; *(uint4 *)(Bs + q2_xor_offset(c >> 3,(c & 7)*8)) = bst[i]; if constexpr (LOW_RESIDUAL) *(uint4 *)(BsLo + (c >> 3) * 64 + (c & 7) * 8) = bst_lo[i]; }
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
            for (int i = 0; i < TM; ++i) { const int row = wm * WTM + i * 16 + r; const uint16_t * p = As + q2_xor_offset(row,kk); const uint16_t * p1 = As + q2_xor_offset(row,kk+8);
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)p1; a[i] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1}); }
#pragma unroll
            for (int j = 0; j < TN; ++j) { if constexpr (TAIL) { if (!jact[j]) continue; } const int row = wn * WTN + j * 16 + r; const uint16_t * p = Bs + q2_xor_offset(row,kk); const uint16_t * p1 = Bs + q2_xor_offset(row,kk+8);
                const uint4 v0 = *(const uint4 *)p, v1 = *(const uint4 *)p1; b[j] = __builtin_bit_cast(v16s, (uint4[2]){v0, v1});
                if constexpr (LOW_RESIDUAL) { const uint16_t *lo = BsLo + (wn * WTN + j * 16 + r) * 64 + kk;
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
    float * stg = (float *)((BN * 64 * 2 >= MMB_NT / 32 * 1024) ? Bs : As) + wave * 256;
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
