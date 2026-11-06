template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4, bool IQ2_SELECTOR = false, typename XRowFn, typename DRowFn>
__device__ __forceinline__ void mmb_global_raw_tile_gemm_glu(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu, const size_t wrow_bytes, const int a_rows,
        const uint16_t * __restrict__ Xh, const int K, XRowFn xrow, float * __restrict__ D, uint16_t * __restrict__ Dh, const bool store_f32, const int M, DRowFn drow, const int m0,
        const int n_cols, uint16_t * Ag, uint16_t * Au, uint16_t * Bs, const float limit,
        const uint8_t *gate_scales = nullptr, const uint8_t *up_scales = nullptr,
        const float *native_routing = nullptr) {
    static_assert(!IQ2_SELECTOR || (BM == 128 && BN == 128 && WTM == 32 && WTN == 64 &&
            WTYPE == 32 + GGML_TYPE_IQ2_XXS && TAIL && DS4), "qualified IQ2 selector geometry");
    static_assert(sizeof(half)==2 && __builtin_offsetof(block_iq2_xxs,d)==0);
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
                    const auto *g=(const block_iq2_xxs __attribute__((address_space(1))) *)(Wg+(size_t)row*wrow_bytes)+ks/4;
                    const auto *u=(const block_iq2_xxs __attribute__((address_space(1))) *)(Wu+(size_t)row*wrow_bytes)+ks/4;
                    const auto *qg=g->qs+4*ib,*qu=u->qs+4*ib;
                    iq2_g[i]=make_uint2(uint32_t(qg[0])|uint32_t(qg[1])<<16,uint32_t(qg[2])|uint32_t(qg[3])<<16);
                    iq2_u[i]=make_uint2(uint32_t(qu[0])|uint32_t(qu[1])<<16,uint32_t(qu[2])|uint32_t(qu[3])<<16);
                    // One IQ2 base half belongs to four K64 slices. Current Ag/Au are
                    // already in LDS when the next block's scales replace this cache.
                    if constexpr (IQ2_SELECTOR) {
                        if ((ks & 3) == 0) { iq2_gd[i]=__builtin_bit_cast(half,*(const uint16_t __attribute__((address_space(1))) *)g); iq2_ud[i]=__builtin_bit_cast(half,*(const uint16_t __attribute__((address_space(1))) *)u); }
                    } else { iq2_gd[i]=__builtin_bit_cast(half,*(const uint16_t __attribute__((address_space(1))) *)g); iq2_ud[i]=__builtin_bit_cast(half,*(const uint16_t __attribute__((address_space(1))) *)u); }
                } else {
                    iq2_g[i]=iq2_u[i]=make_uint2(0,0);
                    if constexpr (IQ2_SELECTOR) {
                        if ((ks & 3) == 0) { iq2_gd[i]=iq2_ud[i]=half(0); }
                    } else { iq2_gd[i]=iq2_ud[i]=half(0); }
                }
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
                        if constexpr (IQ2_SELECTOR) {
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
                        } else {
                        const uint8_t *grid=(const uint8_t *)(iq2xxs_grid+((q.x>>(8*il))&255));
                        const float d=float(scale)*(0.5f+(q.y>>28))*0.25f;
                        const uint8_t signs=ksigns_iq2xs[(q.y>>(7*il))&127];
#pragma unroll
                        for(int j=0;j<8;++j)dst[row*MMB_LDS_STRIDE+(tid&1)*32+il*8+j]=q4x_f2bf(d*grid[j]*(signs&kmask_iq2xs[j]?-1.f:1.f));
                        }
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
