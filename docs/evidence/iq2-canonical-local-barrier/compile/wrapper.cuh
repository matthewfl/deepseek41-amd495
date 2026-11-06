template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DS4 = false>
__global__ void __launch_bounds__(MMB_NT, (DS4 && BM == 128 ? 1 : 2))
mmb_local_barrier_routed_glu_kernel(const uint8_t * __restrict__ Wg, const uint8_t * __restrict__ Wu,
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
    mmb_local_barrier_tile_gemm_glu<BM, BN, WTM, WTN, WTYPE, true, DS4, true>(gate_weight + (size_t)m0 * wrow_bytes, up_weight + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (i < cnt) ? ids_src[r0 + i] : -1; }, D, Dh, store_f32, M, [&](int i) { return (i < cnt) ? ids_dst[r0 + i] : -1; }, m0, cnt, Ag, Au, Bs, limit);
}

