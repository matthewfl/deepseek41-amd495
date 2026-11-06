template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DH_F16 = false>
__global__ void __launch_bounds__(MMB_NT, 2)
q2_xor_routed_kernel(const uint8_t * __restrict__ W, const void * const * __restrict__ expert_pointers, const size_t expert_bytes, const uint16_t * __restrict__ Xh, float * __restrict__ D,
        uint16_t * __restrict__ Dh, const bool store_f32,
        const int32_t * __restrict__ ids_src, const int32_t * __restrict__ ids_dst, const int32_t * __restrict__ bounds,
        const uint32_t * __restrict__ desc, const int M, const int K,
        const uint8_t *formats = nullptr) {
    __shared__ __align__(16) uint16_t As[BM * 64];
    __shared__ __align__(16) uint16_t Bs[BN * 64];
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
    q2_xor_tile_gemm<BM, BN, WTM, WTN, WTYPE, true, DH_F16>(expert_weight + (size_t)m0 * wrow_bytes, wrow_bytes, M - m0, Xh, K,
        [&](int i) { return (i < cnt) ? ids_src[r0 + i] : -1; }, D, Dh, store_f32, M, [&](int i) { return (i < cnt) ? ids_dst[r0 + i] : -1; }, m0, cnt, As, Bs);
}
