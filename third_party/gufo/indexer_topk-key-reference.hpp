__device__ __forceinline__ static bool topk_score_better(float av, uint32_t ai,
                                                         float bv,
                                                         uint32_t bi) {
  return av > bv || (av == bv && ai < bi);
}

__device__ __forceinline__ static uint32_t topk_float_ordered_key(float v) {
  uint32_t u = __float_as_uint(v);
  // Match the numeric comparator: +0 and -0 tie, then lower index wins.
  if ((u & 0x7fffffffu) == 0u)
    u = 0u;
  return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

__device__ __forceinline__ static uint64_t topk_pack_key(float v,
                                                         uint32_t idx) {
  return ((uint64_t)topk_float_ordered_key(v) << 32u) |
         (uint64_t)(0xffffffffu - idx);
}

