#pragma once
#include <limits.h>
#include <stddef.h>
#include "ggml.h"

// Internal operator parameter reserved for the model-free tile-policy probe.
// Production leaves it zero. At 65--127 routes a BN128 tile replaces two
// BN64 tiles without increasing padded arithmetic or changing K order.
enum { GGML_DS41_BULK_TILE_POLICY_PARAM = 2, GGML_DS41_BULK_BIG_THRESHOLD = 65,
       GGML_DS41_BULK_EXPERT_POLICY_PARAM = 3,
       GGML_DS41_BULK_PROFILE_EXPERTS_PARAM = 4, GGML_DS41_BULK_PROFILE_PARAM = 5,
       GGML_DS41_BULK_ALLOW_IQ1 = 1, GGML_DS41_BULK_COMPACT_ONLY = 2 };
static inline int ggml_ds41_bulk_big_threshold(int requested) {
    return requested ? requested : GGML_DS41_BULK_BIG_THRESHOLD;
}

// Expert policy is internal dispatch metadata: bit0 admits ready IQ1 weights;
// bit1 guarantees compact-only descriptors and omits native FP8/FP4 work.
// Unsupported codecs produce visible NaNs instead of reusing scratch values.

// One graph-owned allocation. The same layout is used by graph construction,
// HIP dispatch and model-free ownership tests; no hidden persistent repacks.
struct ggml_ds41_bulk_workspace {
    size_t compact_input, native_input, hidden, native_hidden, routed;
    size_t ids_src, ids_dst, bounds, desc_big, desc_small, bytes, selected_ids;
    int big_tiles, small_tiles;
};
static inline size_t ggml_ds41_bulk_take(size_t *offset, size_t bytes) {
    const size_t result = (*offset + 15) & ~(size_t)15;
    *offset = result + bytes;
    return result;
}
static inline struct ggml_ds41_bulk_workspace ggml_ds41_bulk_layout(
        int dim, int inter, int routes, int tokens, int experts) {
    struct ggml_ds41_bulk_workspace w = {0};
    if (dim < 256 || dim > 8192 || dim % 256 || inter < 256 || inter > 8192 || inter % 256 ||
        routes < 1 || routes > 32 || tokens < 6 || tokens > 16384 || experts < routes || experts > 4096)
        return w;
    const size_t rows = (size_t)routes * tokens;
    if (rows * (size_t)(dim > inter ? dim : inter) > INT_MAX) return w;
    size_t n = 0;
    w.compact_input = ggml_ds41_bulk_take(&n, (size_t)tokens * dim * 2);
    w.native_input = ggml_ds41_bulk_take(&n, (size_t)tokens * dim * 2);
    w.hidden = ggml_ds41_bulk_take(&n, rows * inter * 2);
    w.native_hidden = ggml_ds41_bulk_take(&n, rows * inter * 2);
    w.routed = ggml_ds41_bulk_take(&n, rows * dim * 4);
    w.ids_src = ggml_ds41_bulk_take(&n, rows * 4);
    w.ids_dst = ggml_ds41_bulk_take(&n, rows * 4);
    w.bounds = ggml_ds41_bulk_take(&n, (size_t)(experts + 1) * 4);
    w.big_tiles = (int)(rows / 128) + experts + 1;
    w.small_tiles = experts * 2 + 1;
    w.desc_big = ggml_ds41_bulk_take(&n, (size_t)w.big_tiles * 4);
    w.desc_small = ggml_ds41_bulk_take(&n, (size_t)w.small_tiles * 4);
    w.bytes = (n + 15) & ~(size_t)15;
    return w;
}

// Only profiled operators append mapped IDs. Original bulk arena sizes and
// offsets remain unchanged. Descriptor grouping uses physical bank IDs while
// observation journals retain the original logical routing IDs.
static inline struct ggml_ds41_bulk_workspace ggml_ds41_bulk_profile_layout(
        int dim,int inter,int routes,int tokens,int logical_experts) {
    struct ggml_ds41_bulk_workspace w={0};
    if(logical_experts<routes || logical_experts>4096/3)return w;
    w=ggml_ds41_bulk_layout(dim,inter,routes,tokens,3*logical_experts);
    if(!w.bytes)return w;
    size_t n=w.bytes;
    w.selected_ids=ggml_ds41_bulk_take(&n,(size_t)routes*tokens*sizeof(int32_t));
    w.bytes=(n+15)&~(size_t)15;
    return w;
}
#ifdef __cplusplus
extern "C" {
#endif
// Internal graph factory; explicit bank ownership is supplied by the caller.
GGML_API struct ggml_tensor *ggml_ds41_bulk_profiled_ffn(
    struct ggml_context *ctx,struct ggml_tensor *input,struct ggml_tensor *ids,
    struct ggml_tensor *routing,struct ggml_tensor *pointers,struct ggml_tensor *formats,
    struct ggml_tensor *shared_out,int intermediate,float clamp,int experts,int profile);
#ifdef __cplusplus
}
#endif
