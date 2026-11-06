#pragma once
#include "ggml.h"
#include <algorithm>
#include <cstdint>
// Graph-only equivalent of the chronological per-row CAST+CPY tail commit.
// Caller must expand any prior-ring snapshot BEFORE invoking this helper.
// Source and ring must be disjoint; the caller retains both through compute.
// Existing raw_write_rows/set_rows paths do not use this helper.
inline bool ds41_build_raw_ring_tail_spans(ggml_context *ctx,ggml_cgraph *graph,
        ggml_tensor *kv,ggml_tensor *ring,int64_t first_position,int rows,int capacity) {
    if(!ctx||!graph||!kv||!ring||first_position<0||rows<=0||capacity<=0||
       kv->type!=GGML_TYPE_F32||ring->type!=GGML_TYPE_F16||kv->ne[0]!=ring->ne[0]||
       kv->ne[1]<rows||ring->ne[1]!=capacity||kv->ne[2]!=1||kv->ne[3]!=1||
       ring->ne[2]!=1||ring->ne[3]!=1||kv->nb[0]!=sizeof(float)||ring->nb[0]!=2)
        return false;
    const int count=std::min(rows,capacity),first=rows-count;
    // Modular addition avoids overflowing the absolute position.
    const int slot=int((first_position%capacity+first%capacity)%capacity);
    const int tail=std::min(count,capacity-slot);
    auto span=[&](int srcrow,int dstrow,int n) {
        auto *src=ggml_view_2d(ctx,kv,kv->ne[0],n,kv->nb[1],size_t(srcrow)*kv->nb[1]);
        auto *dst=ggml_view_2d(ctx,ring,ring->ne[0],n,ring->nb[1],size_t(dstrow)*ring->nb[1]);
        ggml_build_forward_expand(graph,ggml_cpy(ctx,ggml_cast(ctx,src,GGML_TYPE_F16),dst));
    };
    span(first,slot,tail);
    if(tail<count)span(first+tail,0,count-tail);
    return true;
}
