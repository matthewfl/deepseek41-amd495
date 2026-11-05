#pragma once
#include "ggml.h"
#include <stddef.h>
#include <stdint.h>
// One provider allocation. Q is dead after QK; softmax subsequently writes P
// into that same range. Distinct kernel launches on one stream fence reuse.
struct ggml_ds41_prefill_two_pass_layout {
    size_t score, query, probability, denominator, bytes;
};
static inline struct ggml_ds41_prefill_two_pass_layout ggml_ds41_prefill_two_pass_layout(size_t tokens) {
    struct ggml_ds41_prefill_two_pass_layout v = {0,0,0,0,0};
    if (tokens != 1024 && tokens != 2048) return v;
    v.query = tokens*64*640*sizeof(float);
    v.probability = v.query;
    v.denominator = v.probability + tokens*64*640*sizeof(uint16_t);
    v.bytes = v.denominator + tokens*64*sizeof(float);
    return v;
}
// Structural eligibility only: caller ALSO validates the DS4 operator and
// gfx1151 device. Same predicate is used by execution and scratch admission.
// No payload reads, context reduction, capacity change or environment bypass.
static inline bool ggml_ds41_prefill_two_pass_eligible(const struct ggml_tensor *op) {
    if (!op || op->op != GGML_OP_FLASH_ATTN_EXT) return false;
    const struct ggml_tensor *q=op->src[0], *k=op->src[1], *v=op->src[2], *top=op->src[5];
    if (!q || !k || k!=v || !top || op->src[3] || op->src[6] || op->src[7] || op->src[8] || op->src[9]) return false;
    if (q->type!=GGML_TYPE_F32 || k->type!=GGML_TYPE_F16 || top->type!=GGML_TYPE_I32 ||
        op->type!=GGML_TYPE_F32 || q->nb[0]!=sizeof(float) || !ggml_is_contiguous(k) ||
        !ggml_is_contiguous(top) || !ggml_is_contiguous(op)) return false;
    const int64_t tokens=q->ne[1];
    if (tokens!=1024 && tokens!=2048) return false;
    if (q->ne[0]!=512 || q->ne[1]!=tokens || q->ne[2]!=64 || q->ne[3]!=1 ||
        k->ne[0]!=512 || k->ne[2]!=1 || k->ne[3]!=1 ||
        top->ne[0]!=512 || top->ne[1]!=tokens || top->ne[2]!=1 || top->ne[3]!=1 ||
        op->ne[0]!=512 || op->ne[1]!=64 || op->ne[2]!=tokens || op->ne[3]!=1) return false;
    const bool head_major=q->nb[1]==512*sizeof(float) && q->nb[2]==size_t(tokens)*512*sizeof(float);
    const bool token_major=q->nb[1]==64*512*sizeof(float) && q->nb[2]==512*sizeof(float);
    if (!head_major && !token_major) return false;
    const int raw=op->op_params[4];
    const uint32_t layout=(uint32_t)op->op_params[6], flags=(uint32_t)op->op_params[7];
    if (raw<tokens || k->ne[1]<int64_t(raw)+512 || op->op_params[5]!=-512 ||
        (layout>>16)!=128 || ((flags&0xffffu)!=1 && (flags&0xffffu)!=3) || !(flags>>16)) return false;
    const struct ggml_tensor *sink=op->src[4];
    return sink && (sink->type==GGML_TYPE_F32 && ggml_is_contiguous(sink) && ggml_nelements(sink)==64);
}
