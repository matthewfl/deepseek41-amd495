#pragma once
// Explicit numerical/capture contract installed only by a graph constructor
// after typed cohort-owner admission. Shapes alone do not authenticate an owner.
// src8: I64[GGML_DS41_SAMPLE_ROW_WORDS,local_rows] scheduler identities; src9: I64[journal_words,N]
// ALL N cumulative post-row images. op_params[2] is the global first row.
// Four identity words plus an explicit immutable serving profile. Shared with C graph constructors.
#define GGML_DS41_SAMPLE_ROW_WORDS 5
#define GGML_DS41_FFN_PROFILE_EXPERTS_PARAM 5
// Optional owner-side compact demand metadata. Layer is encoded as index+1;
// zero disables sampling. These do not alter numerical dispatch or journals.
#define GGML_DS41_FFN_DEMAND_LAYER_PARAM 6
#define GGML_DS41_FFN_DEMAND_FIRST_ROW_PARAM 7
#define GGML_DS41_FFN_COHORT_TAG_PARAM 3
#define GGML_DS41_FFN_COHORT_ROWS_PARAM 4
#define GGML_DS41_FFN_COHORT_TAG 0x4346464e
#define GGML_DS41_FFN_COHORT_MAX_ROWS 12
#define GGML_DS41_FFN_COHORT_MAX_ROUTES 72
#include <stddef.h>
#define GGML_DS41_FFN_COHORT_MAX_EXPERTS 4096
#define GGML_DS41_FFN_COHORT_MAX_GROUPS (GGML_DS41_FFN_COHORT_MAX_ROUTES/2)
#define GGML_DS41_FFN_COHORT_GROUP_BYTES 20
// Numeric grouping is only selected for typed local q8..q12 operators.
static inline size_t ggml_ds41_ffn_cohort_group_bytes(int rows) {
    return rows>=8 && rows<=12 ?
        GGML_DS41_FFN_COHORT_MAX_GROUPS*GGML_DS41_FFN_COHORT_GROUP_BYTES +
        GGML_DS41_FFN_COHORT_MAX_ROUTES*sizeof(int) : 0;
}
// Wide numerical workspace plus expanded input/contribution rows and the
// bounded grouping descriptors/fallback map. Shared C sizing metadata, also used
// for no-payload graph plans; no pointer materialization or journal policy.
static inline size_t ggml_ds41_ffn_cohort_scratch_bytes(int dim,int inter,int used,int rows) {
    if(dim<256||dim>8192||dim%256||inter<256||inter>8192||inter%256||
       used<1||used>GGML_DS41_FFN_COHORT_MAX_ROUTES||rows<1||rows>GGML_DS41_FFN_COHORT_MAX_ROWS||
       used*rows>GGML_DS41_FFN_COHORT_MAX_ROUTES)return 0;
    const size_t routes=(size_t)used*rows;
    const size_t workspace=routes*dim/32*36 + routes*inter/32*36 +
        3*routes*inter*4 + 6*routes*8 + routes*dim*2 + 2*routes*inter*2 + routes*dim*2;
    const size_t numeric=((workspace+255)/256)*256 + 2*routes*dim*4;
    return ggml_ds41_ffn_cohort_group_bytes(rows) ?
        ((numeric+255)/256)*256 + ggml_ds41_ffn_cohort_group_bytes(rows) : numeric;
}

// Profile-aware numerical workspace: existing wide mixed scratch, expanded
// inputs, route contributions, then a bounded mapped-ID array. No host readback.
struct ggml_ds41_profiled_layout {
    size_t expanded, contributions, selected, bytes;
};
static inline struct ggml_ds41_profiled_layout ggml_ds41_profiled_layout(
        int dim,int inter,int used,int rows) {
    struct ggml_ds41_profiled_layout out={0,0,0,0};
    if(dim<256||dim>8192||dim%256||inter<256||inter>8192||inter%256||
       used<1||used>72||rows<1||rows>12||used*rows>72)return out;
    const size_t routes=(size_t)used*rows;
    const size_t workspace=routes*dim/32*36 + routes*inter/32*36 +
        3*routes*inter*4 + 6*routes*8 + routes*dim*2 + 2*routes*inter*2 + routes*dim*2;
    out.expanded=(workspace+255)/256*256;
    out.contributions=out.expanded+routes*dim*4;
    out.selected=(out.contributions+routes*dim*4+255)/256*256;
    out.bytes=out.selected+routes*4;
    return out;
}
