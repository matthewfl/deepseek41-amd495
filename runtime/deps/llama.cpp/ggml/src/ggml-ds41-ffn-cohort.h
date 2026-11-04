#pragma once
// Explicit numerical/capture contract installed only by a graph constructor
// after typed cohort-owner admission. Shapes alone do not authenticate an owner.
// src8: I64[4,local_rows] scheduler identities; src9: I64[journal_words,N]
// ALL N cumulative post-row images. op_params[2] is the global first row.
#define GGML_DS41_FFN_COHORT_TAG_PARAM 3
#define GGML_DS41_FFN_COHORT_ROWS_PARAM 4
#define GGML_DS41_FFN_COHORT_TAG 0x4346464e
#define GGML_DS41_FFN_COHORT_MAX_ROWS 12
#define GGML_DS41_FFN_COHORT_MAX_ROUTES 72
#include <stddef.h>
// Exactly matches the wide numerical workspace plus expanded input/contribution
// rows. Shared C sizing metadata; no pointer materialization or journal policy.
static inline size_t ggml_ds41_ffn_cohort_scratch_bytes(int dim,int inter,int used,int rows) {
    if(dim<256||dim>8192||dim%256||inter<256||inter>8192||inter%256||
       used<1||used>GGML_DS41_FFN_COHORT_MAX_ROUTES||rows<1||rows>GGML_DS41_FFN_COHORT_MAX_ROWS||
       used*rows>GGML_DS41_FFN_COHORT_MAX_ROUTES)return 0;
    const size_t routes=(size_t)used*rows;
    const size_t workspace=routes*dim/32*36 + routes*inter/32*36 +
        3*routes*inter*4 + 6*routes*8 + routes*dim*2 + 2*routes*inter*2 + routes*dim*2;
    return ((workspace+255)/256)*256 + 2*routes*dim*4;
}
