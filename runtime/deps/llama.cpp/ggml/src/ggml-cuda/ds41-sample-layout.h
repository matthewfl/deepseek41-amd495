#pragma once
#include <stdint.h>
#include "../ggml-ds41-ffn-cohort.h"
// Wire layout appended to each layer's I64 usage journal. Counts remain first.
// One CTA writes each record. Owner reads only a completed, stream-ordered D2H
// snapshot; it must never inspect these device bytes concurrently from CPU.
#define DS41_SAMPLE_MAGIC UINT64_C(0x4453343153414d50)
#define DS41_SAMPLE_SLOTS 2
#define DS41_SAMPLE_WIDTH 5120
#define DS41_SAMPLE_ROUTES 6
struct ds41_sample_record {
    uint64_t sequence, request_hash, position, precision_epoch;
    int32_t ids[DS41_SAMPLE_ROUTES];
    float routing[DS41_SAMPLE_ROUTES];
    uint8_t formats[DS41_SAMPLE_ROUTES];
    uint8_t reserved[2];
    float values[DS41_SAMPLE_WIDTH];
};
struct ds41_sample_tail {
    uint64_t magic, enabled, counter, request_hash, base_position, epoch;
    uint64_t cadence, dropped;
    ds41_sample_record records[DS41_SAMPLE_SLOTS];
};
static_assert(sizeof(ds41_sample_tail)%8==0,"journal I64 alignment");

// Trusted scheduler input. An invalid/padded row never changes usage or samples.
// Slot generation is folded into request_hash by the owner and retained here
// for validation; positions are absolute per sequence, never batch-relative.
#define DS41_SAMPLE_MAX_ROWS 5
struct ds41_sample_row {
    uint64_t request_hash, position, slot_generation, valid;
    // 0: full, 1: compact IQ1, 2: compact IQ2/Q2. Not part of token history.
    uint64_t serving_profile;
};
#if defined(__HIPCC__) || defined(__CUDACC__)
#define DS41_SAMPLE_HD __host__ __device__
#else
#define DS41_SAMPLE_HD
#endif
// Sample the first real decode input even for a short request, then retain
// the bounded cadence. Counter zero is the uninitialized/non-produced state.
static DS41_SAMPLE_HD inline bool ds41_sample_serial_due(uint64_t sequence, uint64_t cadence) {
    return sequence && cadence && (sequence - 1) % cadence == 0;
}
static DS41_SAMPLE_HD inline unsigned ds41_sample_serial_slot(uint64_t sequence, uint64_t cadence) {
    return unsigned(((sequence - 1) / cadence) % DS41_SAMPLE_SLOTS);
}
// Full-model policy evidence excludes compact requests. Compact demand is
// accounted separately; it must never train or promote the full-model roster.
static DS41_SAMPLE_HD inline bool ds41_sample_row_observed(const ds41_sample_row &row) {
    return row.valid == 1 && row.request_hash && row.slot_generation && row.serving_profile == 0;
}
static DS41_SAMPLE_HD inline bool ds41_sample_row_due(const ds41_sample_row &row,uint64_t cadence) {
    return ds41_sample_row_observed(row) && cadence &&
        row.position % cadence == row.request_hash % cadence;
}
static_assert(sizeof(ds41_sample_row)==GGML_DS41_SAMPLE_ROW_WORDS*sizeof(uint64_t),"paged row wire ABI");

// At most two records fit the existing journal ABI. Rotate when several rows
// share the same cadence phase, so fixed scheduler ordering cannot starve the
// first streams by overwriting their records at every capture boundary.
static DS41_SAMPLE_HD inline unsigned ds41_sample_paged_mask(
    const ds41_sample_row*rows,int count,uint64_t counter,uint64_t cadence) {
    if(!rows||count<1||count>DS41_SAMPLE_MAX_ROWS||!cadence)return 0;
    unsigned due[DS41_SAMPLE_MAX_ROWS];int n=0,valid=0;
    for(int i=0;i<count;++i) {
        valid+=ds41_sample_row_observed(rows[i]);
        if(ds41_sample_row_due(rows[i],cadence))due[n++]=unsigned(i);
    }
    if(!n)return 0;
    const unsigned start=unsigned(((counter/cadence/uint64_t(valid))*DS41_SAMPLE_SLOTS)%uint64_t(n));
    unsigned mask=0;for(int j=0;j<n&&j<DS41_SAMPLE_SLOTS;++j)mask|=1u<<due[(start+j)%n];
    return mask;
}
#undef DS41_SAMPLE_HD
