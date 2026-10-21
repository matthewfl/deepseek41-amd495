#pragma once
#include "ds41-sample-layout.h"
// Called by every thread before any per-output early return. Only block zero
// participates; no cross-block coordination or additional launch is required.
static __device__ __forceinline__ void ds41_capture_sample(
    ds41_sample_tail *samples,const float *input,const int32_t *ids,
    const float *weights,const uint8_t *formats,int dim,int used,int experts) {
    if(blockIdx.x==0 && samples && samples->magic==DS41_SAMPLE_MAGIC && samples->enabled &&
       dim==DS41_SAMPLE_WIDTH && used==DS41_SAMPLE_ROUTES) {
        __shared__ unsigned long long capture_sequence;
        if(threadIdx.x==0) capture_sequence=++samples->counter;
        __syncthreads();
        const uint64_t cadence=samples->cadence;
        if(ds41_sample_serial_due(capture_sequence,cadence)) {
            ds41_sample_record &record=samples->records[ds41_sample_serial_slot(capture_sequence,cadence)];
            for(int k=threadIdx.x;k<dim;k+=blockDim.x) record.values[k]=input[k];
            if(threadIdx.x<used) {
                int expert=ids[threadIdx.x];
                record.ids[threadIdx.x]=expert;
                record.routing[threadIdx.x]=weights[threadIdx.x];
                record.formats[threadIdx.x]=expert>=0&&expert<experts?formats[expert]:0;
            }
            __syncthreads();
            if(threadIdx.x==0) {
                record.request_hash=samples->request_hash;
                record.position=samples->base_position+capture_sequence-1;
                record.precision_epoch=samples->epoch;
                record.sequence=capture_sequence;
            }
        }
    }
}

// One CTA traverses rows in scheduler order. Sampling is position-phased per
// request, rather than global counter%cadence (which starves 3 of 4 streams).
// This launch is ordered after the batched FFN. Journal transaction rollback
// restores all tentative counts and records on unsuccessful gathered steps.
static __global__ void ds41_capture_paged_rows(
    unsigned long long *counts,ds41_sample_tail *samples,
    const ds41_sample_row *rows,const float *input,const int32_t *ids,
    const float *weights,const uint8_t *formats,int dim,int used,int experts,int tokens) {
    __shared__ unsigned long long sequence;
    __shared__ int destination;
    __shared__ unsigned selected;
    if(threadIdx.x==0)selected=samples&&samples->magic==DS41_SAMPLE_MAGIC&&samples->enabled?
        ds41_sample_paged_mask(rows,tokens,samples->counter,samples->cadence):0;
    __syncthreads();
    for(int t=0;t<tokens;++t) {
        const auto row=rows[t];
        if(row.valid!=1 || !row.request_hash || !row.slot_generation)continue;
        if(threadIdx.x<used && weights[t*used+threadIdx.x]!=0.f) {
            const int expert=ids[t*used+threadIdx.x];
            if(expert>=0&&expert<experts) {
                atomicAdd(counts+expert,1ull);
                if(formats[expert]==4)atomicAdd(counts+experts+expert,1ull);
            }
        }
        if(!samples || samples->magic!=DS41_SAMPLE_MAGIC || !samples->enabled ||
           dim!=DS41_SAMPLE_WIDTH || used!=DS41_SAMPLE_ROUTES)continue;
        if(threadIdx.x==0) {
            sequence=++samples->counter;destination=-1;
            if(selected&(1u<<t))
                destination=samples->records[0].sequence<=samples->records[1].sequence?0:1;
        }
        __syncthreads();
        if(destination>=0) {
            auto &record=samples->records[destination];
            for(int k=threadIdx.x;k<dim;k+=blockDim.x)record.values[k]=input[t*dim+k];
            if(threadIdx.x<used) {
                const int expert=ids[t*used+threadIdx.x];
                record.ids[threadIdx.x]=expert;
                record.routing[threadIdx.x]=weights[t*used+threadIdx.x];
                record.formats[threadIdx.x]=expert>=0&&expert<experts?formats[expert]:0;
            }
            __syncthreads();
            if(threadIdx.x==0) {
                record.request_hash=row.request_hash;record.position=row.position;
                record.precision_epoch=samples->epoch;record.sequence=sequence;
            }
        }
        __syncthreads();
    }
}
