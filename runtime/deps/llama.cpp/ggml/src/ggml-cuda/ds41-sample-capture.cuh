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
template<int MaxRows>
static __device__ __forceinline__ void ds41_capture_rows_bounded(
    unsigned long long *counts,ds41_sample_tail *samples,
    const ds41_sample_row *rows,const float *input,const int32_t *ids,
    const float *weights,const uint8_t *formats,int dim,int used,int experts,int tokens,
    uint64_t *prefix_images=nullptr,int prefixes=0,int first_row=0) {
    if(tokens<1 || tokens>MaxRows)return;
    __shared__ unsigned long long sequence;
    __shared__ int destination;
    __shared__ unsigned selected;
    if(threadIdx.x==0)selected=!prefix_images && samples&&samples->magic==DS41_SAMPLE_MAGIC&&samples->enabled?
        ds41_sample_paged_mask(rows,tokens,samples->counter,samples->cadence):0;
    __syncthreads();
    for(int t=0;t<tokens;++t) {
        const auto row=rows[t];
        if(row.valid!=1 || !row.request_hash || !row.slot_generation)continue;
        if(ds41_sample_row_observed(row)) {
        if(threadIdx.x<used && weights[t*used+threadIdx.x]!=0.f) {
            const int expert=ids[t*used+threadIdx.x];
            if(expert>=0&&expert<experts) {
                atomicAdd(counts+expert,1ull);
                if(formats[expert]==4)atomicAdd(counts+experts+expert,1ull);
            }
        }
        __syncthreads();
        if(samples && samples->magic==DS41_SAMPLE_MAGIC && samples->enabled &&
           dim==DS41_SAMPLE_WIDTH && used==DS41_SAMPLE_ROUTES) {
        if(threadIdx.x==0) {
            sequence=++samples->counter;destination=-1;
            if(prefix_images ? ds41_sample_row_due(row,samples->cadence) : bool(selected&(1u<<t)))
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
        } // full-model observations only; fast rows still snapshot every image
        __syncthreads();
        if(prefix_images && first_row+t<prefixes) {
            const size_t words=size_t(2*experts)+sizeof(ds41_sample_tail)/sizeof(uint64_t);
            auto *destination=prefix_images+size_t(first_row+t)*words;
            const auto *source=reinterpret_cast<const uint64_t*>(counts);
            for(size_t i=threadIdx.x;i<words;i+=blockDim.x)destination[i]=source[i];
        }
        __syncthreads();
    }
}

// Explicit scheduler/speculation positions and contiguous ordinary-prefill rows
// share exactly the same counting and bounded capture implementation.
static __global__ void ds41_capture_paged_rows(
    unsigned long long *counts,ds41_sample_tail *samples,
    const ds41_sample_row *rows,const float *input,const int32_t *ids,
    const float *weights,const uint8_t *formats,int dim,int used,int experts,int tokens,
    uint64_t *prefix_images=nullptr,int prefixes=0,int first_row=0) {
    ds41_capture_rows_bounded<DS41_SAMPLE_MAX_ROWS>(counts,samples,rows,input,ids,weights,formats,dim,used,experts,tokens,prefix_images,prefixes,first_row);
}
static __global__ void ds41_capture_contiguous_rows(
    unsigned long long *counts,ds41_sample_tail *samples,const float *input,
    const int32_t *ids,const float *weights,const uint8_t *formats,
    int dim,int used,int experts,int tokens) {
    __shared__ ds41_sample_row rows[DS41_SAMPLE_MAX_ROWS];
    if (tokens<1 || tokens>DS41_SAMPLE_MAX_ROWS) return;
    if (int(threadIdx.x)<tokens) {
        const uint64_t sequence=samples?samples->counter:0;
        const uint64_t request=samples?samples->request_hash:1;
        const uint64_t position=samples?samples->base_position+sequence:0;
        rows[threadIdx.x]={request?request:1,position+threadIdx.x,1,1};
    }
    __syncthreads();
    ds41_capture_rows_bounded<DS41_SAMPLE_MAX_ROWS>(counts,samples,rows,input,ids,weights,formats,dim,used,experts,tokens);
}

// Called only after the tagged operator validates its authenticated image span.
// Every valid row snapshots the FULL journal, including the final row.
template<int MaxRows>
static __global__ void ds41_capture_cohort_rows(
    unsigned long long*counts,ds41_sample_tail*samples,const ds41_sample_row*rows,
    const float*input,const int32_t*ids,const float*weights,const uint8_t*formats,
    int dim,int used,int experts,int tokens,uint64_t*images,int image_rows,int first_row) {
    if(!counts||!samples||!rows||!images||tokens<1||tokens>MaxRows||
       image_rows<1||image_rows>MaxRows||first_row<0||first_row+tokens>image_rows)return;
    ds41_capture_rows_bounded<MaxRows>(counts,samples,rows,input,ids,weights,
        formats,dim,used,experts,tokens,images,image_rows,first_row);
}
