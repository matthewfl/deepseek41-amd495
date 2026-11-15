#pragma once
#include "ds41-sample-layout.h"
// Full serving uses one resident IQ1, compact IQ2/Q2, or native FP4 tier.
static __device__ __forceinline__ bool ds41_prefill_format_valid(uint8_t format) {
    return format==1 || format==4 || format==16;
}
// Tentative prefill evidence is isolated from the journal of interleaved
// committed decoders. No model arithmetic or host route readback occurs here.
// Caller initializes each local layer header and fences its source version.
static __global__ void ds41_capture_prefill_slice(
    uint64_t*counts,ds41_sample_tail*tail,const float*input,const int32_t*ids,
    const float*weights,const uint8_t*formats,int experts,int rows,int*completed=nullptr) {
    if(!formats||!tail||tail->magic!=DS41_SAMPLE_MAGIC||!tail->enabled||!tail->request_hash||
       rows<1||rows>16384){if(completed&&threadIdx.x==0)*completed=-1;return;}
    __shared__ int invalid;
    if(threadIdx.x==0)invalid=0;
    __syncthreads();
    for(int i=int(threadIdx.x);i<rows*DS41_SAMPLE_ROUTES;i+=int(blockDim.x)) {
        const int expert=ids[i];
        if(expert<0||expert>=experts||!ds41_prefill_format_valid(formats[expert]))
            atomicExch(&invalid,1);
    }
    __syncthreads();
    if(invalid){if(completed&&threadIdx.x==0)*completed=-1;return;}
    for(int i=int(threadIdx.x);i<rows*DS41_SAMPLE_ROUTES;i+=int(blockDim.x)) {
        const int expert=ids[i];
        if(expert>=0&&expert<experts&&weights[i]!=0.f) {
            atomicAdd(reinterpret_cast<unsigned long long*>(counts+expert),1ull);
            if(formats[expert]==4)
                atomicAdd(reinterpret_cast<unsigned long long*>(counts+experts+expert),1ull);
        }
    }
    __shared__ uint64_t previous;
    __shared__ int chosen[DS41_SAMPLE_SLOTS];
    if(threadIdx.x==0) {
        previous=tail->counter;tail->counter+=uint64_t(rows);
        for(int j=0;j<DS41_SAMPLE_SLOTS;++j)chosen[j]=-1;
        const uint64_t cadence=tail->cadence;
        if(cadence) {
            const uint64_t first=(tail->request_hash%cadence+cadence-tail->base_position%cadence)%cadence;
            const uint64_t due=first<uint64_t(rows)?1+(uint64_t(rows)-1-first)/cadence:0;
            if(due) {
                // Two bounded, deterministic samples span the chunk rather
                // than always selecting its first/last tokens. Every saved
                // position still satisfies the actual request cadence.
                const uint64_t start=(tail->request_hash^tail->epoch^previous)%due;
                chosen[0]=int(first+start*cadence);
                if(due>1)chosen[1]=int(first+((start+(due+1)/2)%due)*cadence);
                tail->dropped+=due-(due>1?2:1);
            }
        }
    }
    __syncthreads();
    for(int j=0;j<DS41_SAMPLE_SLOTS;++j) {
        const int row=chosen[j];if(row<0)continue;
        auto&record=tail->records[j];
        for(int d=int(threadIdx.x);d<DS41_SAMPLE_WIDTH;d+=int(blockDim.x))
            record.values[d]=input[size_t(row)*DS41_SAMPLE_WIDTH+d];
        if(threadIdx.x<DS41_SAMPLE_ROUTES) {
            const int index=row*DS41_SAMPLE_ROUTES+int(threadIdx.x);
            record.ids[threadIdx.x]=ids[index];record.routing[threadIdx.x]=weights[index];
            const int expert=ids[index];
            record.formats[threadIdx.x]=expert>=0&&expert<experts?formats[expert]:0;
        }
        __syncthreads();
        if(threadIdx.x==0) {
            record.sequence=previous+uint64_t(row)+1;
            record.request_hash=tail->request_hash;record.position=tail->base_position+uint64_t(row);
            record.precision_epoch=tail->epoch;
        }
        __syncthreads();
    }
    if(completed&&threadIdx.x==0)*completed=1;
}
// Separate validation launch precedes merge on the owner stream. A partially
// completed/cancelled pass cannot mutate ANY layer of the committed journal.
static __global__ void ds41_validate_prefill_journal(
    const uint64_t*local,size_t stride,int experts,int layers,uint64_t rows,const uint64_t*layer_epochs,int*invalid,const uint64_t*ranges=nullptr) {
    if(layers<1){if(threadIdx.x==0)atomicExch(invalid,1);return;}
    const auto*chunk=reinterpret_cast<const ds41_sample_tail*>(local+2*experts);
    for(int layer=int(threadIdx.x);layer<layers;layer+=int(blockDim.x)) {
        const auto*tail=reinterpret_cast<const ds41_sample_tail*>(local+size_t(layer)*stride+2*experts);
        const uint64_t expected_rows=ranges?ranges[2*layer+1]:rows;
        const uint64_t expected_base=ranges?ranges[2*layer]:chunk->base_position;
        if(expected_rows>rows || expected_base<chunk->base_position ||
           expected_base-chunk->base_position>rows-expected_rows)atomicExch(invalid,1);
        if(tail->magic!=DS41_SAMPLE_MAGIC||!tail->enabled||!tail->request_hash||tail->counter!=expected_rows||
           tail->request_hash!=chunk->request_hash||tail->base_position!=expected_base||
           !layer_epochs||tail->epoch!=layer_epochs[layer]||tail->cadence!=chunk->cadence)
            atomicExch(invalid,1);
        for(const auto&record:tail->records)if(record.sequence &&
            (record.sequence>expected_rows || record.request_hash!=tail->request_hash ||
             record.position!=tail->base_position+record.sequence-1 ||
             record.precision_epoch!=tail->epoch))atomicExch(invalid,1);
        for(const auto&record:tail->records)if(record.sequence)
            for(int route=0;route<DS41_SAMPLE_ROUTES;++route)
                if(!ds41_prefill_format_valid(record.formats[route]))atomicExch(invalid,1);
        uint64_t all=0;
        const auto*counts=local+size_t(layer)*stride;
        for(int expert=0;expert<experts;++expert) {
            if(counts[experts+expert]>counts[expert] || counts[expert]>expected_rows*DS41_SAMPLE_ROUTES)
                atomicExch(invalid,1);
            all+=counts[expert];
        }
        if(all>expected_rows*DS41_SAMPLE_ROUTES)atomicExch(invalid,1);
    }
}
static __global__ void ds41_merge_prefill_journal(
    uint64_t*committed,const uint64_t*local,size_t stride,int experts,const int*invalid) {
    if(*invalid)return;
    const size_t layer=blockIdx.x;
    auto*target=committed+layer*stride;const auto*source=local+layer*stride;
    for(int e=int(threadIdx.x);e<2*experts;e+=int(blockDim.x))target[e]+=source[e];
    auto*dst=reinterpret_cast<ds41_sample_tail*>(target+2*experts);
    const auto*src=reinterpret_cast<const ds41_sample_tail*>(source+2*experts);
    __shared__ uint64_t base;
    __shared__ int slot;
    if(threadIdx.x==0){base=dst->counter;dst->counter+=src->counter;dst->dropped+=src->dropped;}
    __syncthreads();
    for(int n=0;n<DS41_SAMPLE_SLOTS;++n) {
        // Publish in sequence order even when deterministic sampling wraps.
        const int j=src->records[0].sequence<=src->records[1].sequence?n:1-n;
        const auto&record=src->records[j];if(!record.sequence)continue;
        if(threadIdx.x==0)slot=dst->records[0].sequence<=dst->records[1].sequence?0:1;
        __syncthreads();
        const auto*bytes=reinterpret_cast<const uint8_t*>(&record);
        auto*out=reinterpret_cast<uint8_t*>(&dst->records[slot]);
        for(size_t k=threadIdx.x;k<sizeof(ds41_sample_record);k+=blockDim.x)out[k]=bytes[k];
        __syncthreads();
        if(threadIdx.x==0)dst->records[slot].sequence=base+record.sequence;
        __syncthreads();
    }
}
