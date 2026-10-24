#pragma once
// Experimental only: original one-CTA update plus no-due parallel snapshots.
static __device__ bool prototype_valid(const ds41_sample_row &r) {
    return r.valid == 1 && r.request_hash && r.slot_generation;
}
static __device__ bool prototype_no_due(const ds41_sample_tail *samples,
                                        const ds41_sample_row *rows, int dim, int used, int tokens,
                                        const uint64_t *images) {
    if (!images || !samples || samples->magic != DS41_SAMPLE_MAGIC || !samples->enabled ||
        dim != DS41_SAMPLE_WIDTH || used != DS41_SAMPLE_ROUTES || tokens < 1 ||
        tokens > DS41_SAMPLE_MAX_ROWS)
        return false;
    for (int t = 0; t < tokens; ++t)
        if (prototype_valid(rows[t]) && ds41_sample_row_due(rows[t], samples->cadence))
            return false;
    return true;
}

#include "ds41-sample-layout.h"
// Called by every thread before any per-output early return. Only block zero
// participates; no cross-block coordination or additional launch is required.
static __device__ __forceinline__ void
prototype_capture_sample(ds41_sample_tail *samples, const float *input, const int32_t *ids,
                         const float *weights, const uint8_t *formats, int dim, int used,
                         int experts) {
    if (blockIdx.x == 0 && samples && samples->magic == DS41_SAMPLE_MAGIC && samples->enabled &&
        dim == DS41_SAMPLE_WIDTH && used == DS41_SAMPLE_ROUTES) {
        __shared__ unsigned long long capture_sequence;
        if (threadIdx.x == 0)
            capture_sequence = ++samples->counter;
        __syncthreads();
        const uint64_t cadence = samples->cadence;
        if (ds41_sample_serial_due(capture_sequence, cadence)) {
            ds41_sample_record &record =
                samples->records[ds41_sample_serial_slot(capture_sequence, cadence)];
            for (int k = threadIdx.x; k < dim; k += blockDim.x)
                record.values[k] = input[k];
            if (threadIdx.x < used) {
                int expert = ids[threadIdx.x];
                record.ids[threadIdx.x] = expert;
                record.routing[threadIdx.x] = weights[threadIdx.x];
                record.formats[threadIdx.x] = expert >= 0 && expert < experts ? formats[expert] : 0;
            }
            __syncthreads();
            if (threadIdx.x == 0) {
                record.request_hash = samples->request_hash;
                record.position = samples->base_position + capture_sequence - 1;
                record.precision_epoch = samples->epoch;
                record.sequence = capture_sequence;
            }
        }
    }
}

// One CTA traverses rows in scheduler order. Sampling is position-phased per
// request, rather than global counter%cadence (which starves 3 of 4 streams).
// This launch is ordered after the batched FFN. Journal transaction rollback
// restores all tentative counts and records on unsuccessful gathered steps.
static __device__ __forceinline__ void
prototype_capture_rows(unsigned long long *counts, ds41_sample_tail *samples,
                       const ds41_sample_row *rows, const float *input, const int32_t *ids,
                       const float *weights, const uint8_t *formats, int dim, int used, int experts,
                       int tokens, uint64_t *prefix_images = nullptr, int prefixes = 0,
                       int first_row = 0) {
    __shared__ unsigned long long sequence;
    __shared__ int destination;
    __shared__ unsigned selected;
    __shared__ bool defer;
    if (threadIdx.x == 0)
        defer = prototype_no_due(samples, rows, dim, used, tokens, prefix_images);
    if (threadIdx.x == 0)
        selected = samples && samples->magic == DS41_SAMPLE_MAGIC && samples->enabled
                       ? ds41_sample_paged_mask(rows, tokens, samples->counter, samples->cadence)
                       : 0;
    __syncthreads();
    for (int t = 0; t < tokens; ++t) {
        const auto row = rows[t];
        if (row.valid != 1 || !row.request_hash || !row.slot_generation)
            continue;
        if (threadIdx.x < used && weights[t * used + threadIdx.x] != 0.f) {
            const int expert = ids[t * used + threadIdx.x];
            if (expert >= 0 && expert < experts) {
                atomicAdd(counts + expert, 1ull);
                if (formats[expert] == 4)
                    atomicAdd(counts + experts + expert, 1ull);
            }
        }
        __syncthreads();
        if (samples && samples->magic == DS41_SAMPLE_MAGIC && samples->enabled &&
            dim == DS41_SAMPLE_WIDTH && used == DS41_SAMPLE_ROUTES) {
            if (threadIdx.x == 0) {
                sequence = ++samples->counter;
                destination = -1;
                if (prefix_images ? ds41_sample_row_due(row, samples->cadence)
                                  : bool(selected & (1u << t)))
                    destination =
                        samples->records[0].sequence <= samples->records[1].sequence ? 0 : 1;
            }
            __syncthreads();
            if (destination >= 0) {
                auto &record = samples->records[destination];
                for (int k = threadIdx.x; k < dim; k += blockDim.x)
                    record.values[k] = input[t * dim + k];
                if (threadIdx.x < used) {
                    const int expert = ids[t * used + threadIdx.x];
                    record.ids[threadIdx.x] = expert;
                    record.routing[threadIdx.x] = weights[t * used + threadIdx.x];
                    record.formats[threadIdx.x] =
                        expert >= 0 && expert < experts ? formats[expert] : 0;
                }
                __syncthreads();
                if (threadIdx.x == 0) {
                    record.request_hash = row.request_hash;
                    record.position = row.position;
                    record.precision_epoch = samples->epoch;
                    record.sequence = sequence;
                }
            }
            __syncthreads();
        }
        __syncthreads();
        if (prefix_images && !defer && first_row + t < prefixes) {
            const size_t words = size_t(2 * experts) + sizeof(ds41_sample_tail) / sizeof(uint64_t);
            auto *destination = prefix_images + size_t(first_row + t) * words;
            const auto *source = reinterpret_cast<const uint64_t *>(counts);
            for (size_t i = threadIdx.x; i < words; i += blockDim.x)
                destination[i] = source[i];
        }
        __syncthreads();
    }
}

// Explicit scheduler/speculation positions and contiguous ordinary-prefill rows
// share exactly the same counting and bounded capture implementation.
static __global__ void
prototype_capture_paged_rows(unsigned long long *counts, ds41_sample_tail *samples,
                             const ds41_sample_row *rows, const float *input, const int32_t *ids,
                             const float *weights, const uint8_t *formats, int dim, int used,
                             int experts, int tokens, uint64_t *prefix_images = nullptr,
                             int prefixes = 0, int first_row = 0) {
    prototype_capture_rows(counts, samples, rows, input, ids, weights, formats, dim, used, experts,
                           tokens, prefix_images, prefixes, first_row);
}
static __global__ void prototype_capture_contiguous_rows(
    unsigned long long *counts, ds41_sample_tail *samples, const float *input, const int32_t *ids,
    const float *weights, const uint8_t *formats, int dim, int used, int experts, int tokens) {
    __shared__ ds41_sample_row rows[DS41_SAMPLE_MAX_ROWS];
    if (tokens < 1 || tokens > DS41_SAMPLE_MAX_ROWS)
        return;
    if (int(threadIdx.x) < tokens) {
        const uint64_t sequence = samples ? samples->counter : 0;
        const uint64_t request = samples ? samples->request_hash : 1;
        const uint64_t position = samples ? samples->base_position + sequence : 0;
        rows[threadIdx.x] = {request ? request : 1, position + threadIdx.x, 1, 1};
    }
    __syncthreads();
    prototype_capture_rows(counts, samples, rows, input, ids, weights, formats, dim, used, experts,
                           tokens);
}

static __global__ void prototype_parallel_images(const unsigned long long *counts,
                                                 const ds41_sample_tail *samples,
                                                 const ds41_sample_row *rows, const int32_t *ids,
                                                 const float *weights, const uint8_t *formats,
                                                 int dim, int used, int experts, int tokens,
                                                 uint64_t *images, int prefixes, int first_row) {
    if (!prototype_no_due(samples, rows, dim, used, tokens, images))
        return;
    const int t = blockIdx.y;
    if (t >= tokens || !prototype_valid(rows[t]) || first_row + t >= prefixes)
        return;
    const size_t words = size_t(2 * experts) + sizeof(ds41_sample_tail) / 8;
    const size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= words)
        return;
    auto value = reinterpret_cast<const uint64_t *>(counts)[at];
    if (at < size_t(2 * experts)) {
        const int expert = int(at) % experts;
        const bool native = at >= size_t(experts);
        for (int later = t + 1; later < tokens; ++later)
            if (prototype_valid(rows[later]))
                for (int r = 0; r < used; ++r)
                    if (weights[later * used + r] != 0.f && ids[later * used + r] == expert &&
                        (!native || formats[expert] == 4))
                        --value;
    } else if (at == size_t(2 * experts) + offsetof(ds41_sample_tail, counter) / 8) {
        for (int later = t + 1; later < tokens; ++later)
            if (prototype_valid(rows[later]))
                --value;
    }
    images[size_t(first_row + t) * words + at] = value;
}
