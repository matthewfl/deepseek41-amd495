#pragma once

#include "../../deps/llama.cpp/ggml/src/ggml-cuda/ds41-sample-layout.h"

namespace luce::deepseek4::maintenance {

struct SampleJournalCursor {
    uint64_t request = 0;
    uint64_t sequence = 0;
};

// The request/generation belong to the queued readback, never the owner's
// current request. This distinction preserves short-request evidence when
// the next request begins before its predecessor's readback is consumed.
template <typename Offer>
void consume_sample_records(const ds41_sample_tail &tail, bool paged,
                            uint64_t request, uint64_t generation,
                            SampleJournalCursor &cursor, Offer &&offer) {
    if (tail.magic != DS41_SAMPLE_MAGIC || (!paged && tail.request_hash != request))
        return;
    if (!paged && cursor.request != request) {
        cursor.request = request;
        cursor.sequence = 0;
    }
    // Speculative verification can discard a partially rejected batch of
    // optional samples while retaining its accepted KV prefix. Absolute token
    // positions can therefore have gaps relative to the journal counter.
    for (const auto &record : tail.records) {
        if (record.sequence > cursor.sequence && record.sequence <= tail.counter &&
            record.request_hash &&
            (paged || (record.request_hash == request &&
                       record.position >= tail.base_position))) {
            offer(generation, record);
        }
    }
    cursor.sequence = tail.counter;
}

} // namespace luce::deepseek4::maintenance
