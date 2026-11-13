#pragma once
#include "ggml.h"
#include "ggml-ds41-bulk.h"
#include "common/serving_profile.h"
#include "../../deps/llama.cpp/ggml/src/ggml-cuda/ds41-sample-layout.h"
#include <array>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>

namespace luce::common {
struct DeepSeek4Weights;
// The owner retains the unnormalized, collapsed post-attention HC boundary,
// journal and optional token-derived hash IDs until ALL consumers fence.
// Journal headers are initialized by the coordinator, never by this builder.
struct PackedPrefillFfnSegment {
    ggml_tensor *input = nullptr, *hash_ids = nullptr, *journal = nullptr;
    uint64_t request_hash = 0, first_position = 0;
    std::shared_ptr<const void> owner;
    ServingProfile serving_profile = ServingProfile::full;
};
struct PackedPrefillFfnPrepared {
    PackedPrefillFfnSegment segment;
    ggml_tensor *normalized = nullptr, *ids = nullptr, *routing = nullptr, *shared = nullptr;
};
struct PackedPrefillFfnGraph {
    size_t count = 0;
    ggml_tensor *producer = nullptr;
    std::array<ggml_tensor *, 4> outputs{}, completions{}, normalized{}, ids{}, routing{};
    std::array<PackedPrefillFfnSegment, 4> segments{};
    // A common preferred-version snapshot is acquired outside the builder.
    // Retention is not authentication: caller verifies epoch/table bindings.
    std::shared_ptr<const void> version_lease;
};
inline bool packed_prefill_matrix(const ggml_tensor *t, ggml_type type,
                                  int64_t width, int64_t rows) {
    return t && t->type == type && t->ne[0] == width && t->ne[1] == rows &&
        t->ne[2] == 1 && t->ne[3] == 1 && ggml_is_contiguous(t);
}
inline void validate_packed_prefill_segments(const PackedPrefillFfnSegment *s, size_t count) {
    if (!s || count < 1 || count > 4)
        throw std::invalid_argument("packed prefill requires one to four segments");
    int64_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        (void)serving_profile_desired_expert_bits(s[i].serving_profile);
        const int64_t rows = s[i].input ? s[i].input->ne[1] : 0;
        if (rows < 6 || rows > 8192 || !packed_prefill_matrix(s[i].input, GGML_TYPE_F32, 5120, rows) ||
            !s[i].owner || !s[i].request_hash ||
            s[i].first_position > UINT64_MAX - uint64_t(rows) ||
            (s[i].hash_ids && !packed_prefill_matrix(s[i].hash_ids, GGML_TYPE_I32, 6, rows)))
            throw std::invalid_argument("invalid packed prefill boundary or hash IDs");
        if (!s[i].journal || s[i].journal->type != GGML_TYPE_I64 ||
            !ggml_is_contiguous(s[i].journal))
            throw std::invalid_argument("packed prefill requires independent journals");
        for (size_t j = 0; j < i; ++j) {
            // Distinct descriptors must not alias the same journal storage.
            const auto range = [](const ggml_tensor *t) {
                struct Range { const ggml_tensor *root; size_t offset, bytes; uintptr_t address; };
                Range r{t, 0, ggml_nbytes(t), 0};
                while (r.root->view_src) {
                    if (r.root->view_offs > SIZE_MAX - r.offset)
                        throw std::invalid_argument("packed prefill journal view overflow");
                    r.offset += r.root->view_offs;
                    r.root = r.root->view_src;
                }
                if (r.offset > ggml_nbytes(r.root) || r.bytes > ggml_nbytes(r.root)-r.offset)
                    throw std::invalid_argument("packed prefill journal exceeds source span");
                if (r.root->data) {
                    const uintptr_t base = reinterpret_cast<uintptr_t>(r.root->data);
                    if (r.offset > UINTPTR_MAX-base || r.bytes > UINTPTR_MAX-base-r.offset)
                        throw std::invalid_argument("packed prefill journal address overflow");
                    r.address = base + r.offset;
                }
                return r;
            };
            const auto a = range(s[i].journal), b = range(s[j].journal);
            const auto overlaps = [](size_t x, size_t nx, size_t y, size_t ny) {
                return x <= y ? y-x < nx : x-y < ny;
            };
            if ((a.root == b.root && overlaps(a.offset,a.bytes,b.offset,b.bytes)) ||
                (a.address && b.address && overlaps(a.address,a.bytes,b.address,b.bytes)))
                throw std::invalid_argument("packed prefill journals alias");
        }
        total += rows;
    }
    if (total > 16384) throw std::invalid_argument("packed prefill exceeds bulk row limit");
}
// Graph-only composition, shared by the production-helper adapter and CPU
// metadata tests. Optional packed dense branches reuse the EXACT normalized
// concat consumed by the routed bulk operator. One segment creates
// no concat. Output views remain owned by producer until HC-post/capture fence.
inline PackedPrefillFfnGraph define_packed_prefill_ffn_graph(
        ggml_context *ctx, ggml_cgraph *graph, const PackedPrefillFfnPrepared *p,
        size_t count, ggml_tensor *pointers, ggml_tensor *formats, int intermediate,
        float clamp, std::shared_ptr<const void> version_lease,
        ggml_tensor *packed_input = nullptr, ggml_tensor *packed_shared = nullptr,
        int profile_experts = 0) {
    if (!ctx || !graph || !p || !version_lease || count < 1 || count > 4)
        throw std::invalid_argument("invalid packed prefill graph context/snapshot");
    std::array<PackedPrefillFfnSegment, 4> segments{};
    for (size_t i = 0; i < count; ++i) segments[i] = p[i].segment;
    validate_packed_prefill_segments(segments.data(), count);
    const int64_t experts = profile_experts ? profile_experts : pointers ? pointers->ne[0] : 0;
    const int64_t bank_experts = profile_experts ? 3*experts : experts;
    for(size_t i=0;i<count;++i)
        if(!profile_experts && segments[i].serving_profile!=ServingProfile::full)
            throw std::invalid_argument("fast packed prefill requires profile banks");
    if (experts < 6 || experts > 4096 || !packed_prefill_matrix(pointers, GGML_TYPE_I64, bank_experts, 6) ||
        !formats || formats->type != GGML_TYPE_I8 || !ggml_is_contiguous(formats) ||
        ggml_nelements(formats) != bank_experts || intermediate < 256 || intermediate > 8192 ||
        intermediate % 256 || !std::isfinite(clamp) || clamp <= 0)
        throw std::invalid_argument("invalid packed prefill expert layout");
    int64_t total_rows=0;
    for(size_t i=0;i<count;++i)total_rows+=segments[i].input->ne[1];
    const bool packed_dense=packed_input || packed_shared;
    if(packed_dense && (!packed_prefill_matrix(packed_input,GGML_TYPE_F32,5120,total_rows) ||
        !packed_prefill_matrix(packed_shared,GGML_TYPE_F32,5120,total_rows)))
        throw std::invalid_argument("invalid packed shared FFN tensors");
    ggml_tensor *input = packed_input, *ids = nullptr, *routing = nullptr, *shared = packed_shared;
    auto join = [ctx](ggml_tensor *a, ggml_tensor *b) { return a ? ggml_concat(ctx, a, b, 1) : b; };
    for (size_t i = 0; i < count; ++i) {
        const int64_t rows = segments[i].input->ne[1];
        if (!packed_prefill_matrix(p[i].normalized, GGML_TYPE_F32, 5120, rows) ||
            !packed_prefill_matrix(p[i].ids, GGML_TYPE_I32, 6, rows) ||
            !packed_prefill_matrix(p[i].routing, GGML_TYPE_F32, 6, rows) ||
            !packed_prefill_matrix(p[i].shared, GGML_TYPE_F32, 5120, rows) ||
            ggml_nelements(segments[i].journal) < 2*experts + int64_t(sizeof(ds41_sample_tail)/8))
            throw std::invalid_argument("invalid prepared packed prefill branch");
        if(!packed_dense){input = join(input, p[i].normalized);shared = join(shared, p[i].shared);}
        ids = join(ids, p[i].ids); routing = join(routing, p[i].routing);
    }
    PackedPrefillFfnGraph result;
    result.count = count; result.segments = segments; result.version_lease = std::move(version_lease);
    if(profile_experts) {
        ggml_ds41_bulk_profile_plan plan{};plan.profile=-1;plan.count=int(count);
        int end=0;
        for(size_t i=0;i<count;++i) {
            end+=int(segments[i].input->ne[1]);plan.ends[i]=end;
            plan.profiles[i]=int(segments[i].serving_profile);
        }
        result.producer=ggml_ds41_bulk_segmented_ffn(ctx,input,ids,routing,pointers,
            formats,shared,intermediate,clamp,profile_experts,&plan);
    } else result.producer = ggml_ds41_bulk_ffn(ctx, input, ids, routing, pointers, formats, shared, intermediate, clamp);
    for(size_t i=0;i<count;++i)if(segments[i].serving_profile==ServingProfile::fast_1bit) {
        ggml_set_output(ids);break; // retain one packed ID output for bounded demand sampling
    }
    ggml_build_forward_expand(graph, result.producer);
    size_t offset = 0;
    for (size_t i = 0; i < count; ++i) {
        const int64_t rows = segments[i].input->ne[1];
        result.outputs[i] = count == 1 ? result.producer : ggml_view_2d(ctx, result.producer,
            5120, rows, result.producer->nb[1], offset * result.producer->nb[1]);
        result.normalized[i] = p[i].normalized; result.ids[i] = p[i].ids; result.routing[i] = p[i].routing;
        result.completions[i] = profile_experts
            ? ggml_ds41_prefill_profile_capture(ctx,result.outputs[i],p[i].normalized,
                p[i].ids,p[i].routing,segments[i].journal,formats,int(experts))
            : ggml_ds41_prefill_capture(ctx, result.outputs[i],
                p[i].normalized, p[i].ids, p[i].routing, segments[i].journal, formats, int(experts));
        ggml_build_forward_expand(graph, result.outputs[i]);
        ggml_build_forward_expand(graph, result.completions[i]);
        offset += size_t(rows);
    }
    return result;
}
// Reuses the same normalization, learned/hash routing and shared-expert helpers
// as the ordinary single-segment prefill graph. No cache/scheduler mutation,
// payload allocation, upload, or execution. Caller installs journal headers and
// proves source/version/owner compatibility before calling and retains result.
PackedPrefillFfnGraph deepseek4_define_packed_prefill_ffn(
    ggml_context *, ggml_cgraph *, const DeepSeek4Weights &, int layer,
    const PackedPrefillFfnSegment *, size_t count, std::shared_ptr<const void> version_lease);
} // namespace luce::common
