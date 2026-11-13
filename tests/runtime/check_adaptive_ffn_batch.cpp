// Existing q2..5 adaptive FFN versus q independent q1 operators, same weights.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-impl.h"
#include "ggml-cuda/ds41-sample-layout.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>
namespace {
constexpr int dim = 5120, hidden = 2304, routes = 6;
int experts = 6; // Expanded only by the bounded route-reuse diagnostic below.
struct Case {
    ggml_context *ctx = ggml_init({256 * ggml_tensor_overhead() +
                                  2 * ggml_graph_overhead_custom(128, false), nullptr, true});
    ggml_cgraph *batched = ggml_new_graph_custom(ctx, 128, false);
    ggml_cgraph *serial = ggml_new_graph_custom(ctx, 128, false);
    ggml_tensor *x, *ids, *weights, *shared, *pointers, *formats, *wide, *reference = nullptr;
    ggml_tensor *wide_journal, *serial_journal, *rows;
    ggml_tensor *prefix_images, *serial_images, *offset_images;
    std::vector<ggml_tensor *> q1_operators;
    ggml_backend_buffer_t buffer;
    Case(ggml_backend_t backend, int tokens) {
        x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, tokens);
        ids = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, routes, tokens);
        weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, routes, tokens);
        shared = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, dim, tokens);
        pointers = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, experts, 6);
        formats = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, experts);
        const size_t journal_words = 2 * experts + sizeof(ds41_sample_tail) / 8;
        wide_journal = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, journal_words);
        serial_journal = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, journal_words);
        prefix_images = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, journal_words, tokens - 1);
        serial_images = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, journal_words, tokens - 1);
        offset_images = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, journal_words, tokens - 1);
        rows = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, GGML_DS41_SAMPLE_ROW_WORDS, tokens);
        wide = ggml_ds41_adaptive_ffn(ctx, x, ids, weights, pointers, formats, shared, hidden, 10.f);
        ggml_ds41_adaptive_ffn_set_journal(wide, wide_journal);
        wide->src[8] = rows;
        ggml_ds41_adaptive_ffn_set_prefix_journals(wide, prefix_images, 0);
        for (int token = 0; token < tokens; ++token) {
            auto column = [&](ggml_tensor *v) {
                return ggml_cont(ctx, ggml_view_2d(ctx, v, v->ne[0], 1, v->nb[1], size_t(token) * v->nb[1]));
            };
            auto *one = ggml_ds41_adaptive_ffn(ctx, column(x), column(ids), column(weights),
                                               pointers, formats, column(shared), hidden, 10.f);
            ggml_ds41_adaptive_ffn_set_journal(one, serial_journal);
            one->src[8] = column(rows);
            q1_operators.push_back(one);
            // The reference records the actual cumulative journal AFTER each
            // chronological q1 operator, independently of the prefix API.
            ggml_build_forward_expand(serial, one);
            if (token < tokens - 1) {
                auto *snapshot = ggml_view_1d(ctx, serial_images, journal_words,
                    size_t(token) * journal_words * sizeof(uint64_t));
                ggml_build_forward_expand(serial,
                    ggml_cpy(ctx, serial_journal, snapshot));
            }
            reference = reference ? ggml_concat(ctx, reference, one, 1) : one;
        }
        ggml_build_forward_expand(batched, wide);
        ggml_build_forward_expand(serial, reference);
        buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
        assert(buffer);
    }
    ~Case() { ggml_backend_buffer_free(buffer); ggml_free(ctx); }
};
double elapsed(ggml_backend_t backend, ggml_cgraph *graph) {
    hipEvent_t start, finish;
    assert(hipEventCreate(&start) == hipSuccess);
    assert(hipEventCreate(&finish) == hipSuccess);
    auto stream = reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
    assert(hipEventRecord(start, stream) == hipSuccess);
    for (int repeat = 0; repeat < 10; ++repeat)
        assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    assert(hipEventRecord(finish, stream) == hipSuccess);
    assert(hipEventSynchronize(finish) == hipSuccess);
    float milliseconds = 0;
    assert(hipEventElapsedTime(&milliseconds, start, finish) == hipSuccess);
    assert(hipEventDestroy(start) == hipSuccess);
    assert(hipEventDestroy(finish) == hipSuccess);
    return milliseconds / 10;
}
struct Weights {
    std::vector<void *> allocations;
    std::vector<uint64_t> native = std::vector<uint64_t>(6 * experts);
    std::vector<uint64_t> compact = std::vector<uint64_t>(6 * experts);
    Weights() {
        std::mt19937 random(495);
        auto upload = [&](const std::vector<unsigned char> &bytes) {
            void *memory = nullptr;
            assert(hipMalloc(&memory, bytes.size()) == hipSuccess);
            assert(hipMemcpy(memory, bytes.data(), bytes.size(), hipMemcpyHostToDevice) == hipSuccess);
            allocations.push_back(memory);
            return uint64_t(reinterpret_cast<uintptr_t>(memory));
        };
        for (int expert = 0; expert < experts; ++expert) for (int matrix = 0; matrix < 3; ++matrix) {
            std::vector<unsigned char> packed(size_t(dim) * hidden / 2), scales(size_t(dim) * hidden / 32, 121);
            for (auto &value : packed) value = static_cast<unsigned char>(random());
            native[size_t(matrix * experts + expert)] = upload(packed);
            native[size_t((matrix + 3) * experts + expert)] = upload(scales);
            auto type = matrix == 2 ? GGML_TYPE_Q2_K : GGML_TYPE_IQ2_XXS;
            const int columns = matrix == 2 ? hidden : dim;
            const int rows = matrix == 2 ? dim : hidden;
            std::vector<unsigned char> bytes(ggml_row_size(type, columns) * rows);
            for (auto &value : bytes) value = static_cast<unsigned char>(random());
            const auto scale = ggml_fp32_to_fp16(.002f);
            const size_t block = ggml_type_size(type);
            for (size_t at = 0; at < bytes.size(); at += block) {
                const size_t offset = matrix == 2 ? block - 4 : 0;
                std::memcpy(bytes.data() + at + offset, &scale, sizeof(scale));
                if (matrix == 2) std::memcpy(bytes.data() + at + block - 2, &scale, sizeof(scale));
            }
            compact[size_t(matrix * experts + expert)] = upload(bytes);
        }
    }
    ~Weights() { for (auto memory : allocations) assert(hipFree(memory) == hipSuccess); }
};
void check(ggml_backend_t backend, const Weights &storage, int tokens, int codec, unsigned seed, int overlap = -1) {
    Case test(backend, tokens);
    std::vector<uint64_t> pointers(6 * experts);
    std::vector<uint8_t> formats(experts);
    for (int expert = 0; expert < experts; ++expert) {
        const bool native = codec == 0 || (codec == 2 && expert % 2 == 0) ||
            (codec == 3 && expert == 0);
        formats[size_t(expert)] = native ? 4 : 16;
        for (int matrix = 0; matrix < 6; ++matrix)
            pointers[size_t(matrix * experts + expert)] =
                (native ? storage.native : storage.compact)[size_t(matrix * experts + expert)];
    }
    ggml_backend_tensor_set(test.pointers, pointers.data(), 0, pointers.size() * 8);
    ggml_backend_tensor_set(test.formats, formats.data(), 0, formats.size());
    std::mt19937 random(seed);
    std::normal_distribution<float> normal(0, .1f);
    std::vector<float> input(size_t(dim) * tokens), shared(input.size());
    for (auto &value : input) value = normal(random);
    for (size_t i = 0; i < shared.size(); ++i) shared[i] = (int(i % 7) - 3) * .001f;
    std::vector<int32_t> ids(size_t(routes) * tokens);
    std::vector<float> route(ids.size());
    const float weighting[]{.08f, .11f, .19f, .23f, .39f, 0.f};
    for (int token = 0; token < tokens; ++token) for (int r = 0; r < routes; ++r) {
        const int common = overlap < 0 ? 0 : routes * overlap / 100;
        ids[size_t(token * routes + r)] = overlap < 0
            ? (token + (r == 5 ? 0 : r)) % experts
            : r < common ? r : token * (routes - common) + r;
        route[size_t(token * routes + r)] = overlap < 0 ? weighting[r]
            : r == 4 ? .29f : r == 5 ? .10f : weighting[r];
    }
    ggml_backend_tensor_set(test.x, input.data(), 0, input.size() * 4);
    ggml_backend_tensor_set(test.shared, shared.data(), 0, shared.size() * 4);
    ggml_backend_tensor_set(test.ids, ids.data(), 0, ids.size() * 4);
    ggml_backend_tensor_set(test.weights, route.data(), 0, route.size() * 4);
    std::vector<uint64_t> empty(2 * experts + sizeof(ds41_sample_tail) / 8);
    auto *header = reinterpret_cast<ds41_sample_tail *>(empty.data() + 2 * experts);
    header->magic = DS41_SAMPLE_MAGIC; header->enabled = 1;
    header->cadence = 1; header->epoch = 17;
    ggml_backend_tensor_set(test.serial_journal, empty.data(), 0, empty.size() * 8);
    ggml_backend_tensor_set(test.wide_journal, empty.data(), 0, empty.size() * 8);
    std::vector<ds41_sample_row> controls(size_t(tokens), {991, 65536, 7, 1});
    for (int token = 0; token < tokens; ++token) controls[size_t(token)].position += token;
    ggml_backend_tensor_set(test.rows, controls.data(), 0, controls.size() * sizeof(controls[0]));
    assert(ggml_backend_graph_compute(backend, test.serial) == GGML_STATUS_SUCCESS);
    assert(ggml_backend_graph_compute(backend, test.batched) == GGML_STATUS_SUCCESS);
    std::vector<float> expected(input.size()), actual(input.size());
    ggml_backend_tensor_get(test.reference, expected.data(), 0, expected.size() * 4);
    ggml_backend_tensor_get(test.wide, actual.data(), 0, actual.size() * 4);
    double error = 0, energy = 0, maximum = 0, peak = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        assert(std::isfinite(actual[i]) && std::isfinite(expected[i]));
        const double delta = double(actual[i]) - expected[i];
        error += delta * delta; energy += double(expected[i]) * expected[i];
        maximum = std::max(maximum, std::abs(delta)); peak = std::max(peak, std::abs(double(expected[i])));
    }
    const double nmse = error / std::max(energy, 1e-30);
    // Same codecs/activation boundaries; allow only accumulation-order noise.
    assert(nmse <= 1e-6 && maximum <= std::max(1e-5, .002 * peak));
    std::vector<uint64_t> one_journal(empty.size()), batch_journal(empty.size());
    ggml_backend_tensor_get(test.serial_journal, one_journal.data(), 0, one_journal.size() * 8);
    ggml_backend_tensor_get(test.wide_journal, batch_journal.data(), 0, batch_journal.size() * 8);
    for (int i = 0; i < 2 * experts; ++i) assert(one_journal[size_t(i)] == batch_journal[size_t(i)]);
    uint64_t routed = 0;
    for (int i = 0; i < experts; ++i) routed += batch_journal[size_t(i)];
    assert(routed == uint64_t(tokens * (overlap < 0 ? 5 : routes)));
    for (const auto *words : {&one_journal, &batch_journal}) {
        const auto *tail = reinterpret_cast<const ds41_sample_tail *>(words->data() + 2 * experts);
        assert(tail->counter == uint64_t(tokens));
        int records = 0;
        for (const auto &record : tail->records) if (record.sequence) {
            ++records;
            assert(record.request_hash == 991 && record.precision_epoch == 17);
            assert(record.position >= 65536 && record.position < uint64_t(65536 + tokens));
            const size_t token = size_t(record.position - 65536);
            assert(std::memcmp(record.values, input.data() + token * dim, dim * sizeof(float)) == 0);
            assert(std::memcmp(record.ids, ids.data() + token * routes, routes * sizeof(int32_t)) == 0);
            assert(std::memcmp(record.routing, route.data() + token * routes, routes * sizeof(float)) == 0);
            for (int i = 0; i < routes; ++i) assert(record.formats[i] == formats[size_t(record.ids[i])]);
        }
        // Prefix capture must preserve chronological q1 sampling, including
        // the two-record overwrite boundary.
        assert(records == std::min(tokens, DS41_SAMPLE_SLOTS));
    }
    // Full-byte equality includes route/native-hit counters, sample counter,
    // overwritten records, identity, epoch, activation and route payloads.
    // Rejected suffix rows must never alter an earlier cumulative image.
    const size_t image_words = empty.size() * size_t(tokens - 1);
    std::vector<uint64_t> prefix(image_words), oracle(image_words), offset(image_words);
    const struct { uint64_t counter, cadence, position; } scenarios[]{
        {0, 1, 65536}, {31, 32, 65565}, {32, 3, 65535}, {127, 1, 65536}};
    for (const auto scenario : scenarios) {
        std::fill(empty.begin(), empty.end(), 0);
        header = reinterpret_cast<ds41_sample_tail *>(empty.data() + 2 * experts);
        header->magic = DS41_SAMPLE_MAGIC;
        header->enabled = 1;
        header->counter = scenario.counter;
        header->cadence = scenario.cadence;
        header->epoch = 17;
        // Nonempty original state exercises replacement of old records and
        // preservation of preexisting counters, rather than zero-only sinks.
        for (int expert = 0; expert < experts; ++expert) {
            empty[size_t(expert)] = uint64_t(expert + 10);
            empty[size_t(experts + expert)] = uint64_t(expert + 2);
        }
        if (scenario.counter >= 2) {
            for (int slot = 0; slot < DS41_SAMPLE_SLOTS; ++slot) {
                auto &record = header->records[slot];
                record.sequence = scenario.counter - 1 + uint64_t(slot);
                record.request_hash = 117;
                record.position = 42 + uint64_t(slot);
                record.precision_epoch = 16;
                std::fill_n(record.values, dim, float(slot + 1));
            }
        }
        for (int token = 0; token < tokens; ++token)
            controls[size_t(token)].position = scenario.position + uint64_t(token);
        ggml_backend_tensor_set(test.rows, controls.data(), 0,
                                controls.size() * sizeof(controls[0]));
        ggml_backend_tensor_set(test.serial_journal, empty.data(), 0, empty.size() * 8);
        ggml_backend_tensor_set(test.wide_journal, empty.data(), 0, empty.size() * 8);
        ggml_backend_tensor_memset(test.prefix_images, 0xa5, 0, image_words * 8);
        ggml_backend_tensor_memset(test.serial_images, 0x5a, 0, image_words * 8);
        assert(ggml_backend_graph_compute(backend, test.serial) == GGML_STATUS_SUCCESS);
        assert(ggml_backend_graph_compute(backend, test.batched) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(test.serial_images, oracle.data(), 0, image_words * 8);
        ggml_backend_tensor_get(test.prefix_images, prefix.data(), 0, image_words * 8);
        assert(prefix == oracle);
        // Exercise nonzero prefix offsets separately. The oracle above ran
        // the established q1 path with src9 absent, so it cannot share a bug
        // in the newly introduced prefix-image capture branch.
        ggml_backend_tensor_set(test.serial_journal, empty.data(), 0, empty.size() * 8);
        ggml_backend_tensor_memset(test.offset_images, 0xa5, 0, image_words * 8);
        for (int token = 0; token < tokens; ++token)
            ggml_ds41_adaptive_ffn_set_prefix_journals(
                test.q1_operators[size_t(token)], test.offset_images, token);
        assert(ggml_backend_graph_compute(backend, test.serial) == GGML_STATUS_SUCCESS);
        ggml_backend_tensor_get(test.offset_images, offset.data(), 0, image_words * 8);
        assert(offset == oracle);
        for (auto *op : test.q1_operators) op->src[9] = nullptr;
        ggml_backend_tensor_get(test.serial_journal, one_journal.data(), 0, empty.size() * 8);
        ggml_backend_tensor_get(test.wide_journal, batch_journal.data(), 0, empty.size() * 8);
        assert(one_journal == batch_journal);
    }
    const double serial_ms = elapsed(backend, test.serial), wide_ms = elapsed(backend, test.batched);
    if (overlap >= 0) {
        // All q1 controls execute in ONE backend graph compute, like the
        // production burst. A separate first-q1 view reports per-token cost.
        int first_end = 0;
        while (ggml_graph_node(test.serial, first_end) != test.q1_operators[0]) ++first_end;
        auto one = ggml_graph_view(test.serial, 0, first_end + 1);
        const double one_ms = elapsed(backend, &one);
        std::fprintf(stderr,
            "route_reuse q=%d codec=%d overlap=%d experts=%d q1_ms=%.6f "
            "serial_burst_ms=%.6f batch_ms=%.6f nmse=%.12g maxabs=%.12g\n",
            tokens, codec, overlap, experts, one_ms, serial_ms, wide_ms, nmse, maximum);
    }

    std::fprintf(stderr, "adaptive_ffn q=%d codec=%d seed=%u nmse=%.12g maxabs=%.12g peak=%.12g q1_ms=%.6f batched_ms=%.6f speedup=%.3f\n",
                 tokens, codec, seed, nmse, maximum, peak, serial_ms, wide_ms, serial_ms / wide_ms);
}
}
int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    auto backend = ggml_backend_cuda_init(0); assert(backend);
    // Bounded diagnostic only: the normal regression retains its six-expert
    // geometry. Eighteen physical experts permit three disjoint six-route
    // rows, separating cache reuse from an artificial repeated-route case.
    // Timings are ten-iteration warm event means, not full-model predictions.
    const bool route_reuse = std::getenv("DS41_FFN_ROUTE_REUSE") != nullptr;
    if (route_reuse) experts = 18;
    {
        Weights storage;
        if (route_reuse) {
            for (int tokens : {2, 3}) for (int codec : {0, 1, 3})
                for (int overlap : {0, 50, 100}) check(backend, storage, tokens, codec, 495u, overlap);
        } else for (int tokens : {2, 3, 4, 5}) for (int codec : {0, 1, 2})
            for (unsigned seed : {495u, 733u}) check(backend, storage, tokens, codec, seed);
    }
    ggml_backend_free(backend);
}
