#include <hip/hip_runtime.h>
#include "deps/llama.cpp/ggml/src/ggml-cuda/ds41-sample-capture.cuh"
#include <cstddef>
#include "journal_parallel_prototype.cuh"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <cstring>
#include <vector>
#define H(x)                                                                                       \
    do {                                                                                           \
        auto e = (x);                                                                              \
        if (e != hipSuccess) {                                                                     \
            fprintf(stderr, "%s: %s\n", #x, hipGetErrorString(e));                                 \
            abort();                                                                               \
        }                                                                                          \
    } while (0)
constexpr int layers = 40, experts = 384, dim = 5120, routes = 6;
constexpr size_t words = 2 * experts + sizeof(ds41_sample_tail) / 8;
// Full coalesced read+write sweep; cannot be elided or reduced to a sink.
__global__ void evict_cache(uint4 *memory, size_t count) {
    const size_t at = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at < count) {
        auto v = memory[at];
        v.x ^= 0x5a5a5a5a;
        v.y ^= 0xa5a5a5a5;
        memory[at] = v;
    }
}
int main() {
    uint64_t *journal, *prefix;
    float *input, *weight;
    int32_t *ids;
    uint8_t *format;
    ds41_sample_row *rows;
    H(hipMalloc(&journal, layers * words * 8));
    H(hipMalloc(&prefix, layers * 5 * words * 8));
    H(hipMalloc(&input, 5 * dim * 4));
    H(hipMalloc(&weight, 5 * routes * 4));
    H(hipMalloc(&ids, 5 * routes * 4));
    H(hipMalloc(&format, experts));
    H(hipMalloc(&rows, 5 * sizeof(*rows)));
    std::vector<float> x(5 * dim), w(5 * routes);
    std::vector<int32_t> selected(5 * routes);
    std::vector<uint8_t> formats(experts, 16);
    for (int i = 0; i < 5 * dim; ++i)
        x[i] = (i % 79 - 39) * .125f;
    for (int t = 0; t < 5; ++t)
        for (int r = 0; r < routes; ++r) {
            selected[t * routes + r] =
                (r == 4 ? -1 : (r == 5 ? experts : (((r == 1 ? 0 : r) + t * 3) % 17)));
            w[t * routes + r] = r == 2 ? 0.f : .125f;
        }
    for (int i = 0; i < experts; i += 3)
        formats[i] = 4;
    H(hipMemcpy(input, x.data(), x.size() * 4, hipMemcpyHostToDevice));
    H(hipMemcpy(weight, w.data(), w.size() * 4, hipMemcpyHostToDevice));
    H(hipMemcpy(ids, selected.data(), selected.size() * 4, hipMemcpyHostToDevice));
    H(hipMemcpy(format, formats.data(), formats.size(), hipMemcpyHostToDevice));
    hipStream_t stream;
    H(hipStreamCreate(&stream));
    hipEvent_t begin, end;
    H(hipEventCreate(&begin));
    H(hipEventCreate(&end));
    for (int q = 1; q <= 5; ++q)
        for (int scenario = 0; scenario < 12; ++scenario) {
            std::vector<uint64_t> initial(layers * words, 0);
            std::vector<ds41_sample_row> metadata(q);
            for (int l = 0; l < layers; ++l) {
                auto *tail =
                    reinterpret_cast<ds41_sample_tail *>(initial.data() + l * words + 2 * experts);
                tail->magic = scenario == 4 ? 0 : DS41_SAMPLE_MAGIC;
                tail->enabled = scenario != 2;
                tail->cadence = scenario == 1 ? 1 : 32;
                tail->counter = scenario == 7 ? UINT64_MAX - 1 : 31;
                if (scenario == 7)
                    for (int e = 0; e < 2 * experts; ++e)
                        initial[l * words + e] = UINT64_MAX - 2;
                tail->epoch = 19;
            }
            for (int t = 0; t < q; ++t)
                metadata[t] = {991u, (scenario == 1 ? 65536u : 65537u) + unsigned(t), 7u,
                               unsigned((scenario == 3 && t == q - 1) || scenario == 9 ? 0 : 1)};
            if (scenario == 10)
                for (int t = 0; t < q; ++t) {
                    if (t % 2)
                        metadata[t].slot_generation = 0;
                    else
                        metadata[t].request_hash = 0;
                }
            if (scenario == 11)
                for (int t = 0; t < q; ++t)
                    metadata[t].position = 65536 + unsigned(t);
            const int capture_dim = scenario == 5 ? dim - 32 : dim,
                      capture_routes = scenario == 6 ? routes - 1 : routes;
            const int first_row = scenario == 8 ? 2 : 0, prefixes = scenario == 8 ? 3 : q;
            H(hipMemcpy(rows, metadata.data(), metadata.size() * sizeof(*rows),
                        hipMemcpyHostToDevice));
            std::vector<uint64_t> oracle_journal, oracle_prefix;
            hipGraph_t graphs[3];
            hipGraphExec_t execs[3];
            const int widths[]{1024, 1024, 256};
            for (int variant = 0; variant < 3; ++variant) {
                H(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                for (int l = 0; l < layers; ++l)
                    if (variant == 1) {
                        prototype_capture_paged_rows<<<1, widths[variant], 0, stream>>>(
                            reinterpret_cast<unsigned long long *>(journal + l * words),
                            reinterpret_cast<ds41_sample_tail *>(journal + l * words + 2 * experts),
                            rows, input, ids, weight, format, capture_dim, capture_routes, experts,
                            q, prefix + l * 5 * words, prefixes, first_row);
                        prototype_parallel_images<<<dim3((words + 255) / 256, q), 256, 0, stream>>>(
                            reinterpret_cast<unsigned long long *>(journal + l * words),
                            reinterpret_cast<ds41_sample_tail *>(journal + l * words + 2 * experts),
                            rows, ids, weight, format, capture_dim, capture_routes, experts, q,
                            prefix + l * 5 * words, prefixes, first_row);
                    } else {
                        ds41_capture_paged_rows<<<1, widths[variant], 0, stream>>>(
                            reinterpret_cast<unsigned long long *>(journal + l * words),
                            reinterpret_cast<ds41_sample_tail *>(journal + l * words + 2 * experts),
                            rows, input, ids, weight, format, capture_dim, capture_routes, experts,
                            q, prefix + l * 5 * words, prefixes, first_row);
                    }
                H(hipGetLastError());
                H(hipStreamEndCapture(stream, &graphs[variant]));
                H(hipGraphInstantiate(&execs[variant], graphs[variant], nullptr, nullptr, 0));
                H(hipMemcpy(journal, initial.data(), initial.size() * 8, hipMemcpyHostToDevice));
                H(hipMemset(prefix, 0xa5, layers * 5 * words * 8));
                H(hipGraphLaunch(execs[variant], stream));
                H(hipStreamSynchronize(stream));
                std::vector<uint64_t> actual(initial.size()), images(layers * 5 * words);
                H(hipMemcpy(actual.data(), journal, actual.size() * 8, hipMemcpyDeviceToHost));
                H(hipMemcpy(images.data(), prefix, images.size() * 8, hipMemcpyDeviceToHost));
                if (!variant) {
                    oracle_journal = actual;
                    oracle_prefix = images;
                } else {
                    assert(actual == oracle_journal);
                    assert(images == oracle_prefix);
                }
            }
            std::vector<float> times[3];
            for (int trial = 0; trial < 9; ++trial)
                for (int order = 0; order < 3; ++order) {
                    int v = (order + trial) % 3;
                    H(hipMemcpy(journal, initial.data(), initial.size() * 8,
                                hipMemcpyHostToDevice));
                    for (int warm = 0; warm < 3; ++warm)
                        H(hipGraphLaunch(execs[v], stream));
                    H(hipEventRecord(begin, stream));
                    for (int repeat = 0; repeat < 20; ++repeat)
                        H(hipGraphLaunch(execs[v], stream));
                    H(hipEventRecord(end, stream));
                    H(hipEventSynchronize(end));
                    float ms;
                    H(hipEventElapsedTime(&ms, begin, end));
                    times[v].push_back(ms / 20);
                }
            printf("q=%d scenario=%d bytes_per_journal=%zu exact=1", q, scenario, words * 8);
            for (int v = 0; v < 3; ++v) {
                std::sort(times[v].begin(), times[v].end());
                printf(" variant%d_ms=%.6f", v, times[v][4]);
                H(hipGraphExecDestroy(execs[v]));
                H(hipGraphDestroy(graphs[v]));
            }
            puts("");
        }
    // Cold-cache follow-up. Events bracket ONLY each journal kernel;
    // sweep timings have their own event intervals and are never subtracted.
    uint4 *eviction = nullptr;
    H(hipMalloc(&eviction, size_t(128) << 20));
    H(hipMemset(eviction, 0x57, size_t(128) << 20));
    hipEvent_t before_sweep[3][layers], before_journal[3][layers], after_journal[3][layers];
    for (int v = 0; v < 3; ++v)
        for (int l = 0; l < layers; ++l) {
            H(hipEventCreate(&before_sweep[v][l]));
            H(hipEventCreate(&before_journal[v][l]));
            H(hipEventCreate(&after_journal[v][l]));
        }
    for (int q : {2, 3})
        for (size_t sweep_mib : {size_t(64), size_t(128)}) {
            const int widths[]{1024, 1024, 256};
            hipGraph_t graphs[3];
            hipGraphExec_t execs[3];
            for (int v = 0; v < 3; ++v) {
                H(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                for (int l = 0; l < layers; ++l) {
                    H(hipEventRecordWithFlags(before_sweep[v][l], stream, hipEventRecordExternal));
                    evict_cache<<<unsigned(((sweep_mib << 20) / sizeof(uint4) + 255) / 256), 256, 0,
                                  stream>>>(eviction, (sweep_mib << 20) / sizeof(uint4));
                    H(hipEventRecordWithFlags(before_journal[v][l], stream,
                                              hipEventRecordExternal));
                    if (v == 1) {
                        prototype_capture_paged_rows<<<1, widths[v], 0, stream>>>(
                            reinterpret_cast<unsigned long long *>(journal + l * words),
                            reinterpret_cast<ds41_sample_tail *>(journal + l * words + 2 * experts),
                            rows, input, ids, weight, format, dim, routes, experts, q,
                            prefix + l * 5 * words, q, 0);
                        prototype_parallel_images<<<dim3((words + 255) / 256, q), 256, 0, stream>>>(
                            reinterpret_cast<unsigned long long *>(journal + l * words),
                            reinterpret_cast<ds41_sample_tail *>(journal + l * words + 2 * experts),
                            rows, ids, weight, format, dim, routes, experts, q,
                            prefix + l * 5 * words, q, 0);
                    } else {
                        ds41_capture_paged_rows<<<1, widths[v], 0, stream>>>(
                            reinterpret_cast<unsigned long long *>(journal + l * words),
                            reinterpret_cast<ds41_sample_tail *>(journal + l * words + 2 * experts),
                            rows, input, ids, weight, format, dim, routes, experts, q,
                            prefix + l * 5 * words, q, 0);
                    }
                    H(hipEventRecordWithFlags(after_journal[v][l], stream, hipEventRecordExternal));
                }
                H(hipGetLastError());
                H(hipStreamEndCapture(stream, &graphs[v]));
                H(hipGraphInstantiate(&execs[v], graphs[v], nullptr, nullptr, 0));
            }
            std::vector<float> journal_times[3], sweep_times[3];
            for (int trial = 0; trial < 33; ++trial) {
                // Immutable request positions advance chronologically between cohorts.
                // Replay each width from the same state, including both sample records.
                std::vector<uint64_t> initial(layers * words, 0), reference_journal,
                    reference_prefix;
                for (int l = 0; l < layers; ++l) {
                    auto *tail = reinterpret_cast<ds41_sample_tail *>(initial.data() + l * words +
                                                                      2 * experts);
                    tail->magic = DS41_SAMPLE_MAGIC;
                    tail->enabled = 1;
                    tail->cadence = 32;
                    tail->counter = 31 + trial * q;
                    tail->epoch = 19;
                }
                std::vector<ds41_sample_row> metadata(q);
                for (int t = 0; t < q; ++t)
                    metadata[t] = {991u, 65537u + unsigned(trial * q + t), 7u, 1u};
                H(hipMemcpy(rows, metadata.data(), metadata.size() * sizeof(*rows),
                            hipMemcpyHostToDevice));
                for (int order = 0; order < 3; ++order) {
                    const int v = (trial + order) % 3;
                    H(hipMemcpy(journal, initial.data(), initial.size() * 8,
                                hipMemcpyHostToDevice));
                    H(hipMemset(prefix, 0xa5, layers * 5 * words * 8));
                    H(hipGraphLaunch(execs[v], stream));
                    H(hipStreamSynchronize(stream));
                    std::vector<uint64_t> actual(initial.size()), images(layers * 5 * words);
                    H(hipMemcpy(actual.data(), journal, actual.size() * 8, hipMemcpyDeviceToHost));
                    H(hipMemcpy(images.data(), prefix, images.size() * 8, hipMemcpyDeviceToHost));
                    if (!order) {
                        reference_journal = actual;
                        reference_prefix = images;
                    } else {
                        assert(actual == reference_journal);
                        assert(images == reference_prefix);
                    }
                    float journal_ms = 0, sweep_ms = 0;
                    for (int l = 0; l < layers; ++l) {
                        float elapsed;
                        H(hipEventElapsedTime(&elapsed, before_journal[v][l], after_journal[v][l]));
                        journal_ms += elapsed;
                        H(hipEventElapsedTime(&elapsed, before_sweep[v][l], before_journal[v][l]));
                        sweep_ms += elapsed;
                    }
                    if (trial >= 3) {
                        journal_times[v].push_back(journal_ms);
                        sweep_times[v].push_back(sweep_ms);
                    }
                }
            }
            printf("COLD chronological q=%d sweep_mib=%zu exact=1", q, sweep_mib);
            for (int v = 0; v < 3; ++v) {
                std::sort(journal_times[v].begin(), journal_times[v].end());
                std::sort(sweep_times[v].begin(), sweep_times[v].end());
                printf(" variant%d_journal_ms=%.6f variant%d_sweep_ms=%.6f", v,
                       journal_times[v][15], v, sweep_times[v][15]);
                H(hipGraphExecDestroy(execs[v]));
                H(hipGraphDestroy(graphs[v]));
            }
            puts("");
        }
    for (int v = 0; v < 3; ++v)
        for (int l = 0; l < layers; ++l) {
            H(hipEventDestroy(before_sweep[v][l]));
            H(hipEventDestroy(before_journal[v][l]));
            H(hipEventDestroy(after_journal[v][l]));
        }
    H(hipFree(eviction));
    H(hipEventDestroy(begin));
    H(hipEventDestroy(end));
    H(hipStreamDestroy(stream));
    H(hipFree(journal));
    H(hipFree(prefix));
    H(hipFree(input));
    H(hipFree(weight));
    H(hipFree(ids));
    H(hipFree(format));
    H(hipFree(rows));
    puts("PASS exact journal and prefix images q1-5, twelve sampling/validity states, 40 ordered "
         "layer launches");
}
