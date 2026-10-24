#include <hip/hip_runtime.h>
#include "deps/llama.cpp/ggml/src/ggml-cuda/ds41-sample-capture.cuh"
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
            selected[t * routes + r] = (r == 4 ? -1 : (r == 5 ? experts : ((r + t * 3) % 17)));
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
        for (int scenario = 0; scenario < 4; ++scenario) {
            std::vector<uint64_t> initial(layers * words, 0);
            std::vector<ds41_sample_row> metadata(q);
            for (int l = 0; l < layers; ++l) {
                auto *tail =
                    reinterpret_cast<ds41_sample_tail *>(initial.data() + l * words + 2 * experts);
                tail->magic = DS41_SAMPLE_MAGIC;
                tail->enabled = scenario != 2;
                tail->cadence = scenario == 0 ? 32 : 1;
                tail->counter = 31;
                tail->epoch = 19;
            }
            for (int t = 0; t < q; ++t)
                metadata[t] = {991u, 65536u + unsigned(t), 7u,
                               unsigned(scenario == 3 && t == q - 1 ? 0 : 1)};
            H(hipMemcpy(rows, metadata.data(), metadata.size() * sizeof(*rows),
                        hipMemcpyHostToDevice));
            std::vector<uint64_t> oracle_journal, oracle_prefix;
            hipGraph_t graphs[3];
            hipGraphExec_t execs[3];
            const int widths[]{256, 512, 1024};
            for (int variant = 0; variant < 3; ++variant) {
                H(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
                for (int l = 0; l < layers; ++l)
                    ds41_capture_paged_rows<<<1, widths[variant], 0, stream>>>(
                        reinterpret_cast<unsigned long long *>(journal + l * words),
                        reinterpret_cast<ds41_sample_tail *>(journal + l * words + 2 * experts),
                        rows, input, ids, weight, format, dim, routes, experts, q,
                        prefix + l * 5 * words, q, 0);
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
                printf(" width%d_ms=%.6f", widths[v], times[v][4]);
                H(hipGraphExecDestroy(execs[v]));
                H(hipGraphDestroy(graphs[v]));
            }
            puts("");
        }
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
    puts("PASS exact journal and prefix images q1-5, four sampling/validity states, 40 ordered "
         "layer launches");
}
