// Current GGML bulk FFN: four independent owners vs one packed batch.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "ggml-cuda-workspace.h"
#include "ggml-ds41-bulk.h"
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
#include <dlfcn.h>
#include <fstream>
#include <cstdlib>
#define CK(x)                                                                                      \
    do {                                                                                           \
        auto status = (x);                                                                         \
        if (status != hipSuccess) {                                                                \
            fprintf(stderr, "line%d %s\n", __LINE__, hipGetErrorString(status));                   \
            std::abort();                                                                          \
        }                                                                                          \
    } while (0)
#ifndef DS41_PREFILL_MEMBER_ROWS
#define DS41_PREFILL_MEMBER_ROWS 512
#endif
constexpr int D = 5120, H = 2304, E = 384, R = 6, S = 4;
constexpr int T = DS41_PREFILL_MEMBER_ROWS, N = S * T;
#ifndef DS41_PREFILL_NATIVE_EXPERTS
#define DS41_PREFILL_NATIVE_EXPERTS 0
#endif
constexpr int Native = DS41_PREFILL_NATIVE_EXPERTS;
static_assert(Native >= 0 && Native <= E);
static_assert(T == 512 || T == 1024 || T == 2048 || T == 4096);
static ggml_tensor *pack(ggml_context *c, ggml_tensor *const *x) {
    return ggml_concat(c, ggml_concat(c, x[0], x[1], 1), ggml_concat(c, x[2], x[3], 1), 1);
}
int main(int argc, char **argv) {
    const char *repeat_text=std::getenv("DS41_FFN_EVENT_REPEATS");
    const int event_repeats=repeat_text?std::atoi(repeat_text):7;
    assert(event_repeats>=3 && event_repeats<=9 && event_repeats%2==1);
    const bool profile = argc == 3 && !strcmp(argv[2], "--profile");
    if ((argc != 2 && !profile) || strcmp(argv[1], "--run")) {
        fprintf(stderr, "Explicit --run and authorized GPU window required\n");
        return 2;
    }
    // Host-only diagnostic routing; no backend/kernel/precision change.
    const char *hot_capture_text=std::getenv("DS41_FFN_NATIVE_ATT_Q1024");
    const bool hot_capture=hot_capture_text && !std::strcmp(hot_capture_text,"1");
    if(hot_capture)assert(N==8192 && Native==1);
    using Control = int (*)(uint64_t);
    using Push = int (*)(const char *);
    using Pop = int (*)();
    auto resume = reinterpret_cast<Control>(dlsym(RTLD_DEFAULT, "roctxProfilerResume"));
    auto pause = reinterpret_cast<Control>(dlsym(RTLD_DEFAULT, "roctxProfilerPause"));
    auto push = reinterpret_cast<Push>(dlsym(RTLD_DEFAULT, "roctxRangePushA"));
    auto pop = reinterpret_cast<Pop>(dlsym(RTLD_DEFAULT, "roctxRangePop"));
    if (profile)
        assert(resume && pause && push && pop);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    ggml_backend_cuda_set_graphs_disabled_override(true);
    auto stream = reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
    assert(stream);
    auto ctx = ggml_init(
        {256 * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(128, false), nullptr, true});
    assert(ctx);
    ggml_tensor *x[S], *ids[S], *routing[S], *shared[S], *out[S], *combined_out[S];
    auto pointers = ggml_new_tensor_2d(ctx, GGML_TYPE_I64, E, 6),
         formats = ggml_new_tensor_1d(ctx, GGML_TYPE_I8, E);
    auto split_graph = ggml_new_graph_custom(ctx, 128, false),
         combined_graph = ggml_new_graph_custom(ctx, 128, false);
    for (int s = 0; s < S; ++s) {
        x[s] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
        ids[s] = ggml_new_tensor_2d(ctx, GGML_TYPE_I32, R, T);
        routing[s] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, R, T);
        shared[s] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
        combined_out[s] = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, D, T);
        out[s] = ggml_ds41_bulk_ffn(ctx, x[s], ids[s], routing[s], pointers, formats, shared[s], H,
                                    10.f);
        ggml_build_forward_expand(split_graph, out[s]);
    }
    auto combined = ggml_ds41_bulk_ffn(ctx, pack(ctx, x), pack(ctx, ids), pack(ctx, routing),
                                       pointers, formats, pack(ctx, shared), H, 10.f);
#ifdef DS41_PREFILL_EXTRA_NATIVE_GU
    // Diagnostic candidate scratch is explicit graph-owned storage. The baseline
    // uses this same allocation, but only the private split-native library reads it.
    for(int member=0;member<=S;++member) {
        auto *node=member==S?combined:out[member];
        const size_t extra=size_t(2)*R*node->ne[1]*H*sizeof(float);
        auto *scratch=node->src[5];
        assert(scratch->type==GGML_TYPE_I8 && scratch->ne[1]==1 && scratch->ne[2]==1 && scratch->ne[3]==1);
        scratch->ne[0]+=extra;
        for(int axis=1;axis<4;++axis)scratch->nb[axis]=scratch->ne[0];
        ggml_set_name(node->src[5],"diagnostic_explicit_native_GU_scratch");
    }
    printf("EXTRA_NATIVE_GU packed_bytes=%zu split_sum_bytes=%zu precision_unchanged=1\n",
           size_t(2)*R*N*H*sizeof(float),size_t(2)*R*N*H*sizeof(float));
#endif
    for (int s = 0; s < S; ++s) {
        auto view = ggml_view_2d(ctx, combined, D, T, combined->nb[1], size_t(s) * T * D * 4);
        ggml_build_forward_expand(combined_graph, ggml_cpy(ctx, view, combined_out[s]));
    }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    ggml_cuda_graph_pool_estimate pool[2];
    assert(ggml_backend_cuda_size_graph_pool(ggml_backend_cuda_buffer_type(0), split_graph,
                                             &pool[0]) &&
           pool[0].complete);
    assert(ggml_backend_cuda_size_graph_pool(ggml_backend_cuda_buffer_type(0), combined_graph,
                                             &pool[1]) &&
           pool[1].complete);
    std::mt19937 rng(495);
    std::vector<void *> owners;
    std::vector<uint64_t> ptr(6 * E);
    std::vector<uint8_t> fmt(E, 16);
    for (int p = 0; p < 3; ++p) {
        auto type = p == 2 ? GGML_TYPE_Q2_K : GGML_TYPE_IQ2_XXS;
        const size_t bytes = ggml_row_size(type, p == 2 ? H : D) * (p == 2 ? D : H);
        std::vector<uint8_t> v(bytes);
        for (auto &b : v)
            b = uint8_t(rng());
        const size_t block = ggml_type_size(type);
        for (int e = 0; e < E; ++e) {
            auto scale = ggml_fp32_to_fp16(.0005f + e * .0000005f + p * .00001f);
            auto minimum = ggml_fp32_to_fp16(.0002f + e * .0000002f);
            for (size_t at = 0; at < bytes; at += block) {
                memcpy(v.data() + at + (p == 2 ? 80 : 0), &scale, 2);
                if (p == 2)
                    memcpy(v.data() + at + 82, &minimum, 2);
                v[at + (p == 2 ? 16 : 2)] ^= uint8_t(e);
                v[at + (p == 2 ? 17 : 3)] ^= uint8_t(e >> 8);
            }
            void *device;
            CK(hipMalloc(&device, bytes));
            CK(hipMemcpy(device, v.data(), bytes, hipMemcpyHostToDevice));
            owners.push_back(device);
            ptr[p * E + e] = uint64_t(device);
            for (size_t at = 0; at < bytes; at += block) {
                v[at + (p == 2 ? 16 : 2)] ^= uint8_t(e);
                v[at + (p == 2 ? 17 : 3)] ^= uint8_t(e >> 8);
            }
        }
    }
    // Read authentic six-address native FP4+scale components, extracted using
    // official-experts.json spans. Never synthesize native scale bytes here.
    size_t native_bytes = 0;
    if constexpr (Native > 0) {
        const char *directory = std::getenv("DS41_FFN_NATIVE_DIR"); assert(directory);
        for (int expert=0;expert<Native;++expert) {
            fmt[expert]=4;
            for (int slot=0;slot<6;++slot) {
                const int projection=slot%3,k=projection==2?H:D,m=projection==2?D:H;
                const size_t bytes=size_t(k)*m/(slot<3?2:32);
                const auto path=std::string(directory)+"/expert-"+std::to_string(expert)+"-"+std::to_string(slot)+".bin";
                std::ifstream file(path,std::ios::binary|std::ios::ate);assert(file&&size_t(file.tellg())==bytes);
                std::vector<uint8_t> data(bytes);file.seekg(0);file.read(reinterpret_cast<char*>(data.data()),bytes);assert(file);
                void *device=nullptr;CK(hipMalloc(&device,bytes));CK(hipMemcpy(device,data.data(),bytes,hipMemcpyHostToDevice));
                owners.push_back(device);ptr[slot*E+expert]=uint64_t(device);native_bytes+=bytes;
            }
        }
    }
    printf("PRECISION native_experts=%d compact_experts=%d native_payload_bytes=%zu source=official-six-address-spans\n",Native,E-Native,native_bytes);
    std::vector<float> dump_values;
    const char *dump_path=std::getenv("DS41_FFN_OUTPUT_DUMP");
    if(dump_path)dump_values.reserve(size_t(3)*N*D);
    ggml_backend_tensor_set(pointers, ptr.data(), 0, ptr.size() * 8);
    ggml_backend_tensor_set(formats, fmt.data(), 0, fmt.size());
    for (int s = 0; s < S; ++s) {
        std::vector<float> a(D * T), b(D * T), w(R * T);
        for (auto &v : a)
            v = (int(rng() % 2001) - 1000) * .0005f;
        for (auto &v : b)
            v = (int(rng() % 2001) - 1000) * .00001f;
        for (int t = 0; t < T; ++t)
            for (int r = 0; r < R; ++r)
                w[t * R + r] = (r == 5 && t % 7 == 0) ? 0.f : float(r + 1) / 21;
        ggml_backend_tensor_set(x[s], a.data(), 0, a.size() * 4);
        ggml_backend_tensor_set(shared[s], b.data(), 0, b.size() * 4);
        ggml_backend_tensor_set(routing[s], w.data(), 0, w.size() * 4);
    }
    printf("ALLOC compact_weights=%zu tensor_buffer=%zu split_scratch_each=%zu "
           "split_scratch_sum=%zu combined_scratch=%zu split_pool=%zu combined_pool=%zu "
           "input_pack_logical_bytes=%zu output_scatter_bytes=%zu\n",
           size_t(E) * 9953280, ggml_backend_buffer_get_size(buffer),
           ggml_ds41_bulk_layout(D, H, R, T, E).bytes,
           S * ggml_ds41_bulk_layout(D, H, R, T, E).bytes,
           ggml_ds41_bulk_layout(D, H, R, N, E).bytes, pool[0].total_charge, pool[1].total_charge,
           size_t(2) * N * (2 * D + 2 * R) * 4, size_t(N) * D * 4);
    fflush(stdout);
    auto enqueue = [&](bool batch) {
        assert(ggml_backend_graph_compute_async(backend, batch ? combined_graph : split_graph) ==
               GGML_STATUS_SUCCESS);
    };
    for (int scenario = 0; scenario < 3; ++scenario) {
        std::vector<int> counts(E), separate(S * E);
        for (int s = 0; s < S; ++s) {
            std::vector<int32_t> selected(R * T);
            for (int t = 0; t < T; ++t)
                for (int r = 0; r < R; ++r) {
                    int i = t * R + r, e = scenario == 0 ? (i + s * 17) % E
                                           : scenario == 1
                                               ? (r < 4 ? (t * 4 + r + s * 17) % 96
                                                        : 96 + (t * 2 + r - 4 + s * 41) % 288)
                                               : s * 96 + i % 96;
                    if(hot_capture && scenario==0) {
                        const int global_token=s*T+t;
                        e=(r==0 && global_token%8==0) ? 0 : 1+(global_token*R+r)%(E-1);
                    }
                    selected[i] = e;
                    ++counts[e];
                    ++separate[s * E + e];
                }
            for (int t = 0; t < T; ++t)
                for (int a = 0; a < R; ++a)
                    for (int b = 0; b < a; ++b)
                        assert(selected[t * R + a] != selected[t * R + b]);
            ggml_backend_tensor_set(ids[s], selected.data(), 0, selected.size() * 4);
        }
        int active = 0, active_split = 0, min_count = N * R, max_count = 0;
        for (int c : counts) {
            active += c > 0;
            if (c)
                min_count = std::min(min_count, c);
            max_count = std::max(max_count, c);
        }
        for (int c : separate)
            active_split += c > 0;
        int native_routes=0;for(int expert=0;expert<Native;++expert)native_routes+=counts[expert];
        printf("ROUTING scenario=%d native_routes=%d total_routes=%d\n",scenario,native_routes,N*R);
        if(hot_capture && scenario==0) {
            assert(counts[0]==1024 && native_routes==1024);
            printf("NATIVE_ATT_SHAPE expert0_routes=%d native_experts=%d total_tokens=%d unique_routes_checked=1\n",counts[0],Native,N);
        }
        // Warm actual operator/pool paths before capture. Packing and scatter are graph nodes.
        for (int n = 0; n < 2; ++n) {
            enqueue(false);
            enqueue(true);
            ggml_backend_synchronize(backend);
        }
        enqueue(false);
        ggml_backend_synchronize(backend);
        std::vector<float> reference(S * T * D), actual(S * T * D);
        for (int s = 0; s < S; ++s)
            ggml_backend_tensor_get(out[s], reference.data() + s * T * D, 0, T * D * 4);
        enqueue(true);
        ggml_backend_synchronize(backend);
        for (int s = 0; s < S; ++s)
            ggml_backend_tensor_get(combined_out[s], actual.data() + s * T * D, 0, T * D * 4);
        double err = 0, energy = 0, maxabs = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            assert(std::isfinite(actual[i]) && std::isfinite(reference[i]));
            double d = double(actual[i]) - reference[i];
            err += d * d;
            energy += double(reference[i]) * reference[i];
            maxabs = std::max(maxabs, std::abs(d));
        }
        const double nmse = err / std::max(energy, 1e-30);
        printf("CHECK scenario=%d NMSE=%.12g maxabs=%.12g\n", scenario, nmse, maxabs);
        fflush(stdout);
        assert(nmse < 1e-10);
        hipGraph_t graph[2];
        hipGraphExec_t exec[2];
        size_t nodes[2];
        for (int mode = 0; mode < 2; ++mode) {
            CK(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
            enqueue(mode != 0);
            CK(hipStreamEndCapture(stream, &graph[mode]));
            CK(hipGraphGetNodes(graph[mode], nullptr, &nodes[mode]));
            CK(hipGraphInstantiate(&exec[mode], graph[mode], nullptr, nullptr, 0));
        }
        std::vector<float> times[2];
        hipEvent_t a, b;
        CK(hipEventCreate(&a));
        CK(hipEventCreate(&b));
        for (int rep = 0; rep < (profile ? 1 : event_repeats); ++rep)
            for (int j = 0; j < 2; ++j) {
                int mode = (rep + j) % 2;
                char label[128];
                if (profile) {
                    assert(resume(0) == 0);
                    snprintf(label, sizeof(label), "prefill_ffn scenario=%d mode=%s%d", scenario,
                             mode ? "packed" : "split4x", mode ? N : T);
                    assert(push(label) >= 0);
                }
                CK(hipEventRecord(a, stream));
                CK(hipGraphLaunch(exec[mode], stream));
                CK(hipEventRecord(b, stream));
                CK(hipEventSynchronize(b));
                if (profile) {
                    assert(pop() >= 0);
                    assert(pause(0) == 0);
                }
                float ms;
                CK(hipEventElapsedTime(&ms, a, b));
                if (rep >= (profile ? 0 : 2))
                    times[mode].push_back(ms);
            }
        for (auto &v : times)
            std::sort(v.begin(), v.end());
        for (int s = 0; s < S; ++s)
            ggml_backend_tensor_get(combined_out[s], actual.data() + s * T * D, 0, T * D * 4);
        double replay_error = 0;
        for (size_t i = 0; i < actual.size(); ++i) {
            double d = double(actual[i]) - reference[i];
            replay_error += d * d;
        }
        assert(replay_error / std::max(energy, 1e-30) < 1e-10);
        printf("RESULT roster=%s active_split_sum=%d active_union=%d group_min=%d group_max=%d "
               "split4x%d_ms=%.6f packed%d_ms=%.6f speedup=%.4f NMSE=%.12g maxabs=%.12g "
               "bitexact=%d split_capture_nodes=%zu combined_capture_nodes=%zu replay_NMSE=%.12g\n",
               scenario == 0   ? "uniform"
               : scenario == 1 ? "common_hot_skew"
                               : "disjoint_stream96",
               active_split, active, min_count, max_count, T, times[0][times[0].size() / 2],
               N, times[1][times[1].size() / 2],
               times[0][times[0].size() / 2] / times[1][times[1].size() / 2], nmse, maxabs,
               !memcmp(actual.data(), reference.data(), actual.size() * 4), nodes[0], nodes[1],
               replay_error / std::max(energy, 1e-30));
        fflush(stdout);
        if(dump_path)dump_values.insert(dump_values.end(),actual.begin(),actual.end());
        for (int mode = 0; mode < 2; ++mode) {
            CK(hipGraphExecDestroy(exec[mode]));
            CK(hipGraphDestroy(graph[mode]));
        }
        CK(hipEventDestroy(a));
        CK(hipEventDestroy(b));
    }
    if(dump_path){std::ofstream file(dump_path,std::ios::binary);assert(file);file.write(
        reinterpret_cast<const char*>(dump_values.data()),dump_values.size()*sizeof(float));assert(file);}
    for (void *p : owners)
        CK(hipFree(p));
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
