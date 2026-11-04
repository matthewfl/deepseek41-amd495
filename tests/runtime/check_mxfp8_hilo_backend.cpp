#include "ggml.h"
#include "ggml-impl.h"
#include "ggml-cuda.h"
#include "ggml-cuda-workspace.h"
#include "ggml-ds41-mxfp8-hilo.h"
#include "deepseek4/mxfp8_hilo_admission.h"
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <vector>
#include <hip/hip_runtime.h>

// Real admitted matrix payload supplied by the read-only GGUF extraction probe.
int main(int argc, char **argv) {
    assert(argc == 6);
    const int N=std::atoi(argv[5]); assert(ggml_ds41_mxfp8_hilo_rows(N));
    const int role = std::atoi(argv[2]), K = std::atoi(argv[3]), M = std::atoi(argv[4]);
    assert(ggml_ds41_mxfp8_hilo_shape(role, K, M));
    const size_t weight_bytes = size_t(K / 256) * 264 * M;
    std::vector<unsigned char> weights(weight_bytes);
    std::ifstream in(argv[1], std::ios::binary); in.read((char *)weights.data(), weights.size());
    assert(in && luce::deepseek4::mxfp8_hilo_payload_admissible(weights.data(), weights.size()));
    auto backend = ggml_backend_cuda_init(0); assert(backend);
    ggml_backend_cuda_set_graphs_disabled_override(true);
    auto ctx = ggml_init({256 * ggml_tensor_overhead() + 3*ggml_graph_overhead_custom(64, false), nullptr, true});
    auto *w = ggml_new_tensor_2d(ctx, GGML_TYPE_MXFP8, K, M);
    auto *x = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    auto *y = ggml_mul_mat(ctx, w, x);
    ggml_set_op_params_i32(y, GGML_DS41_MXFP8_HILO_PARAM, GGML_DS41_MXFP8_HILO_TAG);
    ggml_set_op_params_i32(y, GGML_DS41_MXFP8_HILO_ROLE_PARAM, role);
    auto *graph = ggml_new_graph_custom(ctx, 64, false); ggml_build_forward_expand(graph, y);
    assert(ggml_backend_supports_op(backend, y));
    auto rejected = [&](auto change) {
        ggml_tensor bad = *y; change(bad); assert(!ggml_backend_supports_op(backend, &bad));
        auto *original = graph->nodes[graph->n_nodes - 1]; graph->nodes[graph->n_nodes - 1] = &bad;
        ggml_cuda_graph_pool_estimate malformed;
        assert(!ggml_backend_cuda_size_graph_pool(ggml_backend_cuda_buffer_type(0), graph, &malformed) && !malformed.complete);
        graph->nodes[graph->n_nodes - 1] = original;
    };
    rejected([](auto &b) { b.op_params[12] = 1; });
    rejected([](auto &b) { b.op_params[13] = 99; });
    rejected([](auto &b) { b.op = GGML_OP_MUL_MAT_GROUPED_SRC; });
    ggml_tensor narrow = *x; narrow.ne[1] = 7;
    rejected([&](auto &b) { b.src[1] = &narrow; });
    ggml_tensor wrong_weight = *w; wrong_weight.ne[0] += 256;
    rejected([&](auto &b) { b.src[0] = &wrong_weight; });
    ggml_tensor strided = *x; strided.nb[1] += 16;
    rejected([&](auto &b) { b.src[1] = &strided; });
    ggml_cuda_graph_pool_estimate estimate;
    assert(ggml_backend_cuda_size_graph_pool(ggml_backend_cuda_buffer_type(0), graph, &estimate));
    assert(estimate.complete && estimate.largest_request >= ggml_ds41_mxfp8_hilo_scratch_bytes(role, K, M, N));
    // Match the actual native8+tail producer, including ordinary q8.
    ggml_tensor *refs[2]; int chunks=(N+7)/8;
    for(int j=0;j<chunks;++j) {
        const int count=std::min(8,N-j*8);
        refs[j]=ggml_mul_mat(ctx,w,ggml_view_2d(ctx,x,K,count,x->nb[1],size_t(j)*8*K*sizeof(float)));
        ggml_build_forward_expand(graph,refs[j]);
    }
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend); assert(buffer);
    std::mt19937 rng(14071); std::uniform_real_distribution<float> dist(-1, 1);
    std::vector<float> input(size_t(K) * N); for (auto &v : input) v = dist(rng);
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size());
    ggml_backend_tensor_set(x, input.data(), 0, input.size() * sizeof(float));
    assert(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS);
    ggml_backend_synchronize(backend);
    std::vector<float> actual(size_t(M) * N), native(actual.size());
    ggml_backend_tensor_get(y, actual.data(), 0, actual.size() * sizeof(float));
    for(int j=0;j<chunks;++j)ggml_backend_tensor_get(refs[j],native.data()+size_t(j)*8*M,0,size_t(M)*std::min(8,N-j*8)*sizeof(float));
    double delta = 0, energy = 0, oracle_delta = 0, native_delta = 0, oracle_energy = 0;
    for (size_t i = 0; i < actual.size(); ++i) { assert(std::isfinite(actual[i])); const double d = double(actual[i]) - native[i]; delta += d*d; energy += double(native[i])*native[i]; }
    // Independent FP64 physical E4M3/E8M0 oracle over all tokens and 17 rows.
    for (int t = 0; t < N; ++t) for (int s = 0; s < 17; ++s) {
        const int row = (s * (M - 1)) / 16; double sum = 0;
        for (int k = 0; k < K; ++k) {
            const auto *block = weights.data() + (size_t(row) * (K / 256) + k / 256) * 264;
            const int code = block[8 + k % 256], mag = code & 127, ex = mag >> 3, man = mag & 7;
            const double weight = std::ldexp(double(ex ? 8 + man : man) * (code & 128 ? -1 : 1), int(block[(k % 256) / 32]) + (ex ? ex - 137 : -136));
            sum += weight * input[size_t(t) * K + k];
        }
        const size_t i = size_t(t) * M + row; const double d = actual[i] - sum, nd = native[i] - sum;
        oracle_delta += d*d; native_delta += nd*nd; oracle_energy += sum*sum;
    }
    printf("PASS role=%d rows=%d full_native_NMSE=%.9g FP64_sample_NMSE=%.9g native_FP64_NMSE=%.9g scratch=%zu pool_largest=%zu malformed_rejected=6\n", role, N, delta/energy, oracle_delta/oracle_energy, native_delta/oracle_energy, ggml_ds41_mxfp8_hilo_scratch_bytes(role,K,M,N), estimate.largest_request);
    assert(delta/energy < 1e-9 && oracle_delta/oracle_energy < 1e-9 && native_delta/oracle_energy < 1e-10);
    auto *hgraph=ggml_new_graph_custom(ctx,64,false);ggml_build_forward_expand(hgraph,y);
    auto *ngraph=ggml_new_graph_custom(ctx,64,false);
    for(int j=0;j<chunks;++j)ggml_build_forward_expand(ngraph,refs[j]);
    auto time=[&](ggml_cgraph *g) {
        auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend));
        assert(ggml_backend_graph_compute(backend,g)==GGML_STATUS_SUCCESS);
        hipGraph_t capture;hipGraphExec_t executable;
        assert(hipStreamBeginCapture(stream,hipStreamCaptureModeThreadLocal)==hipSuccess);
        assert(ggml_backend_graph_compute_async(backend,g)==GGML_STATUS_SUCCESS);
        assert(hipStreamEndCapture(stream,&capture)==hipSuccess);
        assert(hipGraphInstantiate(&executable,capture,nullptr,nullptr,0)==hipSuccess);
        hipEvent_t begin,end;assert(hipEventCreate(&begin)==hipSuccess&&hipEventCreate(&end)==hipSuccess);
        for(int i=0;i<5;++i)assert(hipGraphLaunch(executable,stream)==hipSuccess);
        assert(hipEventRecord(begin,stream)==hipSuccess);
        for(int i=0;i<100;++i)assert(hipGraphLaunch(executable,stream)==hipSuccess);
        assert(hipEventRecord(end,stream)==hipSuccess&&hipEventSynchronize(end)==hipSuccess);
        float ms=0;assert(hipEventElapsedTime(&ms,begin,end)==hipSuccess);
        hipEventDestroy(begin);hipEventDestroy(end);hipGraphExecDestroy(executable);hipGraphDestroy(capture);return ms/100;
    };
    const float native_ms=time(ngraph),hilo_ms=time(hgraph);
    printf("CAPTURE_TIMING role=%d rows=%d native_ms=%.6f hilo_ms=%.6f speedup=%.4f native_parts=%d\n",role,N,native_ms,hilo_ms,native_ms/hilo_ms,chunks);
    ggml_backend_buffer_free(buffer); ggml_free(ctx); ggml_backend_free(backend);
}
