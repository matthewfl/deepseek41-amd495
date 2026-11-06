// Actual checkpoint HC projection through the ordinary GGML backend dispatcher.
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include <hip/hip_runtime.h>
#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <string>
#include <fstream>
#include <chrono>
#include <cstring>
#include <algorithm>
using namespace luce::common;
#define H(x) assert((x) == hipSuccess)
static std::vector<float> load(const std::string &p, size_t n) {
    std::ifstream f(p, std::ios::binary);
    assert(f);
    std::vector<float> v(n);
    f.read((char *)v.data(), n * 4);
    assert(size_t(f.gcount()) == n * 4);
    return v;
}
static std::vector<float> get(ggml_tensor *t) {
    std::vector<float> v(ggml_nelements(t));
    ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
    return v;
}
static void compare(const std::vector<float> &a, const std::vector<float> &b, const char *name) {
    assert(a.size() == b.size());
    double err = 0, den = 0, mx = 0, scale = 0;
    size_t different = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        assert(std::isfinite(a[i]) && std::isfinite(b[i]));
        double d = double(a[i]) - b[i];
        err += d * d;
        den += double(a[i]) * a[i];
        mx = std::max(mx, fabs(d));
        scale = std::max(scale, fabs(double(a[i])));
        different += memcmp(&a[i], &b[i], 4) != 0;
    }
    printf("ORACLE %s words=%zu different=%zu NMSE=%.12g maxabs=%.12g maxsignal=%.12g\n", name,
           a.size(), different, err / std::max(den, 1e-30), mx, scale);
    assert(den > 0 && err / den < 1e-10 && mx < 2e-4 * std::max(scale, 1.));
}
int main(int argc, char **argv) {
    assert(argc == 2);
    setvbuf(stdout, nullptr, _IONBF, 0);
    constexpr int D = 5120, K = 20480, N = 2048;
    auto pool = PinnedOwnerPool::create(8 << 20);
    auto bank = MandatoryWorkspaceBank::create_pinned(pool, size_t(3) << 30);
    auto provider = std::make_shared<MandatoryWorkspaceCudaProvider>(bank, size_t(1) << 30, pool);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    assert(ggml_backend_cuda_set_workspace_provider(backend, provider));
    ggml_backend_cuda_set_graphs_disabled_override(true);
    auto c = ggml_init(
        {ggml_tensor_overhead() * 40 + ggml_graph_overhead_custom(64, false), nullptr, true});
    assert(c);
    auto *r = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, N);
    auto *w = ggml_new_tensor_2d(c, GGML_TYPE_F32, K, 24);
    ggml_set_name(w, "blk.0.hc_attn_fn.weight");
    auto *base = ggml_new_tensor_1d(c, GGML_TYPE_F32, 24);
    auto *block = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, N);
    auto *norm = ggml_rms_norm(c, r, 1e-6f);
    auto *mix = ggml_mul_mat(c, w, norm);
    ggml_mul_mat_set_prec(mix, GGML_PREC_F32);
    auto scales = load(std::string(argv[1]) + "/hc_attn_scale.weight", 3);
    auto *pre = ggml_ds4_hc_pre(c, mix, base, r, 4, 20, scales[0], scales[1], scales[2]);
    auto *split = ggml_view_2d(c, pre, 24, N, pre->nb[1], D * 4);
    auto *next = ggml_ds4_hc_post(c, r, block, split, 4);
    auto *coeff = ggml_view_2d(c, pre, 4, N, pre->nb[1], D * 4);
    auto *collapse = ggml_ds4_hc_collapse(c, r, coeff, 4);
    auto *g = ggml_new_graph_custom(c, 64, false);
    for (auto *t : {norm, mix, pre, next, collapse}) {
        ggml_set_output(t);
        ggml_build_forward_expand(g, t);
    }
    auto buffer = ggml_backend_alloc_ctx_tensors(c, backend);
    assert(buffer);
    auto weights = load(std::string(argv[1]) + "/hc_attn_fn.weight", K * 24);
    auto bases = load(std::string(argv[1]) + "/hc_attn_base.weight", 24);
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size() * 4);
    ggml_backend_tensor_set(base, bases.data(), 0, bases.size() * 4);
    std::vector<float> row(K);
    for (int t = 0; t < N; ++t) {
        for (int i = 0; i < K; ++i) {
            unsigned z = unsigned(size_t(t) * K + i) * 747796405u + 2891336453u;
            z = ((z >> ((z >> 28) + 4)) ^ z) * 277803737u;
            row[i] = (int((z ^ (z >> 22)) & 65535) - 32768) / 32768.f;
        }
        ggml_backend_tensor_set(r, row.data(), size_t(t) * K * 4, K * 4);
        ggml_backend_tensor_set(block, row.data(), size_t(t) * D * 4, D * 4);
    }
    for (auto *t : {r, w, norm, mix, pre, next}) {
        hipPointerAttribute_t p{};
        H(hipPointerGetAttributes(&p, t->data));
        printf("OWNER %s ptr=%p type=%d bytes=%zu buft=%s\n", t->name, t->data, int(p.type),
               ggml_nbytes(t), ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer)));
    }
    auto run = [&](bool alt) {
        setenv("LUCE_DS41_HC_F32_LT_CONTROL", alt ? "1" : "0", 1);
        assert(ggml_backend_graph_compute(backend, g) == GGML_STATUS_SUCCESS);
    };
    run(false);
    const auto baseline_physical = bank->snapshot();
    std::vector<std::vector<float>> ref;
    for (auto *t : {norm, mix, pre, next, collapse})
        ref.push_back(get(t));
    // Same-name tails must remain ordinary backend operations, even when opt-in.
    for (int tail : {1, 2047}) {
        auto gc = ggml_init(
            {ggml_tensor_overhead() * 8 + ggml_graph_overhead_custom(16, false), nullptr, true});
        assert(gc);
        auto *gx = ggml_new_tensor_2d(gc, GGML_TYPE_F32, K, tail);
        auto *gy = ggml_mul_mat(gc, w, gx);
        ggml_mul_mat_set_prec(gy, GGML_PREC_F32);
        ggml_set_output(gy);
        auto *gg = ggml_new_graph_custom(gc, 16, false);
        ggml_build_forward_expand(gg, gy);
        auto gb = ggml_backend_alloc_ctx_tensors(gc, backend);
        assert(gb);
        for (int t = 0; t < tail; ++t) {
            for (int k = 0; k < K; ++k)
                row[k] = float((k * 17 + t * 31) % 257 - 128) / 256.f;
            ggml_backend_tensor_set(gx, row.data(), size_t(t) * K * 4, K * 4);
        }
        setenv("LUCE_DS41_HC_F32_LT_CONTROL", "0", 1);
        assert(ggml_backend_graph_compute(backend, gg) == GGML_STATUS_SUCCESS);
        auto expected = get(gy);
        setenv("LUCE_DS41_HC_F32_LT_CONTROL", "1", 1);
        assert(ggml_backend_graph_compute(backend, gg) == GGML_STATUS_SUCCESS);
        auto actual = get(gy);
        assert(!memcmp(actual.data(), expected.data(), actual.size() * 4));
        printf("PASS tail_guard_N%d bitexact\n", tail);
        ggml_backend_buffer_free(gb);
        ggml_free(gc);
    }
    ggml_set_name(w, "unrelated_f32_projection.weight");
    run(true);
    assert(get(mix) == ref[1]);
    ggml_set_name(w, "blk.0.hc_attn_fn.weight");
    puts("PASS nonHC_name_guard bitexact");
    // Before any eligible opt-in run, capture must use the initialized SGEMM fallback.
    {
        auto cs = (hipStream_t)ggml_backend_cuda_get_stream(backend);
        hipGraph_t cg;
        hipGraphExec_t ce;
        setenv("LUCE_DS41_HC_F32_LT_CONTROL", "1", 1);
        H(hipStreamBeginCapture(cs, hipStreamCaptureModeThreadLocal));
        assert(ggml_backend_graph_compute_async(backend, g) == GGML_STATUS_SUCCESS);
        H(hipStreamEndCapture(cs, &cg));
        H(hipGraphInstantiate(&ce, cg, nullptr, nullptr, 0));
        H(hipGraphLaunch(ce, cs));
        H(hipStreamSynchronize(cs));
        assert(get(mix) == ref[1]);
        H(hipGraphExecDestroy(ce));
        H(hipGraphDestroy(cg));
        puts("PASS cold_capture_fallback bitexact_before_first_eligible_optin");
    }
    run(true);
    const auto candidate_physical = bank->snapshot();
    assert(candidate_physical.used == baseline_physical.used);
    printf("PHYSICAL baseline_used=%zu candidate_used=%zu peak=%zu opaque=%zu\n",
           baseline_physical.used, candidate_physical.used, candidate_physical.peak,
           candidate_physical.opaque);
    auto candidate_mix = get(mix);
    int j = 0;
    for (auto *t : {norm, mix, pre, next, collapse})
        compare(ref[j++], get(t),
                t == norm   ? "norm"
                : t == mix  ? "mix"
                : t == pre  ? "HCpre_working_split"
                : t == next ? "HCpost"
                            : "collapse");
    double er = 0, ec = 0, den = 0, mx = 0, mc = 0;
    for (int spot = 0; spot < 64; ++spot) {
        int m = (spot * 7 + 1) % 24, t = (spot * 31 + 3) % N;
        ggml_backend_tensor_get(norm, row.data(), size_t(t) * K * 4, K * 4);
        double dot = 0;
        for (int k = 0; k < K; ++k)
            dot += double(weights[size_t(m) * K + k]) * row[k];
        double d = ref[1][size_t(t) * 24 + m] - dot;
        er += d * d;
        double dc = candidate_mix[size_t(t) * 24 + m] - dot;
        ec += dc * dc;
        mc = std::max(mc, fabs(dc));
        den += dot * dot;
        mx = std::max(mx, fabs(d));
    }
    printf("FP64 mix spots64 baseline_NMSE=%.12g baseline_maxabs=%.12g candidate_NMSE=%.12g "
           "candidate_maxabs=%.12g\n",
           er / den, mx, ec / den, mc);
    assert(er / den < 1e-9 && ec / den < 1e-9);
    auto stream = (hipStream_t)ggml_backend_cuda_get_stream(backend);
    hipGraph_t graph;
    hipGraphExec_t exec;
    H(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    assert(ggml_backend_graph_compute_async(backend, g) == GGML_STATUS_SUCCESS);
    H(hipStreamEndCapture(stream, &graph));
    H(hipGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
    for (int repeat = 0; repeat < 3; ++repeat) {
        H(hipGraphLaunch(exec, stream));
        H(hipStreamSynchronize(stream));
        j = 0;
        for (auto *t : {norm, mix, pre, next, collapse})
            compare(ref[j++], get(t), "capture");
    }
    H(hipGraphExecDestroy(exec));
    H(hipGraphDestroy(graph));
    for (bool alt : {false, true, true, false}) {
        for (int i = 0; i < 2; ++i)
            run(alt);
        auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < 7; ++i)
            run(alt);
        auto t1 = std::chrono::steady_clock::now();
        printf("WINDOW arm=%d whole_HC_ms=%.9g\n", alt,
               std::chrono::duration<double, std::milli>(t1 - t0).count() / 7);
    }
    auto after = get(w);
    assert(!memcmp(after.data(), weights.data(), weights.size() * 4));
    printf("PHYSICAL bank_used=%zu no_Lt_device_workspace=1\n", bank->snapshot().used);
    ggml_backend_buffer_free(buffer);
    ggml_free(c);
    assert(ggml_backend_cuda_set_workspace_provider(backend, {}));
    ggml_backend_free(backend);
    provider->context_destroyed();
    provider.reset();
    assert(!bank->snapshot().used);
    puts("PASS actual_HC_F32_full_outputs_capture_source_immutable_refund");
}
