// Actual checkpoint F32 HC weights, unchanged Sinkhorn and PREVIOUS-pre collapse.
#include "common/mandatory_workspace_cuda_provider.h"
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <algorithm>
#include <cstring>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <hip/hip_runtime.h>
#include <vector>
using namespace luce::common;
extern "C" void hc_f32_rms_dot(const float *, const float *, float *, float *, float, hipStream_t);
extern "C" void hc_f32_rms_dot_packet(const float *, const float *, float *, float *, float, hipStream_t);
static void need(bool v, const char *m) {
  if (!v)
    throw std::runtime_error(m);
}
static void H(hipError_t e) { need(e == hipSuccess, hipGetErrorString(e)); }
static std::vector<float> read(const std::string &p, size_t n) {
  std::ifstream f(p, std::ios::binary);
  need(bool(f), "weight open");
  std::vector<float> v(n);
  f.read((char *)v.data(), n * 4);
  need(size_t(f.gcount()) == n * 4, "weight bytes");
  for (float x : v)
    need(std::isfinite(x), "finite actual weight");
  return v;
}
static std::vector<float> get(ggml_tensor *t) {
  std::vector<float> v(ggml_nelements(t));
  ggml_backend_tensor_get(t, v.data(), 0, v.size() * 4);
  return v;
}
static void compare(const std::vector<float> &a, const std::vector<float> &b, const char *name) {
  double e = 0, d = 0, mx = 0, scale = 0;
  need(a.size() == b.size(), "compare size");
  for (size_t i = 0; i < a.size(); ++i) {
    need(std::isfinite(a[i]) && std::isfinite(b[i]), "finite output");
    double z = double(a[i]) - b[i];
    e += z * z;
    d += double(a[i]) * a[i];
    mx = std::max(mx, std::abs(z));
    scale = std::max(scale, std::abs(double(a[i])));
  }
  printf("ORACLE %s words%zu NMSE%.12g maxabs%.12g maxsignal%.12g\n", name, a.size(), e / std::max(d, 1e-30),
         mx, scale);
  need(d > 0 && e / d < 1e-10 && mx < 2e-4 * std::max(scale, 1.), "unchanged HC oracle threshold");
}
int main(int argc, char **argv) {
  setvbuf(stdout, nullptr, _IONBF, 0);
  try {
    need(argc == 2 && std::getenv("DS41_HC_F32_RMS_DOT_RUN"),
         "reviewed GPU opt-in and actual weight directory required");
    constexpr int D = 5120, K = 20480, N = 2048;
    const float eps = 1e-6f;
    auto weights = read(std::string(argv[1]) + "/hc_attn_fn.weight", K * 24),
         bases = read(std::string(argv[1]) + "/hc_attn_base.weight", 24),
         scales = read(std::string(argv[1]) + "/hc_attn_scale.weight", 3);
    auto backend = ggml_backend_cuda_init(0);
    need(backend, "backend");
    ggml_backend_cuda_set_graphs_disabled_override(true);
    auto metadata = PinnedOwnerPool::create(8u << 20);
    auto bank = MandatoryWorkspaceBank::create_pinned(metadata, 3ull << 30);
    auto provider = std::make_shared<MandatoryWorkspaceCudaProvider>(bank, 256u << 20);
    need(ggml_backend_cuda_set_workspace_provider(backend, provider), "provider");
    auto ctx = ggml_init(
        {size_t(80) * ggml_tensor_overhead() + 2 * ggml_graph_overhead_custom(64, false), nullptr, true});
    need(ctx, "metadata");
    auto *r = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, N);
    auto *w = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, K, 24);
    ggml_set_name(w, "blk.0.hc_attn_fn.weight");
    auto *base = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, 24);
    auto *prev = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4, N);
    auto *norm = ggml_rms_norm(ctx, r, eps);
    auto *mix = ggml_mul_mat(ctx, w, norm);
    int32_t mix_precision;
    std::memcpy(&mix_precision, mix->op_params, sizeof(mix_precision));
    need(mix_precision == GGML_PREC_DEFAULT, "canonical HC default precision metadata");
    need(!(w->type == GGML_TYPE_F32 && mix_precision == GGML_PREC_F32),
         "explicit-precision approximate MMB eligibility false");
    auto *stage = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(stage, mix);
    auto *cguard = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N * 24 + 128);
    auto *candidate = ggml_view_2d(ctx, cguard, 24, N, 24 * 4, 64 * 4);
    auto *pguard = ggml_new_tensor_1d(ctx, GGML_TYPE_F32, N * 8 * 25 + 128);
    auto *partials = ggml_view_1d(ctx, pguard, N * 8 * 25, 64 * 4);
    auto *inputmix = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 24, N);
    auto *pre = ggml_ds4_hc_pre(ctx, inputmix, base, r, 4, 20, scales[0], scales[1], scales[2]);
    auto *split = ggml_cont(ctx, ggml_view_2d(ctx, pre, 24, N, pre->nb[1], size_t(D) * 4));
    need(std::getenv("LUCE_DS4_FUSE_COLLAPSE") && std::string(std::getenv("LUCE_DS4_FUSE_COLLAPSE")) == "1", "public fused collapse policy");
    need(prev->ne[0] == 4 && prev->ne[1] == N, "previous pre public collapse shape");
    auto *collapse = ggml_ds4_hc_collapse(ctx, r, prev, 4);
    auto *suffix = ggml_new_graph_custom(ctx, 64, false);
    ggml_build_forward_expand(suffix, collapse);
    ggml_build_forward_expand(suffix, split);
    auto *buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    need(buffer, "payload");
    ggml_backend_tensor_set(w, weights.data(), 0, weights.size() * 4);
    ggml_backend_tensor_set(base, bases.data(), 0, bases.size() * 4);
    std::vector<float> previous(N * 4);
    for (size_t i = 0; i < previous.size(); ++i)
      previous[i] = .2f + .03f * std::sin(double(i) * .019);
    ggml_backend_tensor_set(prev, previous.data(), 0, previous.size() * 4);
    std::vector<float> guard(64, 123456.75f);
    for (auto *t : {cguard, pguard}) {
      ggml_backend_tensor_set(t, guard.data(), 0, 256);
      ggml_backend_tensor_set(t, guard.data(), ggml_nbytes(t) - 256, 256);
    }
    auto checkguards = [&] {
      for (auto *t : {cguard, pguard}) {
        std::vector<float> a(64), b(64);
        ggml_backend_tensor_get(t, a.data(), 0, 256);
        ggml_backend_tensor_get(t, b.data(), ggml_nbytes(t) - 256, 256);
        need(a == guard && b == guard, "partial/mix guard bands");
      }
    };
    auto stream = (hipStream_t)ggml_backend_cuda_get_stream(backend);
    auto execute = [&](int arm, bool complete) {
      if (arm)
        (arm == 2 ? hc_f32_rms_dot_packet : hc_f32_rms_dot)((const float *)r->data, (const float *)w->data, (float *)partials->data,
                       (float *)candidate->data, eps, stream);
      else
        need(ggml_backend_graph_compute_async(backend, stage) == GGML_STATUS_SUCCESS, "baseline stage");
      if (complete) {
        H(hipMemcpyAsync(inputmix->data, (arm ? candidate : mix)->data, N * 24 * 4, hipMemcpyDeviceToDevice,
                         stream));
        need(ggml_backend_graph_compute_async(backend, suffix) == GGML_STATUS_SUCCESS, "unchanged suffix");
      }
      H(hipGetLastError());
    };
    std::vector<float> x(size_t(K) * N);
    for (float amplitude : {1.f, 1e-6f, 1e8f}) {
      for (size_t i = 0; i < x.size(); ++i) {
        uint32_t z = uint32_t(i) * 747796405u + 2891336453u;
        z = ((z >> ((z >> 28) + 4)) ^ z) * 277803737u;
        x[i] = amplitude * float(int((z ^ (z >> 22)) & 65535) - 32768) / 32768.f;
      }
      ggml_backend_tensor_set(r, x.data(), 0, x.size() * 4);
      execute(0, true);
      ggml_backend_synchronize(backend);
      auto refmix = get(mix), refsplit = get(split), refcollapse = get(collapse);
      std::vector<float> poison(N * 24, NAN);
      H(hipMemsetAsync(partials->data, 0xff, ggml_nbytes(partials), stream));
      ggml_backend_tensor_set(candidate, poison.data(), 0, poison.size() * 4);
      ggml_backend_tensor_set(split, poison.data(), 0, poison.size() * 4);
      H(hipMemsetAsync(collapse->data, 0xff, ggml_nbytes(collapse), stream));
      execute(1, true);
      ggml_backend_synchronize(backend);
      auto oldmix = get(candidate), oldpartials = get(partials), oldsplit = get(split), oldcollapse = get(collapse);
      H(hipMemsetAsync(partials->data, 0xff, ggml_nbytes(partials), stream));
      H(hipMemsetAsync(candidate->data, 0xff, ggml_nbytes(candidate), stream));
      H(hipMemsetAsync(split->data, 0xff, ggml_nbytes(split), stream));
      H(hipMemsetAsync(collapse->data, 0xff, ggml_nbytes(collapse), stream));
      execute(2, true);
      ggml_backend_synchronize(backend);
      auto exact = [](const std::vector<float>& a, const std::vector<float>& b) {
        return a.size()==b.size() && std::memcmp(a.data(), b.data(), a.size()*sizeof(float))==0;
      };
      need(exact(oldpartials,get(partials)), "old/new all partials bitexact");
      need(exact(oldmix,get(candidate)), "old/new mix bitexact");
      need(exact(oldsplit,get(split)) && exact(oldcollapse,get(collapse)), "old/new suffix bitexact");
      printf("PACKET_BITEXACT amplitude%.9g partials%zu mix%zu suffix_PASS\n",amplitude,oldpartials.size(),oldmix.size());
      checkguards();
      need(get(r) == x, "immutable F32 residual");
      auto actual = get(candidate);
      // Numerical-only diagnostics precede the ORIGINAL unchanged gate.
      auto partial_values = get(partials);
      auto dump = [](const char *name, const std::vector<float> &v) {
        std::ofstream f(name, std::ios::binary);
        f.write((const char *)v.data(), v.size() * 4);
        need(bool(f), "diagnostic dump");
      };
      dump("reference-mix.f32", refmix);
      dump("candidate-mix.f32", actual);
      dump("partials.f32", partial_values);
      double diag_error[2] = {}, diag_energy = 0;
      for (int spot = 0; spot < 128; ++spot) {
        const int token = (spot * 67 + 3) % N, row = (spot * 131 + 7) % 24, kprobe = (spot * 137 + 11) % K;
        double ss = 0, dot = 0;
        for (int k = 0; k < K; ++k) {
          double v = x[size_t(token) * K + k];
          ss += v * v;
          dot += v * weights[size_t(row) * K + k];
        }
        double ss_parts = 0;
        float ss_parts_f32 = 0;
        for (int part = 0; part < 8; ++part) {
          float v = partial_values[(token * 8 + part) * 25 + 24];
          ss_parts += v;
          ss_parts_f32 += v;
        }
        const double factor = 1 / std::sqrt(ss / K + eps), truth = dot * factor;
        float normprobe;
        ggml_backend_tensor_get(norm, &normprobe, (size_t(token) * K + kprobe) * 4, 4);
        const float raw = x[size_t(token) * K + kprobe];
        const size_t ix = size_t(token) * 24 + row;
        double db = double(refmix[ix]) - truth, dc = double(actual[ix]) - truth;
        diag_error[0] += db * db;
        diag_error[1] += dc * dc;
        diag_energy += truth * truth;
        printf("DIAG spot%d token%d coeff%d truth%.17g baseline%.9g candidate%.9g base_error%.12g "
               "cand_error%.12g CPUss%.17g partialss%.17g partialss_F32%.9g CPUfactor%.17g normprobe%.9g "
               "rawprobe%.9g baseline_factor%.17g candidate_ratio%.17g\n",
               spot, token, row, truth, refmix[ix], actual[ix], db, dc, ss, ss_parts, ss_parts_f32, factor,
               normprobe, raw, raw ? double(normprobe) / raw : 0, dot ? double(actual[ix]) / dot : 0);
      }
      printf("DIAG_FP64 baseline_NMSE%.17g candidate_NMSE%.17g spots128\n", diag_error[0] / diag_energy,
             diag_error[1] / diag_energy);
      compare(refmix, actual, "all24_mix");
      compare(refsplit, get(split), "Sinkhorn_split");
      need(refcollapse == get(collapse), "previous-pre collapse exact");
      double fp64err[2] = {}, fp64den = 0;
      for (int spot = 0; spot < 128; ++spot) {
        int token = (spot * 67 + 3) % N, row = (spot * 131 + 7) % 24;
        double ss = 0, dot = 0, sumabs = 0;
        for (int k = 0; k < K; ++k) {
          double a = x[size_t(token) * K + k], b = weights[size_t(row) * K + k];
          ss += a * a;
          dot += a * b;
          sumabs += std::abs(a * b);
        }
        double factor = 1 / std::sqrt(ss / K + eps), truth = dot * factor;
        size_t index = size_t(token) * 24 + row;
        for (int arm = 0; arm < 2; ++arm) {
          double value = arm ? actual[index] : refmix[index], err = value - truth;
          fp64err[arm] += err * err;
          double gamma = (K * std::ldexp(1., -24)) / (1 - K * std::ldexp(1., -24));
          need(std::abs(err) <= 4 * gamma * (sumabs * factor + std::abs(truth)) + 1e-12,
               "conditional F32 gamma forward envelope");
        }
        fp64den += truth * truth;
      }
      printf("FP64 amplitude%.9g baseline_NMSE%.12g candidate_NMSE%.12g spots128 "
             "gamma_condition_F32_RN_finite_nooverflow1\n",
             amplitude, fp64err[0] / fp64den, fp64err[1] / fp64den);
      need(fp64err[0] / fp64den < 1e-10 && fp64err[1] / fp64den < 1e-10, "FP64 NMSE threshold");
    }
    // All extreme/FP64/full-output gates complete before capture or timing.
    for (size_t i = 0; i < x.size(); ++i) {
      uint32_t z = uint32_t(i) * 747796405u + 2891336453u;
      z = ((z >> ((z >> 28) + 4)) ^ z) * 277803737u;
      x[i] = float(int((z ^ (z >> 22)) & 65535) - 32768) / 32768.f;
    }
    ggml_backend_tensor_set(r, x.data(), 0, x.size() * 4);
    execute(0, true);
    ggml_backend_synchronize(backend);
    auto normalmix = get(mix), normalsplit = get(split), normalcollapse = get(collapse);
    execute(2, true);
    ggml_backend_synchronize(backend);
    hipGraph_t graph;
    hipGraphExec_t executable;
    H(hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal));
    execute(2, true);
    H(hipStreamEndCapture(stream, &graph));
    H(hipGraphInstantiate(&executable, graph, nullptr, nullptr, 0));
    for (int repeat = 0; repeat < 2; ++repeat) {
      H(hipMemsetAsync(partials->data, 0xff, ggml_nbytes(partials), stream));
      H(hipMemsetAsync(candidate->data, 0xff, ggml_nbytes(candidate), stream));
      H(hipMemsetAsync(split->data, 0xff, ggml_nbytes(split), stream));
      H(hipMemsetAsync(collapse->data, 0xff, ggml_nbytes(collapse), stream));
      H(hipGraphLaunch(executable, stream));
      H(hipStreamSynchronize(stream));
      compare(normalmix, get(candidate), "captured_mix");
      compare(normalsplit, get(split), "captured_split");
      need(normalcollapse == get(collapse), "captured previous collapse exact");
      checkguards();
    }
    H(hipGraphExecDestroy(executable));
    H(hipGraphDestroy(graph));
    printf("CAPTURE two_replays_PASS partialbytes%zu providerused%zu physical%zu\n", ggml_nbytes(partials),
           bank->snapshot().used, bank->snapshot().physical);
    for (bool complete : {false, true}) {
      for (int arm : {1, 2}) {
        execute(arm, complete);
        ggml_backend_synchronize(backend);
      }
      for (int arm : {1, 2, 2, 1, 1, 2, 2, 1}) {
        hipEvent_t a, b;
        H(hipEventCreate(&a));
        H(hipEventCreate(&b));
        auto cpu_begin = std::chrono::steady_clock::now();
        H(hipEventRecord(a, stream));
        for (int n = 0; n < 32; ++n)
          execute(arm, complete);
        H(hipEventRecord(b, stream));
        H(hipEventSynchronize(b));
        double wall_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - cpu_begin).count();
        float ms;
        H(hipEventElapsedTime(&ms, a, b));
        printf("WINDOW complete%d arm%d calls32 event_ms%.9g CPU_batch_ms%.9g CPU_mean_ms%.9g\n",
               int(complete), arm, ms / 32, wall_ms, wall_ms / 32);
        H(hipEventDestroy(a));
        H(hipEventDestroy(b));
      }
    }
    H(hipMemsetAsync(partials->data, 0xff, ggml_nbytes(partials), stream));
    H(hipMemsetAsync(candidate->data, 0xff, ggml_nbytes(candidate), stream));
    H(hipMemsetAsync(split->data, 0xff, ggml_nbytes(split), stream));
    H(hipMemsetAsync(collapse->data, 0xff, ggml_nbytes(collapse), stream));
    execute(2, true);
    ggml_backend_synchronize(backend);
    compare(normalmix, get(candidate), "post_timing_mix");
    compare(normalsplit, get(split), "post_timing_split");
    need(normalcollapse == get(collapse) && get(r) == x, "post_timing residual/collapse");
    checkguards();
    need(get(w) == weights && get(base) == bases && get(prev) == previous,
         "immutable actual weights and previous coefficients");
    ggml_backend_synchronize(backend);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_cuda_trim_pool(backend);
    need(ggml_backend_cuda_clear_workspace_provider(0, provider), "provider detach");
    ggml_backend_free(backend);
    provider->context_destroyed();
    need(bank->snapshot().used == 0, "refund");
    puts("ALL_CHECKS_PASS F32_RMS_DOT_splitK8 no_production_change");
    return 0;
  } catch (const std::exception &e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
  }
}
