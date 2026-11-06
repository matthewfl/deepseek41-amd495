// Model-free contention discriminator. Exact maintained graph helpers + frozen HIP operators.
#include "deepseek4/deepseek4_graph.cpp"
#include "deepseek4/packed_prefill_ffn_graph.h"
#include "ggml-cuda.h"
#include "ggml-cuda-workspace.h"
#include "ggml-ds41-prefill-two-pass.h"
#include "ggml-cuda/ds4-causal.h"
#include "common/mandatory_workspace_cuda_provider.h"
#include "common/hip_wait_policy.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <numeric>
#include <random>
#include <dlfcn.h>
using namespace luce::common;
#define HC(x)                                                                                      \
    do {                                                                                           \
        auto hip_status_result = (x);                                                              \
        if (hip_status_result != hipSuccess)                                                       \
            throw std::runtime_error(hipGetErrorString(hip_status_result));                        \
    } while (0)
static void need(bool ok, const char *s) {
    if (!ok)
        throw std::runtime_error(s);
}
constexpr int D = 5120, I = 2304, E = 384, R = 6, T = 2048, S = 4, N = S * T, AH = 64, AD = 512,
              COMP = 65536, START = 131072 - T;
static float value(size_t i, unsigned seed) {
    uint32_t x = uint32_t(i) + seed * 0x9e3779b9u;
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    return (float(x & 65535) / 65535.f - .5f) * .5f;
}
using Bank = MandatoryWorkspaceBank;
struct Host {
    std::shared_ptr<PinnedGraphMetadata> owner;
    size_t bytes;
    Host(std::shared_ptr<PinnedOwnerPool> p, std::shared_ptr<MandatoryWorkspaceCudaProvider> v,
         size_t n)
        : bytes(n) {
        size_t charge = (n + 4095) / 4096 * 4096;
        auto t = v->reserve(charge, ggml_cuda_workspace_kind::HostGraphBuffer);
        need(bool(t), "pinned reference admission");
        owner = PinnedGraphMetadata::create(p, charge, std::move(t));
    }
    void *data() { return owner->data(); }
};
static std::unique_ptr<Host> snapshot(ggml_tensor *t, std::shared_ptr<PinnedOwnerPool> p,
                                      std::shared_ptr<MandatoryWorkspaceCudaProvider> v) {
    auto h = std::make_unique<Host>(p, v, ggml_nbytes(t));
    ggml_backend_tensor_get(t, h->data(), 0, h->bytes);
    if (t->type == GGML_TYPE_F32) {
        auto *values = static_cast<const float *>(h->data());
        double energy = 0;
        float peak = 0;
        for (size_t i = 0; i < h->bytes / 4; ++i) {
            need(std::isfinite(values[i]), "full serial reference finite");
            energy += double(values[i]) * values[i];
            peak = std::max(peak, std::abs(values[i]));
        }
        need(energy > 1e-25, "nontrivial reference signal");
        printf("FINITE words=%zu energy=%.9g maxabs=%.9g\n", h->bytes / 4, energy, peak);
    }
    return h;
}
static void exact(ggml_tensor *t, Host &ref, Host &scratch, const char *label) {
    need(ggml_nbytes(t) == ref.bytes, "reference size");
    for (size_t off = 0; off < ref.bytes; off += scratch.bytes) {
        size_t n = std::min(scratch.bytes, ref.bytes - off);
        ggml_backend_tensor_get(t, scratch.data(), off, n);
        need(!memcmp(scratch.data(), static_cast<char *>(ref.data()) + off, n), label);
    }
    printf("CHECK exact %s bytes=%zu\n", label, ref.bytes);
}
struct Weights {
    std::shared_ptr<Bank> bank;
    std::vector<void *> ptrs;
    std::vector<Bank::Ticket> tickets;
    std::vector<size_t> sizes;
    std::vector<std::string> files;
    std::array<std::vector<uint8_t>, 3> base;
    std::array<uint64_t, E * 6> table{};
    std::array<uint8_t, E> formats{};
    Weights(std::shared_ptr<Bank> b) : bank(b) {
        ptrs.reserve(E * 3 + 48 * 6);
        tickets.reserve(ptrs.capacity());
        sizes.reserve(ptrs.capacity());
        files.reserve(ptrs.capacity());
        formats.fill(16);
    }
    void *put(const void *p, size_t bytes, std::string file = {}) {
        auto t = bank->try_acquire((bytes + (2u << 20) - 1) / (2u << 20) * (2u << 20),
                                   Bank::Domain::Foreground);
        need(bool(t), "weight admission");
        void *d = nullptr;
        HC(hipMalloc(&d, bytes));
        t.mark_materialized();
        ptrs.push_back(d);
        tickets.push_back(std::move(t));
        sizes.push_back(bytes);
        files.push_back(std::move(file));
        HC(hipMemcpy(d, p, bytes, hipMemcpyHostToDevice));
        return d;
    }
    void initialize(const std::string &dir) {
        std::mt19937 rng(495);
        for (int role = 0; role < 3; ++role) {
            auto type = role == 2 ? GGML_TYPE_Q2_K : GGML_TYPE_IQ2_XXS;
            size_t bytes = ggml_row_size(type, role == 2 ? I : D) * (role == 2 ? D : I),
                   block = ggml_type_size(type);
            base[role].resize(bytes);
            for (auto &x : base[role])
                x = uint8_t(rng());
            for (int e = 0; e < E; ++e) {
                auto v = base[role];
                decorate(v, role, e, block);
                table[role * E + e] = uint64_t(put(v.data(), v.size()));
            }
        }
        for (int e = 0; e < 48; ++e) {
            formats[e] = 4;
            for (int slot = 0; slot < 6; ++slot) {
                int role = slot % 3, k = role == 2 ? I : D, m = role == 2 ? D : I;
                size_t bytes = size_t(k) * m / (slot < 3 ? 2 : 32);
                auto path =
                    dir + "/expert-" + std::to_string(e) + "-" + std::to_string(slot) + ".bin";
                std::ifstream f(path, std::ios::binary | std::ios::ate);
                need(bool(f) && size_t(f.tellg()) == bytes, "official native payload size");
                f.seekg(0);
                std::vector<char> v(bytes);
                f.read(v.data(), bytes);
                need(bool(f), "native read");
                table[slot * E + e] = uint64_t(put(v.data(), bytes, path));
            }
        }
        printf("WEIGHTS physical_bytes=%zu active_compact=336 active_native=48 "
               "unused_compact_native48_retained_and_charged=1 "
               "official_versions_not_authenticated=1\n",
               std::accumulate(sizes.begin(), sizes.end(), size_t(0)));
    }
    static void decorate(std::vector<uint8_t> &v, int role, int e, size_t block) {
        auto scale = ggml_fp32_to_fp16(.0005f + e * .0000005f + role * .00001f),
             minimum = ggml_fp32_to_fp16(.0002f + e * .0000002f);
        for (size_t at = 0; at < v.size(); at += block) {
            memcpy(v.data() + at + (role == 2 ? 80 : 0), &scale, 2);
            if (role == 2)
                memcpy(v.data() + at + 82, &minimum, 2);
            v[at + (role == 2 ? 16 : 2)] ^= uint8_t(e);
            v[at + (role == 2 ? 17 : 3)] ^= uint8_t(e >> 8);
        }
    }
    void verify(Host &scratch) {
        for (size_t a = 0; a < ptrs.size(); ++a) {
            std::vector<uint8_t> expected;
            if (a < size_t(E * 3)) {
                int role = a / E, e = a % E;
                expected = base[role];
                decorate(expected, role, e,
                         ggml_type_size(role == 2 ? GGML_TYPE_Q2_K : GGML_TYPE_IQ2_XXS));
            } else {
                std::ifstream f(files[a], std::ios::binary);
                expected.resize(sizes[a]);
                f.read((char *)expected.data(), expected.size());
                need(bool(f), "source reread");
            }
            for (size_t off = 0; off < sizes[a]; off += scratch.bytes) {
                size_t n = std::min(scratch.bytes, sizes[a] - off);
                HC(hipMemcpy(scratch.data(), static_cast<char *>(ptrs[a]) + off, n,
                             hipMemcpyDeviceToHost));
                need(!memcmp(scratch.data(), expected.data() + off, n),
                     "full source weight immutability");
            }
        }
        puts("CHECK all compact/native weight bytes unchanged");
    }
    ~Weights() {
        for (size_t a = 0; a < ptrs.size(); ++a) {
            HC(hipFree(ptrs[a]));
            bank->retire_after_physical_free(std::move(tickets[a]), false);
        }
    }
};
struct Ffn {
    DeepSeek4Weights w;
    ggml_context *c = nullptr;
    ggml_backend_buffer_t wb = nullptr, buffer = nullptr;
    ggml_cgraph *g = nullptr;
    PackedPrefillFfnGraph packed;
    std::array<PackedPrefillFfnSegment, S> segments{};
    std::shared_ptr<const void> lease = std::make_shared<int>(7);
    std::vector<uint64_t> journal;
    Ffn(ggml_backend_t b, Weights &weights) {
        w.n_layer = 1;
        w.n_embd = D;
        w.n_expert = E;
        w.n_expert_used = R;
        w.n_ff_exp = I;
        w.n_hash_layer = 0;
        w.layers.resize(1);
        w.ctx = ggml_init({4u << 20, nullptr, true});
        need(w.ctx, "weights metadata");
        auto &l = w.layers[0];
        l.ffn_norm = ggml_new_tensor_1d(w.ctx, GGML_TYPE_F32, D);
        l.ffn_gate_inp = ggml_new_tensor_2d(w.ctx, GGML_TYPE_BF16, D, E);
        l.ffn_exp_probs_b = ggml_new_tensor_1d(w.ctx, GGML_TYPE_F32, E);
        l.ffn_gate_shexp = ggml_new_tensor_2d(w.ctx, GGML_TYPE_MXFP8, D, I);
        l.ffn_up_shexp = ggml_new_tensor_2d(w.ctx, GGML_TYPE_MXFP8, D, I);
        l.ffn_down_shexp = ggml_new_tensor_2d(w.ctx, GGML_TYPE_MXFP8, I, D);
        l.adaptive_expert_pointers = ggml_new_tensor_2d(w.ctx, GGML_TYPE_I64, E, 6);
        l.adaptive_expert_formats = ggml_new_tensor_1d(w.ctx, GGML_TYPE_I8, E);
        wb = ggml_backend_alloc_ctx_tensors(w.ctx, b);
        need(wb, "weight buffer");
        std::vector<float> f(D);
        for (int i = 0; i < D; ++i)
            f[i] = .9f + float(i % 113) * .001f;
        ggml_backend_tensor_set(l.ffn_norm, f.data(), 0, D * 4);
        std::vector<ggml_bf16_t> router(D * E);
        for (size_t i = 0; i < router.size(); ++i)
            router[i] = ggml_fp32_to_bf16(value(i, 42) * .01f);
        ggml_backend_tensor_set(l.ffn_gate_inp, router.data(), 0, router.size() * 2);
        f.assign(E, 0);
        ggml_backend_tensor_set(l.ffn_exp_probs_b, f.data(), 0, E * 4);
        for (auto *t : {l.ffn_gate_shexp, l.ffn_up_shexp, l.ffn_down_shexp}) {
            std::vector<uint8_t> v(ggml_nbytes(t));
            std::mt19937 rng(unsigned(t->ne[0]) + 17);
            for (size_t at = 0; at < v.size(); at += 264) {
                for (int j = 0; j < 8; ++j)
                    v[at + j] = 119;
                for (int j = 8; j < 264; ++j)
                    v[at + j] = uint8_t((rng() % 2 ? 128 : 0) | uint8_t(48 + rng() % 24));
            }
            ggml_backend_tensor_set(t, v.data(), 0, v.size());
        }
        ggml_backend_tensor_set(l.adaptive_expert_pointers, weights.table.data(), 0,
                                sizeof(weights.table));
        ggml_backend_tensor_set(l.adaptive_expert_formats, weights.formats.data(), 0,
                                sizeof(weights.formats));
        c = ggml_init({16u << 20, nullptr, true});
        need(c, "FFN graph metadata");
        g = ggml_new_graph_custom(c, 4096, false);
        journal.assign(2 * E + sizeof(ds41_sample_tail) / 8, 0);
        for (int s = 0; s < S; ++s) {
            auto &seg = segments[s];
            seg.input = ggml_new_tensor_2d(c, GGML_TYPE_F32, D, T);
            seg.journal = ggml_new_tensor_1d(c, GGML_TYPE_I64, journal.size());
            seg.request_hash = 101 + s;
            seg.first_position = START;
            seg.owner = lease;
        }
        packed = deepseek4_define_packed_prefill_ffn(c, g, w, 0, segments.data(), S, lease);
        for (int s = 0; s < S; ++s)
            for (auto *t : {packed.normalized[s], packed.ids[s], packed.routing[s]})
                ggml_set_output(t);
        ggml_set_output(packed.producer->src[6]);
        buffer = ggml_backend_alloc_ctx_tensors(c, b);
        need(buffer, "FFN union graph buffer");
        f.resize(D);
        for (int s = 0; s < S; ++s) {
            for (int row = 0; row < T; ++row) {
                for (int k = 0; k < D; ++k)
                    f[k] = value(size_t(row) * D + k, 100 + s);
                ggml_backend_tensor_set(segments[s].input, f.data(), size_t(row) * D * 4, D * 4);
            }
        }
        int shared_gemms = 0;
        for (int i = 0; i < ggml_graph_n_nodes(g); ++i) {
            auto *t = ggml_graph_node(g, i);
            if (t->op == GGML_OP_MUL_MAT &&
                (t->src[0] == l.ffn_gate_shexp || t->src[0] == l.ffn_up_shexp ||
                 t->src[0] == l.ffn_down_shexp))
                ++shared_gemms;
        }
        need(shared_gemms == 3, "complete shared gate/up/down");
        printf("FFN nodes=%d shared_GEMMs=%d shared_codec=MXFP8 router=BF16 rows=8192 "
               "graph_buffer_bytes=%zu bulk_scratch=%zu\n",
               ggml_graph_n_nodes(g), shared_gemms, ggml_backend_buffer_get_size(buffer),
               ggml_nbytes(packed.producer->src[5]));
        reset();
    }
    void reset() {
        for (int s = 0; s < S; ++s) {
            std::fill(journal.begin(), journal.end(), 0);
            auto *tail = reinterpret_cast<ds41_sample_tail *>(journal.data() + 2 * E);
            tail->magic = DS41_SAMPLE_MAGIC;
            tail->enabled = 1;
            tail->request_hash = segments[s].request_hash;
            tail->base_position = START;
            tail->epoch = 37;
            tail->cadence = 32;
            ggml_backend_tensor_set(segments[s].journal, journal.data(), 0, journal.size() * 8);
        }
    }
    ~Ffn() {
        ggml_backend_buffer_free(buffer);
        ggml_free(c);
        ggml_backend_buffer_free(wb);
        ggml_free(w.ctx);
        w.ctx = nullptr;
    }
};
struct Attn {
    ggml_context *c;
    ggml_backend_buffer_t buffer;
    ggml_cgraph *g;
    ggml_tensor *q, *kv, *top, *sink, *out;
    int id;
    Attn(ggml_backend_t b, int index) : id(index) {
        c = ggml_init(
            {64 * ggml_tensor_overhead() + ggml_graph_overhead_custom(64, false), nullptr, true});
        need(c, "attention metadata");
        q = ggml_new_tensor_3d(c, GGML_TYPE_F32, AD, T, AH);
        kv = ggml_new_tensor_3d(c, GGML_TYPE_F16, AD, COMP + T + 128, 1);
        top = ggml_new_tensor_2d(c, GGML_TYPE_I32, 512, T);
        sink = ggml_new_tensor_1d(c, GGML_TYPE_F32, AH);
        out = ggml_flash_attn_ext(c, q, kv, kv, nullptr, 1.f / sqrtf(512.f), 0, 0);
        ggml_flash_attn_ext_add_sinks(out, sink);
        ggml_flash_attn_ext_set_prec(out, GGML_PREC_F32);
        ggml_flash_attn_ext_set_ds4_sparse(out, T + 128, 128, -512, 32);
        ggml_flash_attn_ext_set_ds4_indexer_topk(out, top);
        ggml_flash_attn_ext_set_ds4_inverse_rope(out, START, 10000, 1, 0, 1, 32, 1, 4096, true);
        ggml_flash_attn_ext_set_ds4_causal_ratio(out, 2);
        need(ggml_ds41_prefill_two_pass_eligible(out), "attention structural eligibility");
        g = ggml_new_graph_custom(c, 64, false);
        ggml_build_forward_expand(g, out);
        buffer = ggml_backend_alloc_ctx_tensors(c, b);
        need(buffer, "attention independent buffer");
        std::vector<float> f(65536);
        for (size_t off = 0; off < size_t(AH) * T * AD; off += f.size()) {
            size_t n = std::min(f.size(), size_t(AH) * T * AD - off);
            for (size_t j = 0; j < n; ++j)
                f[j] = value(off + j, 200 + id);
            ggml_backend_tensor_set(q, f.data(), off * 4, n * 4);
        }
        std::vector<half> h(65536);
        for (size_t off = 0; off < ggml_nelements(kv); off += h.size()) {
            size_t n = std::min(h.size(), size_t(ggml_nelements(kv)) - off);
            for (size_t j = 0; j < n; ++j)
                h[j] = __float2half_rn(value(off + j, 300 + id));
            ggml_backend_tensor_set(kv, h.data(), off * 2, n * 2);
        }
        std::vector<int> ids(T * 512);
        for (int t = 0; t < T; ++t) {
            int vis = (START + t + 1) / 2, step = vis / 512 + 1;
            while (std::gcd(step, vis) != 1)
                ++step;
            for (int j = 0; j < 512; ++j)
                ids[t * 512 + j] = (j * step + t * 37 + id * 101) % vis;
        }
        ggml_backend_tensor_set(top, ids.data(), 0, ids.size() * 4);
        f.resize(AH);
        for (int j = 0; j < AH; ++j)
            f[j] = value(j, 400 + id);
        ggml_backend_tensor_set(sink, f.data(), 0, f.size() * 4);
        printf("ATTENTION member=%d position=%d..%d buffer=%zu distinct_owner=1\n", id, START,
               START + T - 1, ggml_backend_buffer_get_size(buffer));
    }
    ~Attn() {
        ggml_backend_buffer_free(buffer);
        ggml_free(c);
    }
};
static void coefficients(int pair, int position, float &c, float &s) {
    const float base = std::pow(10000.f, -2.f / 64.f);
    double theta = pair ? double(position) * std::pow(double(base), pair) : double(position);
    constexpr double tau = 6.2831853071795864769;
    theta -= tau * std::floor(theta / tau);
    c = std::cos(float(theta));
    s = std::sin(float(theta));
}
static void attention_oracle(const Attn &o, Host &result) {
    double error = 0, power = 0, maxabs = 0;
    auto *actual = static_cast<const float *>(result.data());
    for (int sample = 0; sample < 32; ++sample) {
        const int t = sample * 61 % T, h = sample * 13 % AH, dim = sample * 37 % AD;
        const auto visible = ds4_causal_visibility(t, T, T + 128, COMP, 128, START, 2);
        std::vector<int> rows;
        for (int r = visible.raw_first; r <= visible.raw_last; ++r)
            rows.push_back(r);
        const int count = (START + t + 1) / 2;
        int step = count / 512 + 1;
        while (std::gcd(step, count) != 1)
            ++step;
        for (int j = 0; j < 512; ++j) {
            int r = (j * step + t * 37 + o.id * 101) % count;
            if (T + 128 + r <= visible.comp_last)
                rows.push_back(T + 128 + r);
        }
        float query[AD];
        for (int d = 0; d < AD; d += 2) {
            float a = value((size_t(h) * T + t) * AD + d, 200 + o.id),
                  b = value((size_t(h) * T + t) * AD + d + 1, 200 + o.id);
            if (d >= 448) {
                float c, s;
                coefficients((d - 448) / 2, START + t, c, s);
                float old = a;
                a = a * c - b * s;
                b = old * s + b * c;
            }
            query[d] = __half2float(__float2half_rn(a));
            query[d + 1] = __half2float(__float2half_rn(b));
        }
        std::vector<double> scores;
        double largest = value(h, 400 + o.id);
        for (int r : rows) {
            double dot = 0;
            for (int d = 0; d < AD; ++d)
                dot += double(query[d]) *
                       __half2float(__float2half_rn(value(size_t(r) * AD + d, 300 + o.id)));
            dot *= 1.f / std::sqrt(float(AD));
            scores.push_back(dot);
            largest = std::max(largest, dot);
        }
        double denom = std::exp(double(value(h, 400 + o.id)) - largest), a = 0, b = 0;
        int d0 = dim & ~1;
        for (size_t j = 0; j < rows.size(); ++j) {
            double p = std::exp(scores[j] - largest);
            denom += p;
            a += p * __half2float(__float2half_rn(value(size_t(rows[j]) * AD + d0, 300 + o.id)));
            b +=
                p * __half2float(__float2half_rn(value(size_t(rows[j]) * AD + d0 + 1, 300 + o.id)));
        }
        a /= denom;
        b /= denom;
        if (dim >= 448) {
            float c, s;
            coefficients((d0 - 448) / 2, -START - t, c, s);
            double old = a;
            a = a * c - b * s;
            b = old * s + b * c;
        }
        double ref = (dim & 1) ? b : a, diff = actual[(size_t(t) * AH + h) * AD + dim] - ref;
        error += diff * diff;
        power += ref * ref;
        maxabs = std::max(maxabs, std::abs(diff));
    }
    printf("FP64_ATTENTION member=%d spots=32 NMSE=%.12g maxabs=%.12g\n", o.id, error / power,
           maxabs);
    need(power > 0 && error / power < 1e-4 && maxabs < 1e-3, "independent attention FP64 spots");
}

int main(int argc, char **argv) try {
    need(argc == 3 && std::string(argv[1]) == "--run", "usage --run official-native-directory");
    setvbuf(stdout, nullptr, _IONBF, 0);
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    unsetenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    setenv("GGML_CUDA_EAGER_REPLAY", "0", 1);
    setenv("GGML_CUDA_MLA_STREAM_WMMA", "1", 1);
    setenv("GGML_CUDA_DS41_PREFILL_FUSED64", "1", 1);
    unsetenv("LUCE_DS41_HC_F32_LT_CONTROL");
    configure_private_hip_wait_policy(true, false, 0);
    ggml_backend_cuda_set_graphs_disabled_override(true);
    auto ba = ggml_backend_cuda_init(0), bb = ggml_backend_cuda_init(0);
    need(ba && bb, "two backends");
    auto pool = PinnedOwnerPool::create(16u << 20);
    auto bank = Bank::create_pinned(pool, size_t(16) << 30);
    auto provider = std::make_shared<MandatoryWorkspaceCudaProvider>(bank, size_t(1) << 30, pool);
    need(ggml_backend_cuda_set_workspace_provider(ba, provider), "one shared device provider");
    auto sa = (hipStream_t)ggml_backend_cuda_get_stream(ba),
         sb = (hipStream_t)ggml_backend_cuda_get_stream(bb);
    need(sa && sb && sa != sb, "distinct context streams");
    printf("STREAMS A=%p B=%p generic_graphs=0 owned_eager_replay=0 bank_cap=%zu\n", (void *)sa,
           (void *)sb, bank->snapshot().capacity);
    using Count = size_t (*)();
    auto counter =
        (Count)dlsym(RTLD_DEFAULT, "ggml_backend_cuda_get_mla_prefill_fused64_launch_count");
    need(counter, "fused64 actual dispatch counter");
    {
        Weights weights(bank);
        weights.initialize(argv[2]);
        Ffn ffn(ba, weights);
        std::array<std::unique_ptr<Attn>, S> att;
        for (int s = 0; s < S; ++s)
            att[s] = std::make_unique<Attn>(bb, s);
        Host scratch(pool, provider, 8u << 20);
        auto owner = [](ggml_tensor *t, const char *label) {
            hipPointerAttribute_t attr{};
            HC(hipPointerGetAttributes(&attr, t->data));
            printf("OWNER %s ptr=%p bytes=%zu memory_type=%d host=%p device=%p buffer=%p buft=%s\n",
                   label, t->data, ggml_nbytes(t), int(attr.type), attr.hostPointer,
                   attr.devicePointer, (void *)t->buffer,
                   ggml_backend_buft_name(ggml_backend_buffer_get_type(t->buffer)));
        };
        owner(ffn.packed.producer, "FFN_output");
        owner(ffn.packed.producer->src[5], "FFN_scratch");
        owner(ffn.w.layers[0].ffn_gate_shexp, "shared_MXFP8_weight");
        for (auto &member : att) {
            owner(member->q, "attention_Q");
            owner(member->kv, "attention_KV");
            owner(member->out, "attention_output");
        }
        auto enqA = [&] {
            need(ggml_backend_graph_compute_async(ba, ffn.g) == GGML_STATUS_SUCCESS, "FFN async");
        };
        auto enqB = [&](int members) {
            size_t before = counter();
            for (int s = 0; s < members; ++s)
                need(ggml_backend_graph_compute_async(bb, att[s]->g) == GGML_STATUS_SUCCESS,
                     "attention async");
            need(counter() == before + members, "actual current fused64 dispatches");
        };
        for (int j = 0; j < 2; ++j) {
            ffn.reset();
            enqA();
            enqB(S);
            ggml_backend_synchronize(ba);
            ggml_backend_synchronize(bb);
        }
        ffn.reset();
        enqA();
        ggml_backend_synchronize(ba);
        std::vector<std::pair<ggml_tensor *, std::unique_ptr<Host>>> refs;
        auto save = [&](ggml_tensor *t) { refs.emplace_back(t, snapshot(t, pool, provider)); };
        save(ffn.packed.producer);
        save(ffn.packed.producer->src[6]);
        for (int s = 0; s < S; ++s)
            for (auto *t : {ffn.packed.normalized[s], ffn.packed.ids[s], ffn.packed.routing[s],
                            ffn.segments[s].journal})
                save(t);
        enqB(S);
        ggml_backend_synchronize(bb);
        for (auto &a : att) {
            save(a->out);
            attention_oracle(*a, *refs.back().second);
        }
        for (int member = 0; member < S; ++member) {
            int status = 0;
            ggml_backend_tensor_get(ffn.packed.completions[member], &status, 0, sizeof(status));
            need(status == 1, "member capture completion");
        }
        uint64_t native_routes = 0, total_routes = 0;
        for (int s = 0; s < S; ++s) {
            std::vector<uint64_t> j(ffn.journal.size());
            ggml_backend_tensor_get(ffn.segments[s].journal, j.data(), 0, j.size() * 8);
            auto *tail = (ds41_sample_tail *)(j.data() + 2 * E);
            need(tail->counter == T && tail->request_hash == 101u + s &&
                     tail->base_position == START,
                 "committed per-member journal");
            for (int e = 0; e < E; ++e) {
                total_routes += j[e];
                native_routes += j[E + e];
            }
        }
        need(native_routes > 0 && native_routes < total_routes, "both precision routes");
        printf("ROUTES native=%llu total=%llu synthetic_learned_routes_not_fullrun_roster=1\n",
               (unsigned long long)native_routes, (unsigned long long)total_routes);
        auto validate = [&] {
            for (auto &r : refs)
                exact(r.first, *r.second, scratch, "full serial/concurrent output_route_journal");
        };
        hipStream_t join;
        HC(hipStreamCreateWithFlags(&join, hipStreamNonBlocking));
        hipEvent_t start, ae, be, stop;
        for (auto *p : {&start, &ae, &be, &stop})
            HC(hipEventCreateWithFlags(p, hipEventBlockingSync));
        auto packet = [&](int members, bool concurrent) {
            ffn.reset();
            auto wall0 = std::chrono::steady_clock::now();
            HC(hipEventRecord(start, join));
            HC(hipStreamWaitEvent(sa, start, 0));
            HC(hipStreamWaitEvent(sb, start, 0));
            enqA();
            HC(hipEventRecord(ae, sa));
            if (!concurrent)
                HC(hipStreamWaitEvent(sb, ae, 0));
            enqB(members);
            HC(hipEventRecord(be, sb));
            HC(hipStreamWaitEvent(join, ae, 0));
            HC(hipStreamWaitEvent(join, be, 0));
            HC(hipEventRecord(stop, join));
            HC(hipEventSynchronize(stop));
            auto wall1 = std::chrono::steady_clock::now();
            float ms;
            HC(hipEventElapsedTime(&ms, start, stop));
            return std::pair<double, double>{
                ms, std::chrono::duration<double, std::milli>(wall1 - wall0).count()};
        };
        for (int members : {1, 4}) {
            for (bool concurrent : {false, true}) {
                packet(members, concurrent);
                validate();
            }
            for (bool concurrent : {false, true, true, false}) {
                double gpu = 0, wall = 0;
                int count = 0;
                while (gpu < 150) {
                    auto t = packet(members, concurrent);
                    gpu += t.first;
                    wall += t.second;
                    ++count;
                }
                printf("WINDOW members=%d concurrent=%d packets=%d GPU_ms=%.9g wall_ms=%.9g "
                       "window_GPU_ms=%.9g\n",
                       members, concurrent, count, gpu / count, wall / count, gpu);
            }
        }
        // All requests use immutable read-only sources; verify inputs and full weight bytes outside
        // timing.
        for (int s = 0; s < S; ++s) {
            std::vector<float> row(D);
            for (int t = 0; t < T; ++t) {
                ggml_backend_tensor_get(ffn.segments[s].input, scratch.data(), size_t(t) * D * 4,
                                        D * 4);
                for (int k = 0; k < D; ++k)
                    row[k] = value(size_t(t) * D + k, 100 + s);
                need(!memcmp(scratch.data(), row.data(), D * 4), "FFN source immutable");
            }
            for (auto *t : {att[s]->q, att[s]->kv}) {
                size_t unit = t == att[s]->q ? 4 : 2;
                for (size_t off = 0; off < ggml_nbytes(t); off += scratch.bytes / 2) {
                    size_t n = std::min(scratch.bytes / 2, ggml_nbytes(t) - off);
                    ggml_backend_tensor_get(t, scratch.data(), off, n);
                    auto *expected = (char *)scratch.data() + scratch.bytes / 2;
                    for (size_t j = 0; j < n / unit; ++j) {
                        size_t index = off / unit + j;
                        if (unit == 4) {
                            float v = value(index, 200 + s);
                            memcpy(expected + j * 4, &v, 4);
                        } else {
                            half v = __float2half_rn(value(index, 300 + s));
                            memcpy(expected + j * 2, &v, 2);
                        }
                    }
                    need(!memcmp(scratch.data(), expected, n), "attention Q/KV source immutable");
                }
            }
        }
        weights.verify(scratch);
        auto snap = bank->snapshot();
        printf("PHYSICAL used=%zu physical=%zu peak=%zu opaque=%zu refs_pinned_and_charged=1 "
               "no_MAX_credit=1\n",
               snap.used, snap.physical, snap.peak, snap.opaque);
        for (auto e : {start, ae, be, stop})
            HC(hipEventDestroy(e));
        HC(hipStreamDestroy(join));
        ggml_backend_synchronize(ba);
        ggml_backend_synchronize(bb);
    }
    ggml_backend_synchronize(ba);
    ggml_backend_synchronize(bb);
    ggml_backend_cuda_trim_pool(bb);
    ggml_backend_free(bb);
    ggml_backend_cuda_trim_pool(ba);
    need(ggml_backend_cuda_set_workspace_provider(ba, {}), "detach after all physical owners");
    ggml_backend_free(ba);
    provider->context_destroyed();
    provider.reset();
    need(bank->snapshot().used == 0, "all actual physical refunds");
    puts("PASS complete_packed_FFN_current_fused64_independent_1_and4_attention_packet_refund");
    return 0;
} catch (const std::exception &e) {
    fprintf(stderr, "FAIL %s\n", e.what());
    return 1;
}
