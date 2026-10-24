// Diagnostic only: selected weights, captured context, no target/drafter load.
#include "ggml.h"
#include "gguf.h"
#include "ggml-cuda.h"
#include "ggml-alloc.h"
#include "ggml-quants.h"
#include "deepseek4_norm.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <iostream>
#include <map>
#include <vector>
#include <cmath>
#include <cstring>
#include <stdexcept>
using J = nlohmann::json;
static void need(bool v, const char *s) {
    if (!v)
        throw std::runtime_error(s);
}
static void read(const std::string &p, size_t off, void *d, size_t n) {
    std::ifstream f(p, std::ios::binary);
    f.seekg(off);
    need(bool(f.read((char *)d, n)), "short read");
}
static ggml_tensor *roundbf(ggml_context *c, ggml_tensor *x) {
    return ggml_cast(c, ggml_cast(c, x, GGML_TYPE_BF16), GGML_TYPE_F32);
}
static ggml_tensor *qat(ggml_context *c, ggml_tensor *x) {
    return ggml_ds41_dspark_fp8_qat(c, ggml_cont(c, x));
}
struct Weight {
    ggml_tensor *t;
    std::vector<char> bytes;
};
struct Result {
    std::map<std::string, std::vector<float>> stages;
};
static J error(const std::vector<float> &x, const std::vector<float> &y) {
    need(x.size() == y.size(), "compare size");
    double se = 0, e = 0, ma = 0;
    size_t different = 0;
    for (size_t i = 0; i < x.size(); ++i) {
        need(std::isfinite(x[i]) && std::isfinite(y[i]), "nonfinite result");
        double d = double(x[i]) - y[i];
        se += d * d;
        e += double(y[i]) * y[i];
        ma = std::max(ma, std::abs(d));
        different += std::memcmp(&x[i], &y[i], 4) != 0;
    }
    return {{"nmse", se / std::max(e, 1e-300)},
            {"relative_l2", std::sqrt(se / std::max(e, 1e-300))},
            {"max_abs", ma},
            {"different", different},
            {"elements", x.size()}};
}
int main(int argc, char **argv) {
    try {
        need(argc == 3, "usage: screen MODEL.gguf CAPTURE_DIR (JSON stdout)");
        std::string model = argv[1], dir = argv[2];
        J md;
        {
            std::ifstream f(dir + "/metadata.json");
            f >> md;
        }
        need(md.at("features_shape") == J::array({128, 3, 5120}), "captured geometry");
        int position = md.at("position");
        ggml_context *headers = nullptr;
        auto *g = gguf_init_from_file(model.c_str(), {true, &headers});
        need(g && headers, "metadata");
        std::string prefix =
            std::string(gguf_get_val_str(g, gguf_find_key(g, "general.architecture"))) + ".";
        auto f32 = [&](const std::string &k, float fallback) {
            auto i = gguf_find_key(g, (prefix + k).c_str());
            return i < 0 ? fallback : gguf_get_val_f32(g, i);
        };
        auto u32 = [&](const std::string &k, int fallback) {
            auto i = gguf_find_key(g, (prefix + k).c_str());
            return i < 0 ? fallback : int(gguf_get_val_u32(g, i));
        };
        float eps = f32("attention.layer_norm_rms_epsilon", 1e-6f),
              freq = f32("rope.freq_base", 10000), fast = f32("rope.scaling.yarn_beta_fast", 32),
              slow = f32("rope.scaling.yarn_beta_slow", 1);
        int nrot = u32("rope.dimension_count", 64);
        auto *backend = ggml_backend_cuda_init(0);
        need(backend, "backend");
        auto *wc = ggml_init({size_t(1) << 20, nullptr, true});
        std::map<std::string, Weight> w;
        std::vector<std::string> names = {"dflash.fc.weight", "dflash.hidden_norm.weight"};
        for (int l = 0; l < 3; ++l)
            for (auto suffix : {"attn_kv.weight", "attn_kv_a_norm.weight"})
                names.push_back("blk." + std::to_string(l) + "." + suffix);
        for (auto &name : names) {
            auto *src = ggml_get_tensor(headers, name.c_str());
            need(src, "selected weight missing");
            Weight a;
            a.t = ggml_dup_tensor(wc, src);
            ggml_set_name(a.t, name.c_str());
            a.bytes.resize(ggml_nbytes(src));
            read(model,
                 gguf_get_data_offset(g) +
                     gguf_get_tensor_offset(g, gguf_find_tensor(g, name.c_str())),
                 a.bytes.data(), a.bytes.size());
            w.emplace(name, std::move(a));
        }
        auto *wb = ggml_backend_alloc_ctx_tensors(wc, backend);
        need(wb, "weight allocation");
        for (auto &[name, a] : w)
            ggml_backend_tensor_set(a.t, a.bytes.data(), 0, a.bytes.size());
        gguf_free(g);
        ggml_free(headers);
        std::vector<float> features(size_t(128) * 15360);
        read(dir + "/features.f32", 0, features.data(), features.size() * 4);
        auto run = [&](int start, int count) {
            auto *c = ggml_init({size_t(4) << 20, nullptr, true});
            auto *in = ggml_new_tensor_2d(c, GGML_TYPE_F32, 15360, count);
            auto *pos = ggml_new_tensor_1d(c, GGML_TYPE_I32, count);
            auto *ib = ggml_backend_alloc_ctx_tensors(c, backend);
            need(ib, "input allocation");
            ggml_backend_tensor_set(in, features.data() + size_t(start) * 15360, 0,
                                    size_t(count) * 15360 * 4);
            std::vector<int> positions(count);
            for (int j = 0; j < count; ++j)
                positions[j] = position - 128 + start + j;
            ggml_backend_tensor_set(pos, positions.data(), 0, count * 4);
            std::map<std::string, ggml_tensor *> t;
            auto tap = [&](std::string n, ggml_tensor *v) {
                ggml_set_output(v);
                for (auto *b = v->view_src; b; b = b->view_src)
                    ggml_set_output(b);
                t.emplace(n, v);
                return v;
            };
            auto *input = tap("fc_input_qat", qat(c, roundbf(c, in)));
            auto *fc = tap("fc_raw", ggml_mul_mat(c, w.at("dflash.fc.weight").t, input));
            auto *fc_b = tap("fc_bf16", roundbf(c, fc));
            auto *main = tap("main_norm",
                             roundbf(c, luce::common::detail::build_rms_norm(
                                            c, fc_b, w.at("dflash.hidden_norm.weight").t, eps)));
            auto *ki = tap("kv_input_qat", qat(c, roundbf(c, main)));
            for (int l = 0; l < 3; ++l) {
                std::string base = "blk." + std::to_string(l) + ".",
                            key = "L" + std::to_string(l) + "_";
                auto *k = tap(key + "kv_raw", ggml_mul_mat(c, w.at(base + "attn_kv.weight").t, ki));
                auto *kn = tap(
                    key + "kv_norm",
                    roundbf(c, luce::common::detail::build_rms_norm(
                                   c, roundbf(c, k), w.at(base + "attn_kv_a_norm.weight").t, eps)));
                auto *r = ggml_rope_ext(c, ggml_reshape_3d(c, kn, kn->ne[0], 1, count), pos,
                                        nullptr, nrot, GGML_ROPE_TYPE_NORMAL | GGML_ROPE_TYPE_TAIL,
                                        0, freq, 1, 0, 1, fast, slow);
                const int32_t reference_fp32 = 1;
                std::memcpy((char *)r->op_params + 15 * sizeof(int32_t), &reference_fp32,
                            sizeof(reference_fp32));
                auto *rr = tap(key + "kv_rope", ggml_reshape_2d(c, r, kn->ne[0], count));
                tap(key + "kv_qat", qat(c, rr));
            }
            auto *graph = ggml_new_graph_custom(c, 512, false);
            for (auto &[n, v] : t)
                ggml_build_forward_expand(graph, v);
            auto *alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
            need(ggml_gallocr_alloc_graph(alloc, graph), "graph allocation");
            need(ggml_backend_graph_compute(backend, graph) == GGML_STATUS_SUCCESS,
                 "graph compute");
            Result out;
            for (auto &[n, v] : t) {
                auto &x = out.stages[n];
                x.resize(ggml_nelements(v));
                ggml_backend_tensor_get(v, x.data(), 0, x.size() * 4);
            }
            ggml_backend_synchronize(backend);
            ggml_gallocr_free(alloc);
            ggml_backend_buffer_free(ib);
            ggml_free(c);
            return out;
        };
        auto full = run(0, 128);
        J output = {{"model", model},
                    {"capture", dir},
                    {"position", position},
                    {"reference_linear", 1},
                    {"input_rms", 0},
                    {"context_cache", false},
                    {"scope", "independent full128 versus fixed chunk projections; no serving "
                              "history or throughput claim"},
                    {"comparisons", J::array()}};
        for (int chunk : {1, 2, 3}) {
            Result pieces;
            for (int start = 0; start < 128; start += chunk) {
                auto r = run(start, std::min(chunk, 128 - start));
                for (auto &[n, x] : r.stages) {
                    auto &dst = pieces.stages[n];
                    dst.insert(dst.end(), x.begin(), x.end());
                }
            }
            J row = {{"chunk", chunk}, {"stages", J::object()}};
            for (auto &[n, x] : pieces.stages)
                row["stages"][n] = error(x, full.stages.at(n));
            // Sample exact-decoded-weight F64 dot oracle, SAME quantized activation input.
            J refs = J::object();
            for (auto spec : std::vector<std::pair<std::string, std::string>>{
                     {"dflash.fc.weight", "fc"},
                     {"blk.0.attn_kv.weight", "L0_kv"},
                     {"blk.1.attn_kv.weight", "L1_kv"},
                     {"blk.2.attn_kv.weight", "L2_kv"}}) {
                auto &a = w.at(spec.first);
                int K = a.t->ne[0], M = a.t->ne[1];
                std::vector<float> wr(K), gold, gold_bf16, chunk_gold, xf, xc;
                for (int col : {0, 63, 127})
                    for (int rr = 0; rr < 16; ++rr) {
                        int r = rr * (M - 1) / 15;
                        dequantize_row_mxfp8(
                            (const block_mxfp8 *)(a.bytes.data() +
                                                  r * ggml_row_size(GGML_TYPE_MXFP8, K)),
                            wr.data(), K);
                        double sum = 0;
                        const auto &input =
                            full.stages.at(spec.second == "fc" ? "fc_input_qat" : "kv_input_qat");
                        for (int k = 0; k < K; ++k)
                            sum += double(wr[k]) * input[size_t(col) * K + k];
                        gold.push_back(float(sum));
                        gold_bf16.push_back(ggml_bf16_to_fp32(ggml_fp32_to_bf16(float(sum))));
                        double chunk_sum = 0;
                        const auto &chunk_input =
                            pieces.stages.at(spec.second == "fc" ? "fc_input_qat" : "kv_input_qat");
                        for (int k = 0; k < K; ++k)
                            chunk_sum += double(wr[k]) * chunk_input[size_t(col) * K + k];
                        chunk_gold.push_back(float(chunk_sum));
                        xf.push_back(full.stages.at(spec.second + "_raw")[size_t(col) * M + r]);
                        xc.push_back(pieces.stages.at(spec.second + "_raw")[size_t(col) * M + r]);
                    }
                refs[spec.second] = {
                    {"full_vs_f64_full_input", error(xf, gold)},
                    {"full_vs_bf16_rounded_f64_full_input", error(xf, gold_bf16)},
                    {"chunk_vs_f64_own_input", error(xc, chunk_gold)},
                    {"chunk_vs_f64_full_input", error(xc, gold)},
                    {"caveat",
                     "For KV, chunk input can differ; comparison against full input includes "
                     "upstream propagation; own-input reference isolates each dot product. Full "
                     "raw GEMM output is already BF16, narrow raw GEMV output is F32."}};
            }
            row["sampled_dot_reference"] = refs;
            output["comparisons"].push_back(row);
        }
        std::cout << output.dump(2) << '\n';
        ggml_backend_buffer_free(wb);
        ggml_free(wc);
        ggml_backend_free(backend);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 1;
    }
}
