#pragma once
// Explicitly armed, bounded diagnostic. Never enabled by a normal model graph.
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <vector>

static bool ggml_cuda_ds41_dense_capture_enabled() {
    static const bool enabled = [] {
        const char *p = std::getenv("LUCE_DS41_DENSE_CAPTURE_DIR");
        return p && *p;
    }();
    return enabled;
}

static void ggml_cuda_ds41_dense_capture(ggml_backend_cuda_context &ctx, const ggml_tensor *node) {
    if (!ggml_cuda_ds41_dense_capture_enabled() || node->op != GGML_OP_MUL_MAT ||
        node->type != GGML_TYPE_F32 || !node->src[0] || !node->src[1]) return;
    const auto *w = node->src[0], *x = node->src[1];
    if (w->type != GGML_TYPE_MXFP8 || x->type != GGML_TYPE_F32 ||
        x->ne[1] < 1 || x->ne[1] > 5 || x->ne[3] != 1) return;
    // Match canonical checkpoint identity, excluding draft/indexer projections.
    const ggml_tensor *identity = w;
    size_t canonical_offset = 0;
    int depth = 0;
    while (identity->view_src) {
        if (++depth > 8 || identity->view_offs > SIZE_MAX - canonical_offset) return;
        canonical_offset += identity->view_offs;
        identity = identity->view_src;
    }
    // ggml_new_tensor_impl normally flattens to the base with an absolute
    // offset. Summation also handles explicit non-flattened diagnostic views;
    // reject chains that cannot resolve completely rather than misidentify them.
    int layer = -1, consumed = 0;
    if (std::sscanf(identity->name, "blk.%d.%n", &layer, &consumed) != 1 || consumed == 0 ||
        (layer != 0 && layer != 20 && layer != 39)) return;
    const std::string suffix(identity->name + consumed);
    const char *kind = nullptr;
    if (suffix == "attn_q_b.weight" && w->ne[0] == 1280 && w->ne[1] == 32768 && x->ne[2] == 1) kind = "q_b";
    if (suffix == "attn_output_b.weight" && w->ne[0] == 8192 && w->ne[1] == 5120 && x->ne[2] == 1) kind = "o_b";
    if (suffix == "attn_output_a.weight" && w->ne[0] == 4096 && w->ne[1] == 1024 &&
        w->ne[2] == 8 && x->ne[2] == 8) kind = "o_a";
    // Views retain canonical checkpoint identity through view_src; shape alone
    // is insufficient to distinguish target, draft and indexer operations.
    if (!kind) return;
    constexpr size_t max_span = 2u << 20;
    const size_t xn = ggml_nbytes(x), yn = ggml_nbytes(node);
    if (!xn || !yn || xn > max_span || yn > max_span || x->nb[0] != sizeof(float) || node->nb[0] != sizeof(float)) return;
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);
    try {
        const std::filesystem::path root(std::getenv("LUCE_DS41_DENSE_CAPTURE_DIR"));
        // Caller creates root/arm. A fresh directory is mandatory; no payload overwrite.
        if (!std::filesystem::exists(root / "arm")) return;
        const std::string id = "layer" + std::to_string(layer) + "_" + kind + "_q" + std::to_string(x->ne[1]);
        const auto directory = root / id;
        if (!std::filesystem::create_directory(directory)) return;
        if (std::filesystem::file_size(root / "arm") <= 65536)
            std::filesystem::copy_file(root / "arm", directory / "provenance.json");
        cudaStreamCaptureStatus status;
        CUDA_CHECK(cudaStreamIsCapturing(ctx.stream(), &status));
        if (status != cudaStreamCaptureStatusNone) throw std::runtime_error("dense diagnostic called during capture");
        std::vector<unsigned char> raw_x(xn), raw_y(yn);
        CUDA_CHECK(cudaMemcpyAsync(raw_x.data(), x->data, xn, cudaMemcpyDeviceToHost, ctx.stream()));
        CUDA_CHECK(cudaMemcpyAsync(raw_y.data(), node->data, yn, cudaMemcpyDeviceToHost, ctx.stream()));
        CUDA_CHECK(cudaStreamSynchronize(ctx.stream()));
        auto pack = [](const ggml_tensor *t, const std::vector<unsigned char> &raw) {
            std::vector<float> result;
            result.reserve(ggml_nelements(t));
            for (int64_t a3=0;a3<t->ne[3];++a3) for(int64_t a2=0;a2<t->ne[2];++a2)
                for(int64_t a1=0;a1<t->ne[1];++a1) for(int64_t a0=0;a0<t->ne[0];++a0) {
                    float value; std::memcpy(&value,raw.data()+a0*t->nb[0]+a1*t->nb[1]+a2*t->nb[2]+a3*t->nb[3],sizeof(value));
                    result.push_back(value);
                }
            return result;
        };
        auto write = [&](const char *name, const std::vector<float> &values) {
            std::ofstream file(directory/name,std::ios::binary);
            file.write(reinterpret_cast<const char *>(values.data()),values.size()*sizeof(float));
            if (!file) throw std::runtime_error("dense capture payload write failed");
        };
        write("input.f32",pack(x,raw_x)); write("output.f32",pack(node,raw_y));
        std::ofstream meta(directory/"metadata.json.tmp");
        meta << "{\n\"schema\":\"ds41-target-dense-v1\",\"weight_name\":\"" << identity->name
             << "\",\"layer\":" << layer << ",\"kind\":\"" << kind << "\",\"dtype\":\"float32-native-endian\","
             << "\"layout\":\"packed-ne0-fastest\",\"weight_type\":\"mxfp8\",\"device\":" << ctx.device;
        auto shape = [&](const char *name,const ggml_tensor *t) {
            meta << ",\"" << name << "_ne\":[";
            for(int j=0;j<4;++j) meta << (j?",":"") << t->ne[j];
            meta << "],\"" << name << "_nb\":[";
            for(int j=0;j<4;++j) meta << (j?",":"") << t->nb[j];
            meta << "]";
        };
        shape("input",x); shape("output",node); shape("weight",w);
        meta << ",\"weight_view_offset\":" << canonical_offset
             << ",\"weight_payload_included\":false,\"timing_eligible\":false}\n";
        meta.close(); if(!meta) throw std::runtime_error("dense capture metadata write failed");
        std::filesystem::rename(directory/"metadata.json.tmp",directory/"metadata.json");
        GGML_LOG_INFO("[ds41-dense-capture] complete %s input=%zu output=%zu\n",directory.string().c_str(),xn,yn);
    } catch(const std::exception &e) {
        GGML_LOG_ERROR("[ds41-dense-capture] failed: %s\n",e.what());
    }
}
