#pragma once
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml.h"
#include "gguf.h"
#include "paged_mtp_target_memory.h"
#include <filesystem>
#include <string>
#include <unistd.h>
#include <vector>
namespace luce::common {
struct DSparkStartupMetadata {
    uint32_t embedding = 0, vocabulary = 0, block = 0, window = 0, head_dim = 0, layers = 0;
    std::vector<int> capture_layers;
    uint64_t weight_bytes = 0;
};
// Reads descriptors only. GGML's no-allocation sizing pass uses the same
// backend tensor sizes/alignment as materialization; no weight payload is read.
inline DSparkStartupMetadata
inspect_dspark_startup_metadata(const std::string &path, ggml_backend_buffer_type_t buffer_type) {
    if (path.empty() || !buffer_type)
        throw std::invalid_argument("MTP metadata source/backend");
    struct Metadata {
        gguf_context *gguf = nullptr;
        ggml_context *tensors = nullptr;
        ~Metadata() {
            if (gguf)
                gguf_free(gguf);
            if (tensors)
                ggml_free(tensors);
        }
    } metadata;
    gguf_init_params params{};
    params.no_alloc = true;
    params.ctx = &metadata.tensors;
    metadata.gguf = gguf_init_from_file(path.c_str(), params);
    auto *g = metadata.gguf;
    if (!g || !metadata.tensors)
        throw std::runtime_error("cannot inspect MTP GGUF metadata");
    const auto architecture_key = gguf_find_key(g, "general.architecture");
    if (architecture_key < 0 || gguf_get_kv_type(g, architecture_key) != GGUF_TYPE_STRING)
        throw std::invalid_argument("MTP architecture metadata missing");
    const std::string architecture = gguf_get_val_str(g, architecture_key);
    if (architecture != "deepseek4-dflash-draft" && architecture != "deepseek41-dflash-draft")
        throw std::invalid_argument("unsupported MTP architecture");
    const std::string prefix = architecture + ".";
    auto integer = [&](const char *key, uint32_t fallback) {
        const auto index = gguf_find_key(g, (prefix + key).c_str());
        if (index < 0)
            return fallback;
        if (gguf_get_kv_type(g, index) != GGUF_TYPE_UINT32)
            throw std::invalid_argument("invalid MTP integer metadata");
        return gguf_get_val_u32(g, index);
    };
    DSparkStartupMetadata out;
    out.embedding = integer("embedding_length", 4096);
    out.vocabulary = integer("vocab_size", 129280);
    out.layers = integer("block_count", 3);
    out.block = integer("dflash.block_size", 5);
    out.window = integer("attention.sliding_window", 128);
    out.head_dim = integer("attention.key_length", 512);
    const auto count = integer("dflash.n_target_layers", 3);
    const auto capture = gguf_find_key(g, (prefix + "dflash.capture_layer_ids").c_str());
    if (!out.embedding || out.embedding > 32768 || !out.vocabulary || out.vocabulary > 1000000 ||
        !out.layers || out.layers > 64 || out.block < 2 || out.block > 16 || !out.window ||
        !out.head_dim || out.head_dim > 4096 || !count || count > 64 || capture < 0 ||
        gguf_get_kv_type(g, capture) != GGUF_TYPE_ARRAY || gguf_get_arr_n(g, capture) != count)
        throw std::invalid_argument("invalid MTP startup geometry");
    const auto type = gguf_get_arr_type(g, capture);
    if (type != GGUF_TYPE_INT32 && type != GGUF_TYPE_UINT32)
        throw std::invalid_argument("invalid MTP capture layer type");
    const auto *values = static_cast<const uint32_t *>(gguf_get_arr_data(g, capture));
    for (size_t i = 0; i < count; ++i) {
        if (values[i] > INT32_MAX)
            throw std::invalid_argument("negative MTP capture layer");
        out.capture_layers.push_back(int(values[i]));
    }
    const auto file_bytes = std::filesystem::file_size(path);
    const auto data_offset = gguf_get_data_offset(g);
    if (!gguf_get_n_tensors(g))
        throw std::invalid_argument("MTP has no weight descriptors");
    for (int64_t i = 0; i < gguf_get_n_tensors(g); ++i) {
        const auto offset = gguf_get_tensor_offset(g, i), bytes = gguf_get_tensor_size(g, i);
        if (data_offset > file_bytes || offset > file_bytes - data_offset ||
            bytes > file_bytes - data_offset - offset)
            throw std::invalid_argument("truncated MTP weight payload");
    }
    const auto allocation =
        ggml_backend_alloc_ctx_tensors_from_buft_size(metadata.tensors, buffer_type);
    if (!allocation)
        throw std::invalid_argument("empty MTP allocation geometry");
    // Mapped/native allocations round at most one final page; the mapped
    // owner's metadata has one separately pinned page in the current producer.
    const auto queried_page = ::sysconf(_SC_PAGESIZE);
    if (queried_page <= 0)
        throw std::runtime_error("MTP host page geometry");
    const auto page = size_t(queried_page);
    out.weight_bytes = paged_mtp_add((paged_mtp_add(allocation, page - 1) / page) * page, page);
    return out;
}
} // namespace luce::common
