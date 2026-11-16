#include "deepseek4/startup_execution_working_set.h"
#include "deepseek4/prepared_model_descriptors.h"
#include "deepseek4/deepseek4_internal.h"
#include "ggml-cpu.h"
#include "ggml-cuda.h"
#include "deepseek4/paged_verifier_working_set.h"
#include <cstdio>
#include "gguf.h"
#include <sqlite3.h>
#include <cassert>
#include <filesystem>
#include <numeric>
#include <stdexcept>
#include <unistd.h>
using namespace luce::common;
namespace fs = std::filesystem;
static void catalog(const fs::path &path, const fs::path &root, const std::string &identity) {
    sqlite3 *db = nullptr;
    assert(sqlite3_open(path.c_str(), &db) == SQLITE_OK);
    auto sql = "CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);"
               "INSERT INTO metadata VALUES('schema_version','1'),"
               "('native_expert_format','e2m1_ue8m0_block32'),('source_identity','" +
               identity + "'),('source_root','" + root.string() + "');";
    assert(sqlite3_exec(db, sql.c_str(), nullptr, nullptr, nullptr) == SQLITE_OK);
    sqlite3_close(db);
}
static void model(const fs::path &path, const std::string &identity, bool omit_norm = false) {
    auto *ctx = ggml_init({256 * ggml_tensor_overhead(), nullptr, true});
    auto *g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "deepseek41");
    gguf_set_val_str(g, "general.source.identity", identity.c_str());
    auto u = [&](const char *key, uint32_t value) {
        gguf_set_val_u32(g, (std::string("deepseek41.") + key).c_str(), value);
    };
    for (auto kv : {std::pair{"block_count", 1u},
                    {"embedding_length", 256u},
                    {"vocab_size", 8u},
                    {"attention.head_count", 4u},
                    {"attention.head_count_kv", 1u},
                    {"attention.key_length", 512u},
                    {"rope.dimension_count", 64u},
                    {"attention.q_lora_rank", 256u},
                    {"attention.output_lora_rank", 256u},
                    {"attention.output_group_count", 1u},
                    {"expert_count", 6u},
                    {"expert_used_count", 6u},
                    {"expert_shared_count", 1u},
                    {"expert_feed_forward_length", 256u},
                    {"attention.sliding_window", 128u},
                    {"attention.indexer.head_count", 32u},
                    {"attention.indexer.key_length", 128u},
                    {"attention.indexer.top_k", 2u},
                    {"hyper_connection.count", 4u},
                    {"hyper_connection.sinkhorn_iterations", 20u}})
        u(kv.first, kv.second);
    uint32_t ratio = 1;
    int32_t layer = 0;
    gguf_set_arr_data(g, "deepseek41.attention.compress_ratios", GGUF_TYPE_UINT32, &ratio, 1);
    gguf_set_arr_data(g, "deepseek41.engram.layer_ids", GGUF_TYPE_INT32, &layer, 1);
    u("engram.head_count", 1);
    u("engram.key_length", 256);
    u("engram.max_ngram_size", 2);
    uint64_t multipliers[] = {3, 5}, prime = 3, offset = 0;
    gguf_set_arr_data(g, "deepseek41.engram.multipliers", GGUF_TYPE_UINT64, multipliers, 2);
    gguf_set_arr_data(g, "deepseek41.engram.primes", GGUF_TYPE_UINT64, &prime, 1);
    gguf_set_arr_data(g, "deepseek41.engram.offsets", GGUF_TYPE_UINT64, &offset, 1);
    gguf_set_arr_data(g, "deepseek41.engram.rows", GGUF_TYPE_UINT64, &prime, 1);
    int32_t tokens[8];
    std::iota(tokens, tokens + 8, 0);
    gguf_set_arr_data(g, "deepseek41.engram.token_map", GGUF_TYPE_INT32, tokens, 8);
    auto t = [&](const char *name, ggml_type type, int64_t a, int64_t b = 1, int64_t c = 1) {
        auto *tensor = ggml_new_tensor_3d(ctx, type, a, b, c);
        ggml_set_name(tensor, name);
        gguf_add_tensor(g, tensor);
    };
    t("token_embd.weight", GGML_TYPE_BF16, 256, 8);
    if (!omit_norm)
        t("output_norm.weight", GGML_TYPE_F32, 256);
    t("output.weight", GGML_TYPE_BF16, 256, 8);
    auto l = [&](const char *name, ggml_type type, int64_t a, int64_t b = 1, int64_t c = 1) {
        auto full = std::string("blk.0.") + name;
        t(full.c_str(), type, a, b, c);
    };
    l("attn_norm.weight", GGML_TYPE_BF16, 256);
    l("attn_q_a.weight", GGML_TYPE_Q8_0, 256, 256);
    l("attn_q_a_norm.weight", GGML_TYPE_F32, 256);
    l("attn_q_b.weight", GGML_TYPE_Q8_0, 256, 2048);
    l("attn_kv.weight", GGML_TYPE_MXFP8, 256, 512);
    l("attn_kv_a_norm.weight", GGML_TYPE_F32, 512);
    l("attn_sinks.weight", GGML_TYPE_F32, 4);
    l("attn_output_a.weight", GGML_TYPE_Q8_0, 2048, 256);
    l("attn_output_b.weight", GGML_TYPE_Q8_0, 256, 256);
    l("attn_compressor_kv.weight", GGML_TYPE_MXFP8, 256, 512);
    l("attn_compressor_norm.weight", GGML_TYPE_F32, 512);
    l("indexer.attn_q_b.weight", GGML_TYPE_Q8_0, 256, 4096);
    l("indexer.proj.weight", GGML_TYPE_F32, 256, 32);
    l("indexer.attn_k.weight", GGML_TYPE_Q8_0, 512, 128);
    l("indexer.k_norm.weight", GGML_TYPE_F32, 128);
    for (const char *prefix : {"hc_attn", "hc_ffn"}) {
        l((std::string(prefix) + "_fn.weight").c_str(), GGML_TYPE_F32, 1024, 24);
        l((std::string(prefix) + "_scale.weight").c_str(), GGML_TYPE_F32, 3);
        l((std::string(prefix) + "_base.weight").c_str(), GGML_TYPE_F32, 24);
    }
    l("ffn_norm.weight", GGML_TYPE_F32, 256);
    l("ffn_gate_inp.weight", GGML_TYPE_F32, 256, 6);
    l("ffn_gate_exps.weight", GGML_TYPE_IQ2_XXS, 256, 256, 6);
    l("ffn_up_exps.weight", GGML_TYPE_IQ2_XXS, 256, 256, 6);
    l("ffn_down_exps.weight", GGML_TYPE_Q2_K, 256, 256, 6);
    for (const char *name :
         {"ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight"})
        l(name, GGML_TYPE_Q8_0, 256, 256);
    l("engram_q.weight", GGML_TYPE_BF16, 256, 4);
    l("engram_k.weight", GGML_TYPE_BF16, 256, 4);
    l("engram_wkv.weight", GGML_TYPE_MXFP8, 256, 1280);
    l("engram_embd.weight", GGML_TYPE_I8, 264, 3);
    assert(gguf_write_to_file(g, path.c_str(), true));
    const int64_t last = gguf_get_n_tensors(g) - 1;
    fs::resize_file(path, gguf_get_meta_size(g) + gguf_get_tensor_offset(g, last) +
                              gguf_get_tensor_size(g, last));
    gguf_free(g);
    ggml_free(ctx);
}
int main(int argc, char **argv) {
    PreparedModelDescriptorRequest request;
    request.slots = 2;
    request.max_context = 512;
    request.physical_blocks = 8;
    request.backend_capabilities = luce::deepseek4::graph_backend_capabilities("HIP");
    request.capture_layers = {0};
    if (argc == 3 || argc == 4) {
        const bool four_ar = argc == 4 && std::string(argv[3]) == "--four-ar-kernel-metadata";
        request.slots = four_ar ? 4 : 2;
        request.max_context = four_ar ? 401408 : 73728;
        request.physical_blocks = request.slots * ((request.max_context + 127) / 128);
        request.capture_layers = four_ar ? std::vector<int>{} : std::vector<int>{36, 37, 38};
        auto owner = PreparedModelDescriptors::load(argv[1], argv[2], request);
        assert(owner->weights().n_layer == 40);
        if (four_ar) {
            // Query allocator/device metadata only, with no backend stream or payload.
            const auto kernel = size_ar_kernel_pool_working_set(*owner, ggml_backend_cuda_buffer_type(0));
            std::printf("AR kernel: complete=%d reason=%s pool=%llu prefill_rows=%d execution=17179869184\n",
                kernel.complete, kernel.reason.c_str(), (unsigned long long)kernel.kernel_pool_bytes,
                kernel.maximum_prefill_rows);
            assert(kernel.complete && kernel.kernel_pool_bytes > 0 &&
                kernel.kernel_pool_bytes <= (16ull << 30) && kernel.maximum_prefill_rows == 4096);
            for (auto *t = ggml_get_first_tensor(owner->weights().ctx); t;
                 t = ggml_get_next_tensor(owner->weights().ctx, t))
                assert(!t->data && !t->buffer);
        } else if (argc == 4) {
            assert(std::string(argv[3]) == "--hip-working-set");
            auto backend = ggml_backend_cuda_init(0);
            assert(backend);
            const auto estimate = size_paged_verifier_working_set(
                *owner, ggml_backend_get_default_buffer_type(backend));
            std::printf("supported=%d reason=%s families=%zu temporary=%zu metadata=%zu upload=%zu overlap=%zu history=%zu control=%zu malloc=%zu pool=%zu mandatory=%zu optional_upload=%zu\n",
                estimate.supported, estimate.reason.c_str(), estimate.topology_families,
                estimate.graph_temporaries, estimate.metadata, estimate.upload,
                estimate.upload_replacement_overlap, estimate.local_history_capacity,
                estimate.control_capacity, estimate.malloc_rounding,
                estimate.kernel_scratch.total_charge, estimate.mandatory_bytes,
                estimate.optional_upload_cache);
            assert(estimate.supported && estimate.kernel_scratch.complete);
            assert(estimate.mandatory_bytes && estimate.optional_upload_cache == 23 * estimate.upload);
            assert(estimate.upload_replacement_overlap == estimate.upload);
            assert(estimate.topology_families > 14);
            assert(estimate.mandatory_bytes >= estimate.graph_temporaries + estimate.metadata +
                estimate.upload + estimate.upload_replacement_overlap + estimate.local_history_capacity +
                estimate.control_capacity + estimate.malloc_rounding + estimate.kernel_scratch.total_charge);
            assert(estimate.malloc_rounding == 4096 * estimate.malloc_allocation_count);
            ggml_backend_free(backend);
        }
        return 0;
    }
    char temp[] = "/tmp/ds41-descriptors-XXXXXX";
    assert(mkdtemp(temp));
    const fs::path root = temp;
    const std::string identity(64, 'a');
    catalog(root / "catalog.sqlite", root, identity);
    model(root / "model.gguf", identity);
    for(bool mirrors:{false,true}) {
        setenv("LUCE_DS41_STATIC_NORM_MIRRORS",mirrors?"1":"0",1);
        auto owner = PreparedModelDescriptors::load((root / "model.gguf").string(),
                                                    (root / "catalog.sqlite").string(), request);
        const auto &w = owner->weights();
        auto*original=ggml_get_tensor(w.ctx,"blk.0.attn_norm.weight");
        assert(original && original->type==GGML_TYPE_BF16);
        assert(w.layers[0].attn_norm->type==(mirrors?GGML_TYPE_F32:GGML_TYPE_BF16));
        assert((w.layers[0].attn_norm!=original)==mirrors);
        assert(bool(w.static_norm_ctx)==mirrors);
        assert(w.layers[0].ffn_norm->type==GGML_TYPE_F32);
        if(w.static_norm_ctx)for(auto*t=ggml_get_first_tensor(w.static_norm_ctx);t;t=ggml_get_next_tensor(w.static_norm_ctx,t))
            assert(!t->data && !t->buffer);
        for (auto *ctx : {w.ctx, w.adaptive_ctx, owner->cache().ctx})
            for (auto *tensor = ggml_get_first_tensor(ctx); tensor;
                 tensor = ggml_get_next_tensor(ctx, tensor))
                assert(!tensor->data && !tensor->buffer);
        assert(!owner->cache().buf && !owner->cache().pool);
        assert(w.layers[0].ffn_gate_exps->type == GGML_TYPE_IQ2_XXS);
        assert(w.layers[0].engram_wkv->type == GGML_TYPE_MXFP8);
        assert(w.layers[0].adaptive_expert_usage->view_src == w.adaptive_usage_counts);
        assert(owner->verification_inputs().engram_key_floats == 256);
        int32_t slot = 0, table[] = {0, 1, 2, 3};
        int64_t position = 127;
        std::vector<std::vector<DeepSeek4GatheredLaneRows>> rows(1);
        assert(prepare_deepseek4_gathered_lane_rows(&slot, &position, 1, table, 4, 8, 1, rows[0]));
        const auto estimate = deepseek4_size_paged_verification(
            w, owner->cache(), rows, ggml_backend_cpu_buffer_type(), owner->verification_inputs());
        assert(estimate.arena_bytes > 0 && estimate.adaptive_ffn_nodes == 1);
        assert(estimate.all_temporaries_bytes >= estimate.arena_bytes);
        const auto ar_unsupported = size_ar_kernel_pool_working_set(*owner, ggml_backend_cpu_buffer_type());
        assert(!ar_unsupported.complete && !ar_unsupported.kernel_pool_bytes &&
            !ar_unsupported.reason.empty());
        const auto unsupported = size_paged_verifier_working_set(*owner, ggml_backend_cpu_buffer_type());
        assert(!unsupported.supported && unsupported.mandatory_bytes == 0 && !unsupported.reason.empty());
        for (uint32_t history : {127u, owner->cache().plan.max_ctx + 1}) {
            const auto invalid = size_paged_verifier_working_set(
                *owner, ggml_backend_cpu_buffer_type(), false, history);
            assert(!invalid.supported && !invalid.mandatory_bytes &&
                invalid.reason == "unsupported normal paged verifier geometry");
        }
        const auto blocks = owner->cache().plan.physical_blocks;
        owner->cache().plan.physical_blocks = UINT32_MAX;
        const auto oversized = size_paged_verifier_working_set(*owner, ggml_backend_cpu_buffer_type());
        assert(!oversized.supported && oversized.reason == "unsupported normal paged verifier geometry");
        owner->cache().plan.physical_blocks = blocks;
    }
    auto fails = [&] {
        bool failed = false;
        try {
            auto x = PreparedModelDescriptors::load((root / "model.gguf").string(),
                                                    (root / "catalog.sqlite").string(), request);
        } catch (const std::exception &) {
            failed = true;
        }
        assert(failed);
    };
    model(root / "model.gguf", std::string(64, 'b'));
    fails();
    model(root / "model.gguf", identity, true);
    fails();
    model(root / "model.gguf", identity);
    fs::resize_file(root / "model.gguf", fs::file_size(root / "model.gguf") - 1);
    fails();
    fs::remove_all(root);
}
