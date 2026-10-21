#include "deepseek4/prepared_dspark_descriptors.h"
#include "deepseek4/dspark_graph_sizing.h"
#include "prefill/random_draft_artifact.h"
#include "ggml-cpu.h"
#include <sqlite3.h>
#include <cassert>
#include <filesystem>
#include <unistd.h>

using namespace luce::common;
namespace fs = std::filesystem;

static void catalog(const fs::path &path, const fs::path &root, const std::string &identity) {
    sqlite3 *db = nullptr;
    assert(sqlite3_open(path.c_str(), &db) == SQLITE_OK);
    const auto sql = "CREATE TABLE metadata(key TEXT PRIMARY KEY,value TEXT NOT NULL);"
                     "INSERT INTO metadata VALUES('schema_version','1'),"
                     "('native_expert_format','e2m1_ue8m0_block32'),('source_identity','" +
                     identity + "'),('source_root','" + root.string() + "');";
    assert(sqlite3_exec(db, sql.c_str(), nullptr, nullptr, nullptr) == SQLITE_OK);
    sqlite3_close(db);
}

struct DraftMetadata {
    DSparkDrafter draft;
    DraftMetadata() {
        ds41_fixture::initialize_random_target_metadata(draft.core, 0);
        auto &w = draft.core;
        // The shared metadata fixture defines only layer zero tensors.
        w.n_layer = 1;
        w.layers.resize(1);
        auto tensor = [&](ggml_type type, int64_t a, int64_t b = 1) {
            return ggml_new_tensor_2d(w.ctx, type, a, b);
        };
        draft.n_target_layers = 2;
        draft.capture_layer_ids = {0, 1};
        draft.block_size = 5;
        draft.markov_rank = 32;
        draft.vocab_size = w.n_vocab;
        draft.confidence_dim = w.n_embd + draft.markov_rank;
        draft.dspark_enabled = true;
        draft.main_proj = tensor(GGML_TYPE_Q8_0, 2 * w.n_embd, w.n_embd);
        draft.main_norm = tensor(GGML_TYPE_BF16, w.n_embd);
        draft.markov_w1 = tensor(GGML_TYPE_BF16, draft.markov_rank, w.n_vocab);
        draft.markov_w2 = tensor(GGML_TYPE_BF16, draft.markov_rank, w.n_vocab);
        draft.confidence_w = tensor(GGML_TYPE_F32, draft.confidence_dim);
        draft.confidence_b = tensor(GGML_TYPE_F32, 1);
        w.layers[0].attn_kv = tensor(GGML_TYPE_MXFP8, w.n_embd, w.head_dim);
    }
    ~DraftMetadata() { ggml_free(draft.core.ctx); }
};

static void assert_metadata(const PreparedDSparkDescriptors &owner) {
    const auto &d = owner.drafter();
    assert(d.core.ctx && !d.core.buf && !d.core.backend && !d.head_ctx && !d.head_buf);
    assert(d.flash_attention);
    assert(!d.adaptive_journal_owner && !d.adaptive_short_rollback_allocator);
    for (auto *t = ggml_get_first_tensor(d.core.ctx); t; t = ggml_get_next_tensor(d.core.ctx, t))
        assert(!t->data && !t->buffer);
    assert(d.core.layers[0].attn_kv->type == GGML_TYPE_MXFP8);
    assert(d.markov_w1->type == GGML_TYPE_BF16);
}

int main(int argc, char **argv) {
    if (argc == 3) {
        auto owner = PreparedDSparkDescriptors::load(argv[1], argv[2], PlacementBackend::Hip);
        assert_metadata(*owner);
        assert(owner->drafter().core.n_layer == 3);
        return 0;
    }
    char temp[] = "/tmp/ds41-draft-descriptors-XXXXXX";
    assert(mkdtemp(temp));
    const fs::path root = temp;
    const std::string identity(64, 'a');
    catalog(root / "catalog.sqlite", root, identity);
    DraftMetadata metadata;
    const auto model = root / "draft.gguf";
    const auto write = [&](const std::string &id) {
        ds41_fixture::write_random_draft_artifact(metadata.draft, model, true, id);
    };
    write(identity);
    {
        auto owner = PreparedDSparkDescriptors::load(
            model.string(), (root / "catalog.sqlite").string(), PlacementBackend::Hip);
        assert_metadata(*owner);
        auto *buft = ggml_backend_cpu_buffer_type();
        const auto draft = deepseek4_size_dspark_draft_graph(owner->drafter(), 128, true, buft);
        const auto projection = deepseek4_size_dspark_context_projection(owner->drafter(), 1, buft);
        assert(draft.arena_bytes && draft.graph_nodes && projection.arena_bytes &&
               projection.graph_nodes);
        assert_metadata(*owner);
    }
    auto fails = [&] {
        bool failed = false;
        try {
            auto owner = PreparedDSparkDescriptors::load(
                model.string(), (root / "catalog.sqlite").string(), PlacementBackend::Hip);
        } catch (const std::exception &) {
            failed = true;
        }
        assert(failed);
    };
    write(std::string(64, 'b'));
    fails();
    auto *norm = metadata.draft.main_norm;
    metadata.draft.main_norm = nullptr;
    write(identity);
    fails();
    metadata.draft.main_norm = norm;
    write(identity);
    fs::resize_file(model, fs::file_size(model) - 1);
    fails();
    fs::remove_all(root);
}
