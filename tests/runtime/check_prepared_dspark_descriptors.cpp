#include "deepseek4/paged_mtp_cohort_memory_plan.h"
#include "deepseek4/startup_workspace_plan.h"
#include "deepseek4/deepseek4_engram.h"
#include "deepseek4/dspark_startup_metadata.h"
#include "ggml-cuda.h"
#include "deepseek4/mtp_graph_working_set.h"
#include "deepseek4/startup_execution_working_set.h"
#include "deepseek4/prepared_model_descriptors.h"
#include "deepseek4/prepared_dspark_descriptors.h"
#include "deepseek4/dspark_graph_sizing.h"
#include "prefill/random_draft_artifact.h"
#include "ggml-cpu.h"
#include <sqlite3.h>
#include <cassert>
#include <filesystem>
#include <unistd.h>
#include <chrono>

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
    if (argc == 3 || argc == 4 || argc == 5) {
        auto owner = PreparedDSparkDescriptors::load(argv[1], argv[2], PlacementBackend::Hip);
        assert_metadata(*owner);
        assert(owner->drafter().core.n_layer == 3);
        if (argc >= 4) {
            const bool cache_check = argc == 5 && std::string(argv[4]) == "--sizing-cache";
            const bool operating = cache_check || (argc == 5 && std::string(argv[4]) == "--operating-four-metadata");
            const bool cohort128 = argc == 5 && (std::string(argv[4]) == "--startup-four-cohort-metadata" ||
                std::string(argv[4]) == "--startup-four-cohort-128-metadata");
            const bool capture256 = argc == 5 && std::string(argv[4]) == "--startup-four-capture256-metadata";
            const bool capture512 = argc == 5 && std::string(argv[4]) == "--startup-four-capture512-metadata";
            const bool ar_capture128 = capture256 || capture512 ||
                (argc == 5 && std::string(argv[4]) == "--startup-four-capture128-metadata");
            const bool four128 = cohort128 || ar_capture128 || (argc == 5 && std::string(argv[4]) == "--startup-four-128-metadata");
            const int selected_prefill_rows = cohort128 || capture512 ? 512 : capture256 ? 256 : four128 ? 128 : 4096;
            const bool four = operating || four128 || (argc == 5 && std::string(argv[4]) == "--startup-four-metadata");
            const bool startup = four || (argc == 5 && std::string(argv[4]) == "--startup-hip");
            const bool hip = !four && argc == 5 && (std::string(argv[4]) == "--hip" || startup);
            // Device metadata only in four-stream sizing mode: no stream, payload,
            // HIP graph, or GPU numerical execution is created.
            auto *backend = four ? nullptr : (hip ? ggml_backend_cuda_init(0) : ggml_backend_cpu_init());
            assert(four || backend);
            auto *buft = four ? ggml_backend_cuda_buffer_type(0) : ggml_backend_get_default_buffer_type(backend);
            assert(buft);
            PreparedModelDescriptorRequest request;
            request.slots = four ? 4 : 2;
            request.capture_layers = owner->drafter().capture_layer_ids;
            request.max_context = operating ? 460800 : four ? 401408 : 73728;
            request.images = operating;
            request.physical_blocks = request.slots * ((request.max_context + 127) / 128);
            request.backend_capabilities = luce::deepseek4::graph_backend_capabilities("HIP");
            auto target = PreparedModelDescriptors::load(argv[3], argv[2], request);
            if (cache_check) {
                StartupExecutionSizingCache cache{*target, *owner, buft, {}, {}};
                for (uint32_t history : {8192u, 16384u}) for (int rows : {128, 512}) {
                    const auto t0=std::chrono::steady_clock::now();
                    const auto gold = size_startup_execution_working_set(*target,*owner,buft,rows,false,history);
                    const auto t1=std::chrono::steady_clock::now();
                    const auto actual = size_startup_execution_working_set(*target,*owner,buft,rows,false,history,&cache);
                    if (!gold.complete || !actual.complete) std::fprintf(stderr,"CACHE PROOF history=%u rows=%d gold=%s cached=%s\n",history,rows,gold.reason.c_str(),actual.reason.c_str());
                    const auto t2=std::chrono::steady_clock::now();
                    std::printf("CACHE timing history=%u rows=%d uncached_ms=%.1f cached_ms=%.1f\n",history,rows, std::chrono::duration<double,std::milli>(t1-t0).count(),std::chrono::duration<double,std::milli>(t2-t1).count());
                    std::fflush(stdout);
                    assert(gold.complete && actual.complete);
                    assert(gold.execution_floor==actual.execution_floor);
                    assert(gold.kernel_pool_bytes==actual.kernel_pool_bytes);
                    assert(gold.verifier==actual.verifier && gold.mtp==actual.mtp);
                    assert(gold.prefill_native==actual.prefill_native && gold.prefill_host==actual.prefill_host);
                    assert(gold.prefill_metadata==actual.prefill_metadata && gold.shared_hc==actual.shared_hc);
                    assert(gold.phase_exclusive_saved==actual.phase_exclusive_saved);
                    assert(cache.verifiers.size()==(history==8192?1u:2u) && cache.mtp.has_value());
                }
                StartupExecutionSizingCache wrong{*target,*owner,ggml_backend_cpu_buffer_type(),{}, {}};
                assert(!size_startup_execution_working_set(*target,*owner,buft,128,false,128,&wrong).complete);
                puts("PASS cached/uncached operating proofs exact across rows/history; backend mismatch rejected");
                return 0;
            }
            if (operating) {
                for(uint32_t history=8192;;) {
                    for(int rows:{512,256,128}) {
                        const auto plan=size_startup_execution_working_set(*target,*owner,buft,rows,false,history);
                        std::printf("Operating history=%u rows=%d complete=%d floor=%llu kernel=%llu reason=%s\n",
                            history,rows,int(plan.complete),(unsigned long long)plan.execution_floor,
                            (unsigned long long)plan.kernel_pool_bytes,plan.reason.c_str());
                        assert(plan.complete);
                    }
                    if(history>=request.max_context)break;
                    history=uint32_t(std::min<uint64_t>(request.max_context,uint64_t(history)*2));
                }
                std::printf("PASS all 450k-context operating history proofs; metadata only, no weights or GPU execution\n");
                return 0;
            }
            if (four) {
                const auto metadata = inspect_dspark_startup_metadata(argv[1], buft);
                std::printf("Four-stream immutable MTP bytes=%llu context=%u slots=%u blocks=%u\n",
                    (unsigned long long)metadata.weight_bytes, request.max_context,
                    request.slots, request.physical_blocks);
            }
            const auto estimate =
                size_mtp_graph_working_set(*owner, target->weights().output, buft, {128, true});
            std::printf(
                "MTP graphs: retained=%zu transient=%zu named_total=%zu projection_shapes=%zu\n",
                estimate.retained_bytes, estimate.transient_peak_bytes, estimate.total_bytes,
                estimate.projection_shapes);
            size_t projections = 0;
            for (const auto &slot : estimate.projections)
                projections += slot.charged_bytes;
            std::printf("draft=%zu projections=%zu projection_stage=%zu greedy=%zu fallback=%zu "
                        "draft_host_cache=%zu hidden_graph=%zu hidden_logits_host=%zu "
                        "fallback_hidden=%zu\n",
                        estimate.draft.charged_bytes, projections, estimate.projection_stage_bytes,
                        estimate.greedy_head.charged_bytes, estimate.fallback_head.charged_bytes,
                        estimate.draft_host_cache_bytes, estimate.hidden_logits.charged_bytes,
                        estimate.hidden_logits_host_bytes,
                        estimate.fallback_candidate_hidden_bytes);
            const auto &scratch = estimate.kernel_scratch;
            std::printf("MTP scratch: complete=%d transient=%zu retained=%zu total=%zu "
                        "unsupported=%zu reason=%s\n",
                        int(scratch.complete), scratch.transient_charge, scratch.retained_charge,
                        scratch.total_charge, scratch.unsupported_nodes, scratch.reason.c_str());
            assert(estimate.total_with_kernel_scratch.has_value() == scratch.complete);
            if (scratch.complete)
                assert(*estimate.total_with_kernel_scratch ==
                       estimate.total_bytes + scratch.total_charge);
            const auto report = [](const char *name, const GraphKernelScratchEstimate &value) {
                std::printf("%s scratch: complete=%d transient=%zu retained=%zu unsupported=%zu "
                            "reason=%s\n",
                            name, int(value.complete), value.transient_charge,
                            value.retained_charge, value.unsupported_nodes, value.reason.c_str());
            };
            report("draft", estimate.draft.kernel_scratch);
            report("projection slot0", estimate.projections[0].kernel_scratch);
            report("greedy head", estimate.greedy_head.kernel_scratch);
            report("fallback head", estimate.fallback_head.kernel_scratch);
            report("hidden logits", estimate.hidden_logits.kernel_scratch);
            if (startup) {
                const auto plan = cohort128 ? size_startup_cohort_execution_working_set(*target,*owner,buft) :
                    size_startup_execution_working_set(*target, *owner, buft, selected_prefill_rows,ar_capture128);
                std::printf("Startup: complete=%d reason=%s floor=%llu pool=%llu prefill_rows=%d "
                            "prefill_native=%llu prefill_host=%llu prefill_metadata=%llu "
                            "shared_hc=%llu verifier=%llu mtp=%llu engram=%llu opaque=%llu replay_opaque=%llu\n",
                    plan.complete, plan.reason.c_str(), (unsigned long long)plan.execution_floor,
                    (unsigned long long)plan.kernel_pool_bytes, plan.maximum_prefill_rows,
                    (unsigned long long)plan.prefill_native, (unsigned long long)plan.prefill_host,
                    (unsigned long long)plan.prefill_metadata, (unsigned long long)plan.shared_hc,
                    (unsigned long long)plan.verifier, (unsigned long long)plan.mtp,
                    (unsigned long long)plan.engram_immutable, (unsigned long long)plan.opaque_platform, (unsigned long long)plan.opaque_replay);
                if(cohort128)std::printf("Cohort execution proof: complete=%d rows=%u min_context=%u "
                    "max_context=%u families=%zu reason=%s\n",plan.complete,plan.cohort_rows,
                    plan.cohort_min_context,plan.cohort_max_context,plan.cohort_topology_families,plan.reason.c_str());
                if (four128 && plan.complete) {
                    const auto &w = target->weights();
                    const auto &cache = target->cache().plan;
                    const auto draft = inspect_dspark_startup_metadata(argv[1], buft);
                    const auto layers = deepseek4_layer_geometries(w);
                    const auto rollback = plan_paged_mtp_rollback(cache, layers, sizeof(DeepSeek4EngramTokens));
                    const PagedMtpTargetMemoryLayout round(rollback, w.n_embd, w.n_vocab,
                        draft.capture_layers.size(), cache.max_blocks_per_sequence, sizeof(ds41_sample_row),
                        plan_paged_mtp_journal_images(w.n_layer, w.n_expert, sizeof(ds41_sample_tail)));
                    luce::deepseek4::PagedMtpMemoryGeometry geometry;
                    geometry.slots = cache.slots;
                    geometry.capture_layers = draft.capture_layers.size();
                    geometry.embedding = w.n_embd; geometry.verify_rows = 5; geometry.target_hc = w.n_hc;
                    geometry.draft_block = draft.block; geometry.vocabulary = draft.vocabulary;
                    geometry.max_context = cache.max_ctx;
                    geometry.projected = {draft.head_dim, draft.window, draft.layers};
                    geometry.shared_weight_bytes = draft.weight_bytes;
                    geometry.shared_round_scratch_bytes = round.total - round.embeddings;
                    geometry.shared_target_rollback_bytes = round.embeddings;
                    const auto mtp = luce::deepseek4::plan_paged_mtp_memory(geometry);
                    const auto workspace = luce::deepseek4::startup_workspace_plan(0, &cache, layers,
                        w.n_vocab, w.n_embd, sizeof(DeepSeek4EngramTokens), &geometry);
                    const auto total = luce::deepseek4::startup_workspace_fixed_bytes(workspace) + plan.execution_floor;
                    std::printf("Fixed workspace: paged=%llu checkpoints=%llu transport=%llu mtp_workspace=%llu "
                        "mtp_weights=%llu total_with_execution=%llu all_slots=%llu prefix_features=%llu cold_capture=%llu "
                        "round=%llu rollback=%llu slot_scratch=%llu\n",
                        (unsigned long long)workspace.paged_persistent, (unsigned long long)workspace.checkpoint_state,
                        (unsigned long long)workspace.transport, (unsigned long long)workspace.mtp_workspace,
                        (unsigned long long)workspace.shared_mtp_weights, (unsigned long long)total,
                        (unsigned long long)mtp.all_slots, (unsigned long long)mtp.prefix_features,
                        (unsigned long long)mtp.shared_cold_capture, (unsigned long long)mtp.shared_round,
                        (unsigned long long)mtp.shared_rollback, (unsigned long long)mtp.slot_request_scratch);
                    if (cohort128) {
                        const auto journal = ggml_nbytes(w.adaptive_usage_counts);
                        const size_t expected_journal = size_t(w.n_layer) *
                            (2 * size_t(w.n_expert) * sizeof(uint64_t) + sizeof(ds41_sample_tail));
                        if (journal != expected_journal)
                            throw std::invalid_argument("cohort proof requires authenticated sample-tail journal");
                        const auto owners = plan_paged_mtp_cohort_owners(target->cache(), w.n_embd,
                            w.n_vocab, draft.capture_layers.size() * size_t(w.n_embd), journal);
                        const auto cohort_workspace = replace_paged_mtp_serial_round(workspace, mtp, round.total, owners);
                        // The legacy arena is one physical owner; verify that
                        // its old split admission terms equal that exact charge.
                        assert(luce::deepseek4::workspace_align(round.total, 4096) ==
                               cohort_workspace.replaced_serial_round);
                        const auto projection = luce::deepseek4::startup_workspace_fixed_bytes(cohort_workspace.workspace)
                            + plan.execution_floor;
                        uint64_t baseline = 0, minimum_layer = 0;
                        for (const auto &layer : w.layers) {
                            uint64_t bytes = 0;
                            for (auto *tensor : {layer.ffn_gate_exps, layer.ffn_up_exps, layer.ffn_down_exps})
                                bytes = luce::deepseek4::workspace_add(bytes, ggml_nbytes(tensor));
                            baseline = luce::deepseek4::workspace_add(baseline, bytes);
                            minimum_layer = std::max(minimum_layer, bytes);
                        }
                        std::printf("Cohort owners: slot_rollback_payload=%llu slot_rollback_charge=%llu "
                            "all_rollback=%llu lane_payload=%llu lane_charge=%llu journal_payload=%llu "
                            "journal_charge=%llu journal_backup=%llu total_charge=%llu replaced_serial_round=%llu "
                            "serial_round_payload=%llu serial_round_reservation=%llu retained_serial_slack=%llu\n",
                            (unsigned long long)owners.slot_rollback_payload, (unsigned long long)owners.slot_rollback_charge,
                            (unsigned long long)owners.all_rollback_charge, (unsigned long long)owners.lane_payload,
                            (unsigned long long)owners.lane_charge, (unsigned long long)owners.journal_payload,
                            (unsigned long long)owners.journal_charge, (unsigned long long)owners.journal_backup_bytes,
                            (unsigned long long)owners.total_charge, (unsigned long long)cohort_workspace.replaced_serial_round,
                            (unsigned long long)round.total, (unsigned long long)cohort_workspace.serial_round_reservation,
                            (unsigned long long)cohort_workspace.retained_serial_round_slack);
                        std::printf("Cohort fixed: mtp_workspace=%llu legacy_execution=%llu "
                            "projected_workspace_with_serial_verifier=%llu full_baseline=%llu minimum_layer=%llu "
                            "owner_complete=1 wide_graph_complete=%d production_admission=0\n",
                            (unsigned long long)cohort_workspace.workspace.mtp_workspace,
                            (unsigned long long)cohort_workspace.workspace.execution,
                            (unsigned long long)projection, (unsigned long long)baseline,
                            (unsigned long long)minimum_layer,int(plan.cohort_rows==12));
                        assert(!cohort_workspace.workspace.derived_execution_complete);
                    }
                }
                std::fflush(stdout);
                if(cohort128 && plan.complete)assert(plan.cohort_rows==12 &&
                    plan.cohort_min_context==131072 && plan.cohort_max_context==139264 &&
                    plan.cohort_topology_families==3108);
                assert(plan.complete && plan.reason.empty() && plan.maximum_prefill_rows == selected_prefill_rows);
                assert(plan.execution_floor == plan.kernel_pool_bytes + plan.prefill_native +
                    plan.prefill_host + plan.prefill_metadata + plan.shared_hc + plan.verifier +
                    plan.mtp + plan.engram_immutable + plan.opaque_platform + plan.opaque_replay -
                    plan.phase_exclusive_saved);
                assert(plan.opaque_platform == uint64_t(1) << 30);
                assert(plan.opaque_replay == uint64_t(256) << 20);
                uint64_t previous_floor = plan.execution_floor;
                for (int rows : (four ? std::vector<int>{3072, 2048, 512, 256, 128} :
                        std::vector<int>{3072, 2048})) {
                    const auto tier = size_startup_execution_working_set(*target, *owner, buft, rows);
                    assert(tier.complete && tier.reason.empty() && tier.maximum_prefill_rows == rows);
                    assert(tier.execution_floor == tier.kernel_pool_bytes + tier.prefill_native +
                        tier.prefill_host + tier.prefill_metadata + tier.shared_hc + tier.verifier +
                        tier.mtp + tier.engram_immutable + tier.opaque_platform + tier.opaque_replay);
                    assert(tier.execution_floor < previous_floor);
                    assert(tier.verifier == plan.verifier && tier.mtp == plan.mtp);
                    assert(tier.opaque_platform == plan.opaque_platform);
                    assert(tier.opaque_replay == plan.opaque_replay);
                    assert(tier.engram_immutable == plan.engram_immutable);
                    assert(tier.shared_hc == plan.shared_hc);
                    previous_floor = tier.execution_floor;
                    std::printf("Startup tier: rows=%d floor=%llu pool=%llu\n", rows,
                        (unsigned long long)tier.execution_floor,
                        (unsigned long long)tier.kernel_pool_bytes);
                }
                assert(!size_startup_execution_working_set(*target, *owner, buft, 0).complete);
                assert(!size_startup_execution_working_set(*target, *owner, buft, 8192).complete);
                assert_metadata(*owner);
                for (auto *t = ggml_get_first_tensor(target->weights().ctx); t;
                     t = ggml_get_next_tensor(target->weights().ctx, t))
                    assert(!t->data && !t->buffer);
            }
            if (backend) ggml_backend_free(backend);
        }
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
        auto *head =
            ggml_new_tensor_2d(metadata.draft.core.ctx, GGML_TYPE_BF16,
                               owner->drafter().core.n_embd, owner->drafter().core.n_vocab);
        const auto estimate = size_mtp_graph_working_set(*owner, head, buft, {128, true});
        assert(estimate.projection_shapes == 128 && estimate.draft_shapes == 1);
        assert(!estimate.kernel_scratch.complete && !estimate.total_with_kernel_scratch);
        assert(!draft.kernel_scratch.complete && !projection.kernel_scratch.complete);
        assert(estimate.head_shapes == 9);
        assert(estimate.greedy_head.pinned_stage_bytes &&
               !estimate.fallback_head.pinned_stage_bytes);
        assert(estimate.transient_peak_bytes >= estimate.hidden_logits.charged_bytes +
                                                    estimate.hidden_logits_host_bytes +
                                                    estimate.fallback_candidate_hidden_bytes);
        const auto page = [](size_t bytes) { return (bytes + 4095) / 4096 * 4096; };
        size_t retained = estimate.draft.charged_bytes + estimate.greedy_head.charged_bytes +
                          estimate.fallback_head.charged_bytes +
                          page(estimate.projection_stage_bytes);
        std::array<size_t, DSparkContextProjectionGraphSlots> arenas{}, metadata_sizes{};
        for (int cols = 1; cols <= 128; ++cols) {
            const auto value =
                deepseek4_size_dspark_context_projection(owner->drafter(), cols, buft);
            arenas[value.cache_slot] = std::max(arenas[value.cache_slot], value.arena_bytes);
            metadata_sizes[value.cache_slot] =
                std::max(metadata_sizes[value.cache_slot], value.metadata_bytes);
        }
        for (size_t slot = 0; slot < estimate.projections.size(); ++slot) {
            assert(estimate.projections[slot].arena_bytes == arenas[slot]);
            assert(estimate.projections[slot].metadata_bytes == metadata_sizes[slot]);
            retained += estimate.projections[slot].charged_bytes;
        }
        retained += estimate.draft_host_cache_bytes;
        assert(retained == estimate.retained_bytes);
        assert(estimate.total_bytes == retained + estimate.transient_peak_bytes);
        assert(estimate.transient_host_capacity_bytes ==
               estimate.hidden_logits_host_bytes + estimate.fallback_candidate_hidden_bytes);
        // Mirror the actual fill-assign paths, including a temporary empty
        // logical window. Fixed maximum shapes must not ratchet capacities.
        for (size_t bytes : {estimate.draft_host_padding_bytes, estimate.draft_host_mask_bytes,
                             estimate.draft_host_scale_bytes}) {
            std::vector<float> cache;
            const size_t count = bytes / sizeof(float);
            for (int round = 0; round < 32; ++round) {
                cache.assign(count, 0.f);
                assert(cache.capacity() == count);
                cache.assign(0, 0.f);
                assert(cache.capacity() == count);
            }
        }
        const auto short_window = size_mtp_graph_working_set(*owner, head, buft, {7, true});
        assert(short_window.projection_shapes == 7 && !short_window.projections[0].charged_bytes);
        assert(short_window.draft.charged_bytes == estimate.draft.charged_bytes);
        bool unprojected_rejected = false;
        try {
            (void)size_mtp_graph_working_set(*owner, head, buft, {8, false});
        } catch (const std::invalid_argument &) {
            unprojected_rejected = true;
        }
        assert(unprojected_rejected);
        bool rejected = false;
        try {
            (void)size_mtp_graph_working_set(*owner, head, buft, {129, true});
        } catch (const std::invalid_argument &) {
            rejected = true;
        }
        assert(rejected);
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
