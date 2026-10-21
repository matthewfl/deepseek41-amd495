// A bounded MLA-lane test: real indexer and attention, random tensor leaves;
// no checkpoint, FFN, whole model, or long prefill. Small MLA heads keep
// attention on the generic explicit implementation; the trained indexer uses
// its actual 32-head/128-wide scorer. This isolates row selection from the
// independently different F16/current-KV transport profiles.
#include "deepseek4/deepseek4_graph.cpp"
#include <cassert>
#include <cstdio>
using namespace luce::common;
namespace {
struct Result {
    std::vector<int32_t> selected;
    std::vector<float> output;
};
Result run(ggml_backend_t backend, DeepSeek4Weights &w, DeepSeek4Layer &L, ggml_tensor *cur,
           ggml_tensor *qr, ggml_tensor *query, ggml_tensor *current, ggml_tensor *raw,
           ggml_tensor *comp, ggml_tensor *index, ggml_tensor *indices, bool gathered,
           ggml_tensor *pos, ggml_tensor *neg, ggml_tensor *inherited = nullptr) {
    auto ctx = ggml_init({16 << 20, nullptr, true});
    assert(ctx);
    auto gf = ggml_new_graph_custom(ctx, 4096, false);
    DeepSeek4MlaLaneBindings lane{};
    lane.history_mode = gathered ? DeepSeek4MlaLaneBindings::HistoryMode::ChronologicalGathered
                                 : DeepSeek4MlaLaneBindings::HistoryMode::ContiguousRing;
    lane.raw_kv = raw;
    lane.comp_kv = comp;
    lane.index_comp_kv = index;
    lane.write_raw = false;
    lane.write_comp = false;
    lane.n_comp_live = lane.n_index_comp_live = 4;
    if (gathered) {
        lane.raw_history =
            ggml_cast(ctx, ggml_view_2d(ctx, raw, 32, 8, raw->nb[1], 0), GGML_TYPE_F32);
        lane.n_raw_history = 8;
        lane.comp_history = ggml_get_rows(ctx, comp, indices);
        lane.n_comp_history = 4;
        lane.index_comp_history = ggml_get_rows(ctx, index, indices);
        lane.n_index_comp_history = 4;
    }
    ggml_tensor *selection = inherited;
    lane.index_selection = &selection;
    DeepSeek4PreparedProjectedLane projected{};
    projected.normalized_q_lora = qr;
    projected.q = query;
    projected.kv = current;
    projected.rope_pos = pos;
    DeepSeek4AttentionGraphInputs inputs{};
    inputs.rope_pos = pos;
    inputs.neg_pos = neg;
    std::vector<DeepSeek4I32InputBinding> ib;
    std::vector<DeepSeek4I32ArrayBinding> iab;
    std::vector<DeepSeek4I64ArrayBinding> lab;
    ggml_tensor *context = nullptr;
    auto output = build_mla_attention_lane_core(ctx, gf, cur, w, L, lane, 0, 8, 1, &inputs, ib, iab,
                                                lab, nullptr, DeepSeek4AttentionImpl::Explicit,
                                                &projected, &context);
    assert(output && context && selection && selection->ne[0] == 2);
    assert(ib.empty() && iab.empty() && lab.empty());
    ggml_set_output(selection);
    ggml_set_output(output);
    ggml_build_forward_expand(gf, selection);
    ggml_build_forward_expand(gf, output);
    auto alloc = ggml_gallocr_new(ggml_backend_get_default_buffer_type(backend));
    assert(ggml_gallocr_alloc_graph(alloc, gf));
    assert(ggml_backend_graph_compute(backend, gf) == GGML_STATUS_SUCCESS);
    Result r;
    r.selected.resize(2);
    r.output.resize(ggml_nelements(output));
    ggml_backend_tensor_get(selection, r.selected.data(), 0, 8);
    ggml_backend_tensor_get(output, r.output.data(), 0, r.output.size() * 4);
    ggml_gallocr_free(alloc);
    ggml_free(ctx);
    return r;
}
} // namespace
int main() {
    setenv("LUCE_HIP_NO_AUTO_UMA", "1", 1);
    auto backend = ggml_backend_cuda_init(0);
    assert(backend);
    auto ctx = ggml_init({1 << 20, nullptr, true});
    assert(ctx);
    DeepSeek4Weights w;
    w.n_layer = 1;
    w.n_embd = 32;
    w.n_lora_q = 32;
    w.n_head = 2;
    w.head_dim = 32;
    w.n_rot = 0;
    w.n_swa = 128;
    w.n_indexer_head = 32;
    w.n_indexer_head_dim = 128;
    w.n_indexer_top_k = 2;
    w.shared_index_topk = true;
    w.compress_ratios = {2};
    w.kv_source_flags = {1};
    w.index_source_flags = {1};
    w.kv_src = {0};
    w.idx_src = {0};
    w.layers.resize(1);
    auto &L = w.layers[0];
    auto tensor = [&](ggml_type type, int x, int y = 1, int z = 1) {
        return ggml_new_tensor_3d(ctx, type, x, y, z);
    };
    L.indexer_attn_q_b = tensor(GGML_TYPE_F32, 32, 4096);
    L.indexer_proj = tensor(GGML_TYPE_F32, 32, 32);
    auto cur = tensor(GGML_TYPE_F32, 32), qr = tensor(GGML_TYPE_F32, 32);
    auto query = tensor(GGML_TYPE_F32, 32, 2), current = tensor(GGML_TYPE_F32, 32);
    auto raw = tensor(GGML_TYPE_F16, 32, 128), dense_comp = tensor(GGML_TYPE_F16, 32, 8),
         dense_index = tensor(GGML_TYPE_F16, 128, 8);
    auto paged_comp = tensor(GGML_TYPE_F16, 32, 8), paged_index = tensor(GGML_TYPE_F16, 128, 8);
    auto carrier = tensor(GGML_TYPE_I32, 2);
    auto indices = tensor(GGML_TYPE_I32, 4), pos = tensor(GGML_TYPE_I32, 1),
         neg = tensor(GGML_TYPE_I32, 1);
    auto buffer = ggml_backend_alloc_ctx_tensors(ctx, backend);
    assert(buffer);
    int counter = 1;
    for (auto t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        if (t->type == GGML_TYPE_I32)
            continue;
        std::vector<float> values(ggml_nelements(t));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = std::sin(float(++counter) * .017f) * .25f;
        if (t->type == GGML_TYPE_F16) {
            std::vector<ggml_fp16_t> half(values.size());
            for (size_t i = 0; i < half.size(); ++i)
                half[i] = ggml_fp32_to_fp16(values[i]);
            ggml_backend_tensor_set(t, half.data(), 0, half.size() * 2);
        } else
            ggml_backend_tensor_set(t, values.data(), 0, values.size() * 4);
    }
    const int32_t map[]{3, 1, 6, 0}, p = 8, n = -8;
    ggml_backend_tensor_set(indices, map, 0, sizeof(map));
    ggml_backend_tensor_set(pos, &p, 0, 4);
    ggml_backend_tensor_set(neg, &n, 0, 4);
    // Copy identical logical histories through a noncontiguous physical map.
    for (auto pair : {std::pair<ggml_tensor *, ggml_tensor *>{dense_comp, paged_comp},
                      {dense_index, paged_index}}) {
        std::vector<ggml_fp16_t> row(pair.first->ne[0]);
        for (int i = 0; i < 4; ++i) {
            ggml_backend_tensor_get(pair.first, row.data(), i * row.size() * 2, row.size() * 2);
            ggml_backend_tensor_set(pair.second, row.data(), map[i] * row.size() * 2,
                                    row.size() * 2);
        }
    }
    std::vector<ggml_fp16_t> raw_row(32);
    std::vector<float> exact(32);
    ggml_backend_tensor_get(raw, raw_row.data(), 8 * 64, 64);
    for (int i = 0; i < 32; ++i)
        exact[i] = ggml_fp16_to_fp32(raw_row[i]);
    ggml_backend_tensor_set(current, exact.data(), 0, 128);
    auto dense = run(backend, w, L, cur, qr, query, current, raw, dense_comp, dense_index, indices,
                     false, pos, neg);
    auto paged = run(backend, w, L, cur, qr, query, current, raw, paged_comp, paged_index, indices,
                     true, pos, neg);
    assert(dense.selected == paged.selected);
    ggml_backend_tensor_set(carrier, paged.selected.data(), 0, 8);
    w.index_source_flags = {0}; // A later layer must consume the producer's IDs.
    auto reader = run(backend, w, L, cur, qr, query, current, raw, paged_comp, paged_index, indices,
                      true, pos, neg, carrier);
    assert(reader.selected == dense.selected);
    assert(reader.output == paged.output);

    double error = 0, energy = 0;
    for (size_t i = 0; i < dense.output.size(); ++i) {
        assert(std::isfinite(paged.output[i]));
        error += std::pow(double(dense.output[i] - paged.output[i]), 2);
        energy += std::pow(double(dense.output[i]), 2);
    }
    std::fprintf(stderr, "topk2 selected=%d,%d reader_shared_selection=exact output_nmse=%.12g\n",
                 paged.selected[0], paged.selected[1], error / std::max(energy, 1e-30));
    assert(error / std::max(energy, 1e-30) < 1e-12);
    ggml_backend_buffer_free(buffer);
    ggml_free(ctx);
    ggml_backend_free(backend);
}
