#include "ggml.h"
#include "ggml-impl.h"
#include <cassert>
#include <initializer_list>
#include <csignal>
#include <cstdio>
#include <sys/wait.h>
#include <unistd.h>

static void check(ggml_type query_type, int tokens, bool masked) {
    auto *ctx = ggml_init({128 * ggml_tensor_overhead() + ggml_graph_overhead_custom(32, false), nullptr, true});
    assert(ctx);
    auto *q = ggml_new_tensor_3d(ctx, query_type, 128, 32, tokens);
    auto *weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, tokens);
    auto *canonical = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 4096);
    auto *map = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 257);
    auto *mask = masked ? ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 257, tokens) : nullptr;
    auto *scores = ggml_ds4_indexer_score_tokenwise_mapped(ctx, q, weights, canonical, map, mask, 511, 2);
    assert(scores->type == GGML_TYPE_F32 && scores->ne[0] == 257 && scores->ne[1] == tokens);
    assert(scores->src[2] == canonical && canonical->ne[1] == 4096);
    assert(scores->src[3] == mask && scores->src[4] == map);
    assert(ggml_get_op_params_i32(scores, 0) == 511 && ggml_get_op_params_i32(scores, 1) == 2);
    assert(ggml_get_op_params_i32(scores, 2) == 1);
    auto *graph = ggml_new_graph_custom(ctx, 32, false);
    ggml_build_forward_expand(graph, scores);
    // Canonical keys remain a leaf: no context-sized gather or cast is added.
    assert(ggml_graph_n_nodes(graph) == 1 && ggml_graph_node(graph, 0) == scores);
    auto *legacy = ggml_ds4_indexer_score(ctx, q, weights, canonical, 511, 2);
    assert(legacy->ne[0] == 4096 && !legacy->src[4]);
    ggml_free(ctx);
}

static void reject_bad_mask() {
    const pid_t child = fork();
    assert(child >= 0);
    if (!child) {
        std::freopen("/dev/null", "w", stderr);
        auto *ctx = ggml_init({32 * ggml_tensor_overhead(), nullptr, true});
        auto *q = ggml_new_tensor_3d(ctx, GGML_TYPE_F32, 128, 32, 1);
        auto *weights = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 32, 1);
        auto *canonical = ggml_new_tensor_2d(ctx, GGML_TYPE_F16, 128, 4096);
        auto *map = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, 257);
        auto *physical_mask = ggml_new_tensor_2d(ctx, GGML_TYPE_F32, 4096, 1);
        (void)ggml_ds4_indexer_score_tokenwise_mapped(ctx, q, weights, canonical, map, physical_mask, 511, 2);
        _exit(0);
    }
    int status = 0;
    assert(waitpid(child, &status, 0) == child);
    assert(WIFSIGNALED(status) && WTERMSIG(status) == SIGABRT);
}
int main() {
    for (auto type : {GGML_TYPE_F32, GGML_TYPE_F16})
        for (int tokens : {1, 3, 5})
            for (bool masked : {false, true}) check(type, tokens, masked);
    reject_bad_mask();
    std::puts("PASS logical indexer map shape/dependencies, bounded decode rows, mask contract and legacy topology");
}
