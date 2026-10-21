// Include the actual private execution owner; no alternative resource model.
// Only CPU GGML buffers are created. No GPU backend/model is initialized.
#include "deepseek4/deepseek4_dspark_spec.cpp"
#include "ggml-backend-impl.h"
#include <array>
#include <cassert>
#include <iostream>
#include <string_view>

namespace {
struct TrackedBuffer {
    ggml_backend_buffer_t buffer = nullptr;
    void (*free)(ggml_backend_buffer_t) = nullptr;
    const char * name = nullptr;
};
std::array<TrackedBuffer, 2> buffers;
std::array<std::string_view, 4> events;
size_t event_count;
bool backend_live, workspace_live;

void free_tracked_buffer(ggml_backend_buffer_t buffer) {
    assert(backend_live && workspace_live);
    for (auto & tracked : buffers) if (tracked.buffer == buffer) {
        events[event_count++] = tracked.name;
        tracked.free(buffer);
        tracked.buffer = nullptr;
        return;
    }
    std::abort();
}
ggml_backend_buffer_t track(ggml_backend_buffer_t buffer, size_t index, const char * name) {
    assert(buffer && !buffers[index].buffer);
    buffers[index] = {buffer, buffer->iface.free_buffer, name};
    assert(buffers[index].free);
    buffer->iface.free_buffer = free_tracked_buffer;
    return buffer;
}
void free_snapshot_backend(ggml_backend_t backend) {
    assert(backend_live && workspace_live);
    for (const auto & tracked : buffers) assert(!tracked.buffer);
    events[event_count++] = "backend";
    ggml_backend_free(backend);
    backend_live = false;
}
void check(bool unwind) {
    using namespace luce::common;
    event_count = 0;
    backend_live = workspace_live = true;
    auto model_backend = ggml_backend_cpu_init();
    assert(model_backend);
    DeepSeek4Weights weights;
    DeepSeek4Cache cache;
    cache.max_ctx = 8;
    cache.cur_pos = 2;
    cache.ctx = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
    cache.hc_state = ggml_new_tensor_1d(cache.ctx, GGML_TYPE_F32, 16);
    cache.buf = ggml_backend_alloc_ctx_tensors(cache.ctx, model_backend);
    assert(cache.buf);
    ggml_backend_buffer_clear(cache.buf, 0);
    DSparkDrafter drafter;
    bool caught = false;
    try {
        SnapshotBackendLease snapshots(ggml_backend_cpu_init(), free_snapshot_backend);
        assert(snapshots);
        auto snapshot_backend = snapshots.get();
        auto workspace = std::shared_ptr<void>(new int(1), [](void * value) {
            assert(!backend_live && workspace_live);
            for (const auto & tracked : buffers) assert(!tracked.buffer);
            events[event_count++] = "workspace";
            workspace_live = false;
            delete static_cast<int *>(value);
        });
        DeepSeek4SnapshotAllocator allocator = [snapshot_backend](ggml_context * ctx) {
            return track(ggml_backend_alloc_ctx_tensors(ctx, snapshot_backend), 0, "snapshot");
        };
        DSparkSerialExecutionOwner execution(weights, cache, model_backend, 0, drafter,
            std::move(snapshots), std::move(allocator), std::move(workspace), nullptr, nullptr, nullptr);
        assert(execution.target.snapshot_kv());
        execution.rollback.pinned_context = ggml_init({4 * ggml_tensor_overhead(), nullptr, true});
        ggml_new_tensor_1d(execution.rollback.pinned_context, GGML_TYPE_I8, 64);
        execution.rollback.pinned_buf = track(ggml_backend_alloc_ctx_tensors(
            execution.rollback.pinned_context, snapshot_backend), 1, "rollback");
        if (unwind) throw std::runtime_error("injected numerical-round exception");
    } catch (const std::runtime_error &) {
        caught = true;
    }
    assert(caught == unwind);
    assert(!backend_live && !workspace_live && event_count == 4);
    assert((events == std::array<std::string_view, 4>{"rollback", "snapshot", "backend", "workspace"}));
    ggml_backend_buffer_free(cache.buf);
    ggml_free(cache.ctx);
    ggml_backend_free(model_backend);
}
// Exercise the real session facade and compatibility wrapper without a model
// forward. Numerical equivalence requires the separate random draft fixture.
void session_lifecycle() {
    using namespace luce::common;
    auto backend = ggml_backend_cpu_init();
    assert(backend);
    DeepSeek4Weights weights;
    weights.n_embd = 8;
    weights.n_swa = 4;
    DeepSeek4Cache cache;
    cache.max_ctx = 16;
    DSparkDrafter drafter;
    drafter.n_target_layers = 1;
    drafter.block_size = 1;
    std::vector<float> features(8, .125f);
    { // Sessions retire before their borrowed model/backend bindings.
        ThinkingBudget first_budget, second_budget;
        auto cancelled = [] { return true; };
        DSparkSerialSession first({backend, 0, weights, cache, drafter, 4, 7, 2,
            first_budget, {}, nullptr, nullptr, nullptr, nullptr, cancelled, nullptr});
        DSparkSerialSession second({backend, 0, weights, cache, drafter, 9, 11, 3,
            second_budget, {}, nullptr, nullptr, nullptr, nullptr, cancelled, nullptr});
        bool caught = false;
        try { first.step(); } catch (const std::logic_error &) { caught = true; }
        assert(caught);
        assert(first.initialize(features.data(), 1));
        assert(second.initialize(features.data(), 1));
        assert(first.can_step() && second.can_step());
        const auto stopped = first.step();
        assert(stopped.terminal && stopped.ok && !stopped.emitted && !stopped.committed);
        assert(!first.can_step() && second.can_step());
        assert(first.last_emitted_tokens().empty());
        assert(second.step().terminal && !second.can_step());
        float rate = -1;
        DSparkEndState end_state;
        assert(first.finish(&rate, &end_state) && rate == 0 && !end_state.ready());
        caught = false;
        try { first.finish(&rate, &end_state); } catch (const std::logic_error &) { caught = true; }
        assert(caught);
        assert(second.finish(nullptr, nullptr));

        std::vector<int32_t> output{-7};
        ThinkingBudget wrapper_budget;
        assert(run_deepseek4_dspark_spec_decode(backend, 0, weights, cache, drafter,
            4, 7, 2, wrapper_budget, features.data(), 1, output, &rate,
            {}, nullptr, nullptr, nullptr, nullptr, cancelled, nullptr, &end_state));
        assert((output == std::vector<int32_t>{-7}) && rate == 0 && !end_state.ready());

        ThinkingBudget failing_budget;
        DSparkSerialSession failing({backend, 0, weights, cache, drafter, 4, 7, 2,
            failing_budget, {}, nullptr, nullptr, nullptr, nullptr,
            []() -> bool { throw std::runtime_error("cancel hook failure"); }, nullptr});
        assert(failing.initialize(features.data(), 1));
        caught = false;
        try { failing.step(); } catch (const std::runtime_error &) { caught = true; }
        assert(caught && !failing.can_step());
        end_state.position = 99;
        end_state.logits = {1.f};
        assert(!failing.finish(nullptr, &end_state) && !end_state.ready());
    }
    ggml_backend_free(backend);
}
} // namespace
int main() {
    check(false);
    check(true);
    session_lifecycle();
    std::cout << "PASS actual serial MTP owner: rollback/snapshot/backend/workspace retirement on return and exception\n";
}
