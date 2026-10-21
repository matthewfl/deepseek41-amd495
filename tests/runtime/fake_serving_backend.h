#pragma once

#include "common/model_backend.h"
#include <atomic>
#include <cassert>
#include <chrono>
#include <thread>

namespace luce::common::test {

// Deliberately no weights, device or model initialization. It participates in
// the production serving and snapshot contracts using tiny host tensors.
struct FakeServingBackend final : ModelBackend {
    std::atomic<bool> entered{false};
    std::atomic<bool> cancelled{false};
    std::atomic<bool> wait_for_cancel{false};
    std::atomic<bool> resource_exhausted{false};
    std::atomic<bool> invalid_metrics{false};
    OwnedSnapshot adopted;
    bool live_cache = false;
    int live_slot = -1;
    int live_pos = 0;
    int current_pos = 0;
    std::atomic<int> deferred_saves{0};
    std::atomic<int> snapshot_copies{0};
    std::atomic<int> restores{0};
    std::atomic<int> foreground_count{0};
    std::shared_ptr<void> acquire_foreground_activity() override {
        foreground_count.fetch_add(1);
        return std::shared_ptr<void>(this, [this](void *) { foreground_count.fetch_sub(1); });
    }
    bool live_session_cache_only() const override { return live_cache; }

    void print_ready_banner() const override {}
    bool park(ParkTarget) override { return true; }
    bool unpark(ParkTarget) override { return true; }
    bool is_target_parked() const override { return false; }
    std::string serving_metrics_json() const override {
        return invalid_metrics ? "not json" : "{}";
    }
    GenerateResult generate_impl(const GenerateRequest & req, const DaemonIO & io) override {
        auto activity = acquire_foreground_activity();
        live_slot = -1;
        current_pos = static_cast<int>(req.prompt.size());
        entered.store(true);
        while (wait_for_cancel.load() && !io.is_cancelled()) {
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        cancelled.store(io.is_cancelled());
        GenerateResult result;
        if (resource_exhausted.load()) {
            result.fail(GenerateErrorCode::ResourceExhausted, "injected capacity failure");
            return result;
        }
        if (!io.is_cancelled()) {
            io.emit(0);
            result.tokens.push_back(0);
        }
        result.succeed();
        return result;
    }
    GenerateResult restore_and_generate_impl(int slot, const GenerateRequest & req,
                                             const DaemonIO & io) override {
        assert(snapshot_used(slot));
        const int reused = live_pos;
        restores.fetch_add(1);
        auto result = generate_impl(req, io);
        result.restored_prefix_tokens = reused;
        return result;
    }
    bool snapshot_save(int) override { snapshot_copies.fetch_add(1); return false; }
    bool snapshot_save_deferred(int slot) override {
        if (!live_cache) return false;
        live_slot = slot;
        live_pos = current_pos;
        deferred_saves.fetch_add(1);
        return true;
    }
    void snapshot_free(int slot) override { if (slot == live_slot) live_slot = -1; }
    bool snapshot_used(int slot) const override { return live_cache && slot == live_slot; }
    int snapshot_cur_pos(int slot) const override { return snapshot_used(slot) ? live_pos : 0; }
    bool snapshot_adopt(int, ggml_context * ctx, ggml_backend_buffer_t buf,
                        int pos, int32_t last) override {
        adopted = OwnedSnapshot(ctx, buf, pos, last);
        return true;
    }
    bool handle_compress(const std::string &, const DaemonIO &) override { return false; }
    void free_drafter() override {}
    void shutdown() override {}
};

} // namespace luce::common::test
