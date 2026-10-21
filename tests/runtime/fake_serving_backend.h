#pragma once

#include "common/model_backend.h"
#include <atomic>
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

    void print_ready_banner() const override {}
    bool park(ParkTarget) override { return true; }
    bool unpark(ParkTarget) override { return true; }
    bool is_target_parked() const override { return false; }
    std::string serving_metrics_json() const override {
        return invalid_metrics ? "not json" : "{}";
    }
    GenerateResult generate_impl(const GenerateRequest &, const DaemonIO & io) override {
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
    GenerateResult restore_and_generate_impl(int, const GenerateRequest & req,
                                             const DaemonIO & io) override {
        return generate_impl(req, io);
    }
    bool snapshot_save(int) override { return false; }
    void snapshot_free(int) override {}
    bool snapshot_used(int) const override { return false; }
    int snapshot_cur_pos(int) const override { return 0; }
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
