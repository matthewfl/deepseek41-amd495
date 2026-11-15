#pragma once

#include "common/model_backend.h"
#include <atomic>
#include <cassert>
#include <chrono>
#include <thread>

namespace luce::common::test {

// Deliberately no weights, device or model initialization. It participates in
// the production serving and snapshot contracts using tiny host tensors.
struct ThrowingAdmissionEngine final : SeqEngine {
    int slot_count() const override { return 1; }
    int max_context() const override { return 1024; }
    AdmitResult admit(uint64_t, const std::vector<int32_t> &, const SamplerCfg &) override {
        throw std::runtime_error("injected sequence admission failure");
    }
    StepPlanLimits step_plan_limits(int) const override { return {}; }
    StepResult step(const StepPlan &) override { return {}; }
    void retire(int) override {}
    bool token_is_eos(int32_t) const override { return false; }
};

struct FakeServingBackend final : ModelBackend {
    std::atomic<bool> advertise_fast_profiles{false};
    bool supports_serving_profile(ServingProfile profile) const override {
        return profile==ServingProfile::full || (advertise_fast_profiles.load() &&
            (profile==ServingProfile::fast_1bit || profile==ServingProfile::fast_2bit));
    }
    std::atomic<bool> entered{false};
    std::atomic<int> emitted_token{0};
    std::atomic<bool> cancelled{false};
    std::atomic<bool> wait_for_cancel{false};
    std::atomic<bool> resource_exhausted{false};
    std::atomic<int> throw_execution{0};
    std::atomic<int> max_emitted_tokens{1}, emitted_tokens{0};
    std::atomic<bool> invalid_metrics{false};
    std::atomic<bool> spec_decode_ran{false};
    std::atomic<double> accept_rate{0.0};
    OwnedSnapshot adopted;
    bool live_cache = false;
    bool concurrent = false;
    ThrowingAdmissionEngine admission_engine;
    SeqEngine *concurrent_engine = nullptr;
    SeqEngine *seq_engine() override { return concurrent_engine ? concurrent_engine : concurrent ? &admission_engine : nullptr; }
    int live_slot = -1;
    int live_pos = 0;
    int current_pos = 0;
    std::atomic<int> deferred_saves{0};
    std::atomic<int> snapshot_copies{0};
    std::atomic<int> displaced_discards{0};
    void snapshot_discard_displaced(int) override {++displaced_discards;}
    std::atomic<int> restores{0};
    std::atomic<int> foreground_count{0};
    std::shared_ptr<void> acquire_foreground_activity() override {
        foreground_count.fetch_add(1);
        return std::shared_ptr<void>(this, [this](void *) { foreground_count.fetch_sub(1); });
    }
    std::atomic<bool> rollback_enabled{false}, rollback_recovery_enabled{false};
    std::atomic<int> rollback_failure{0};
    std::atomic<bool> rollback_pending{false};
    std::atomic<int> rollback_owner_runs{0};
    deepseek4::RollbackStatus request_expert_rollback(int layer, int expert, uint64_t version) override {
        if (!rollback_enabled) throw ExpertRollbackUnsupported();
        if (layer != 1 || expert != 2) throw std::invalid_argument("invalid expert");
        if (rollback_failure == 1) throw deepseek4::RollbackQueueFull();
        if (rollback_failure == 2) throw std::logic_error("registry unavailable");
        deepseek4::RollbackStatus status;
        status.layer = layer; status.expert = expert; status.expected_version = version;
        if (version != 7) { status.state = deepseek4::RollbackState::stale; return status; }
        status.operation = 3;
        rollback_pending = true;
        return status;
    }
    std::optional<deepseek4::RollbackStatus> expert_rollback_status(uint64_t operation) const override {
        if (!rollback_enabled) throw ExpertRollbackUnsupported();
        if (operation != 3) return std::nullopt;
        deepseek4::RollbackStatus status;
        status.operation = 3; status.layer = 1; status.expert = 2; status.expected_version = 7;
        status.state = rollback_owner_runs > 0 ? deepseek4::RollbackState::published : deepseek4::RollbackState::queued;
        return status;
    }
    deepseek4::ExpertRollbackInfo expert_rollback_info(int layer, int expert) const override {
        if (!rollback_enabled) throw ExpertRollbackUnsupported();
        if (layer != 1 || expert != 2) throw std::invalid_argument("invalid expert");
        deepseek4::ExpertRollbackInfo out{7, true, "current", "previous"};
        if (rollback_recovery_enabled)
            out.rollback_recovery = deepseek4::RollbackRecoveryInfo{
                std::string(64, 'f'), "", std::string(64, 'a'), true, false, 2};
        out.promotion_policy = deepseek4::ExpertPromotionInfo{
            10, 7.5, .1, 100, 12, 7, 100, 1024, .1};
        return out;
    }
    bool has_idle_maintenance() const override { return rollback_enabled; }
    bool run_idle_maintenance(const std::function<bool()> & cancelled) override {
        if (cancelled && cancelled()) return false;
        if (!rollback_pending.exchange(false)) return false;
        ++rollback_owner_runs;
        return true;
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
        const int fault = throw_execution.exchange(0);
        if (fault == 1) throw std::runtime_error("injected admission/source failure");
        if (fault == 2) throw 17;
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
        emitted_tokens.store(0);
        for (int i = 0; i < max_emitted_tokens.load() && !io.is_cancelled(); ++i) {
            const int token = emitted_token.load();
            io.emit(token);
            result.tokens.push_back(token);
            ++emitted_tokens;
            if (io.is_cancelled()) break;
        }
        result.spec_decode_ran = spec_decode_ran.load();
        result.accept_rate = accept_rate.load();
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
