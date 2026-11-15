// Executed only by the backend's serialized inference owner. Teacher IO is
// confined to initialization; persistent result IO runs on a CPU-only future.
#include "../common/pinned_owner_pool.h"
#include "../common/mandatory_workspace_cuda_provider.h"
#ifndef DS41_SEQUENCE_REGISTRY_HEADER
#define DS41_SEQUENCE_REGISTRY_HEADER "adaptive_mixed_registry.h"
#endif
#include DS41_SEQUENCE_REGISTRY_HEADER
#include "deepseek4_backend.h"
#include "expert_foreground_activity.h"
#include "ggml-cuda.h"
#include "sequence_quality_ggml_allocation.h"
#include "sequence_quality_teacher.h"
#include "sequence_quality_teacher_arena.h"
#include "sequence_runtime_identity.h"
#include <future>
#include <memory_resource>
#include <thread>
namespace luce::common {
namespace sq = luce::deepseek4::sequence_quality;
struct DeepSeek4SequenceQualityState {
  std::shared_ptr<PinnedOwnerPool> arena;
  std::shared_ptr<sq::PinnedTeacherArena> teacher_arena;
  sq::TeacherSet teacher;
  std::pmr::vector<uint8_t> journal_backup;
  sq::Monitor monitor;
  DeepSeek4Cache sandbox;
  std::vector<float> hc, embedding, logits;
  std::vector<int32_t> previous, input;
  size_t adapter_bytes = 0;
  std::string current_case, result_directory, runtime_id, reference_identity, environment_identity;
  size_t workspace_bytes = 0;
  std::shared_ptr<void> workspace_lease;
  std::shared_ptr<AdmittedPrivateWorkspace> admitted_graphs;
  bool reported_classification=false;
  std::optional<sq::Result> startup_anchor, baseline, completed;
  bool completed_rollback = false, disable_after_rollback = false;
  std::vector<sq::RowIdentity> identities;
  sq::Policy policy;
  std::future<void> persistence;
  uint64_t monitored_compact = UINT64_MAX, job_compact = 0,
           pending_quality_id = 0, rollback_id = 0;
  size_t gpu_free_before = 0, private_device_before = 0;
  ggml_cuda_scratch_stats scratch_before{};
  SequenceQualityAllocationBudget allocation_budget;
  bool disabled = false, reported_deferred = false;
  explicit DeepSeek4SequenceQualityState(std::shared_ptr<PinnedOwnerPool> p)
      : arena(std::move(p)),
        teacher_arena(sq::PinnedTeacherArena::create(arena)),
        journal_backup(teacher_arena->journal_resource()) {}
};
static const char *quality_required_env(const char *name) {
  const char *value = std::getenv(name);
  if (!value || !*value)
    throw std::runtime_error(std::string("sequence monitor requires ") + name);
  return value;
}
void DeepSeek4Backend::configure_sequence_quality() {
  const char *directory = std::getenv("LUCE_DS41_SEQUENCE_QUALITY_TEACHER_DIR");
  if (!directory || !*directory)
    return;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
  if (!w_.adaptive_runtime || moe_hybrid_ || cluster_ || cfg_.paged_attention)
    throw std::runtime_error(
        "sequence monitor currently requires monolithic serial adaptive DS4");
  auto state = std::make_shared<DeepSeek4SequenceQualityState>(
      PinnedOwnerPool::create());
  const auto source =
      quality_required_env("LUCE_DS41_SEQUENCE_QUALITY_SOURCE_ID");
  // The current official loader verifies this exact source index identity.
  if (std::string(source) !=
      "0ad87da003e8cce38b28875ab46e2b0a4ebdc8faf521efcf2cda550360474ef6")
    throw std::runtime_error(
        "sequence teacher does not match native official source identity");
  state->teacher = sq::load_teacher(
      directory, source,
      quality_required_env("LUCE_DS41_SEQUENCE_QUALITY_TEACHER_SHA256"),
      state->teacher_arena, state->teacher_arena->resource());
  state->runtime_id =
      quality_required_env("LUCE_DS41_SEQUENCE_QUALITY_RUNTIME_ID");
  state->result_directory =
      quality_required_env("LUCE_DS41_SEQUENCE_QUALITY_RESULT_DIR");
  if (w_.admitted_quality_teacher_bytes != PinnedOwnerPool::default_capacity ||
      !w_.admitted_quality_workspace_bytes)
    throw std::runtime_error(
        "sequence monitor lacks latched startup admission");
  state->workspace_bytes = w_.admitted_quality_workspace_bytes;
  if(w_.admitted_quality_inside_mandatory_bank &&
     (!mandatory_workspace_provider_||!mandatory_workspace_bound_||
      mandatory_workspace_provider_->bank()->snapshot().capacity < state->workspace_bytes))
    throw std::runtime_error("quality mandatory parent mode requires verified bound workspace bank");
  if(!w_.admitted_quality_inside_mandatory_bank) {
  auto quota = std::make_shared<OptionalWorkspaceLoans>(
      w_.adaptive_runtime->owner_metadata_pool(), state->workspace_bytes,
      16ull << 30, state->workspace_bytes,
      OptionalWorkspaceLoans::Category::AdmittedPersistentSessions);
  w_.adaptive_runtime->set_quality_workspace_loans(quota);
  }
  if (!deepseek4_prepare_shared_hc_mirrors(backend_, w_))
    throw std::runtime_error("shared model HC mirrors unavailable");
  state->journal_backup.resize(
      w_.adaptive_runtime->owner_freeze_journal_bytes());
  for (const auto &row : state->teacher.rows)
    state->identities.push_back(row.identity);
  std::filesystem::create_directories(state->result_directory);
  // Explicit strict non-regression defaults, not an absolute quality approval.
  // Descriptor scope is explicit: this is NOT a full-file model content hash
  // and cannot be used to autoapprove/replay a sidecar after restart.
  struct stat model_stat{};
  if(::stat(cfg_.model_path.c_str(),&model_stat))
    throw std::runtime_error("sequence evidence model descriptor unavailable");
  state->environment_identity=sq::runtime_environment_identity();
  nlohmann::json reference{
    {"scope","pathname-stat-and-runtime-v1-not-full-checkpoint-content"},
    {"official_source",state->teacher.source_identity},{"teacher",state->teacher.manifest_hash},
    {"loaded_build_ids",sq::loaded_build_identity()},{"environment",state->environment_identity},
    {"latched_model",{{"layers",w_.n_layer},{"embedding",w_.n_embd},{"ffn",w_.n_ff_exp},{"experts",w_.n_expert},
      {"hc_staggered",w_.hc_staggered_pre},{"rope_base",w_.rope_freq_base},{"rope_scale",w_.rope_scale_factor},
      {"rope_orig_ctx",w_.rope_orig_ctx},{"compress_rope_base",w_.compress_rope_freq_base},
      {"router_bias_sha256",ds41_official::detail::sha256(w_.router_bias_delta.data(),w_.router_bias_delta.size()*sizeof(float))},
      {"protected_experts_sha256",ds41_official::detail::sha256(w_.protected_experts.data(),w_.protected_experts.size())}}},
    {"model",{{"device",model_stat.st_dev},{"inode",model_stat.st_ino},{"bytes",model_stat.st_size},
      {"mtime_s",model_stat.st_mtim.tv_sec},{"mtime_ns",model_stat.st_mtim.tv_nsec},
      {"ctime_s",model_stat.st_ctim.tv_sec},{"ctime_ns",model_stat.st_ctim.tv_nsec}}},
    {"latched_config",{{"chunk",cfg_.chunk},{"max_ctx",cfg_.max_ctx},{"expert_top_k",cfg_.expert_top_k},
      {"prefill_mode",int(cfg_.prefill_mode)},{"fused_decode",cfg_.fused_decode},
      {"fused_verify_f16_kv",cfg_.fused_verify_f16_kv},{"paged_attention",cfg_.paged_attention},
      {"max_concurrency",cfg_.max_concurrency},{"kv_pool_tokens",cfg_.kv_pool_tokens},
      {"backend",int(cfg_.device.backend)},{"gpu",cfg_.device.gpu},{"split_mode",int(cfg_.device.split_mode)},
      {"device_max_ctx",cfg_.device.max_ctx}}}};
  auto reference_text=reference.dump();
  state->reference_identity=ds41_official::detail::sha256(reference_text.data(),reference_text.size());
  state->policy=sq::explicit_policy([](const char *key){return std::getenv(key);});
  std::fprintf(stderr,"[ds41-sequence-quality] explicit policy mean_kl=%.17g case_kl=%.17g mean_nll=%.17g; paired AND immutable startup anchor\n",
      state->policy.mean_kl_allowance,state->policy.case_kl_allowance,state->policy.mean_nll_allowance);
  sequence_quality_ = std::move(state);
  std::fprintf(stderr,
               "[ds41-sequence-quality] configured %zu reference rows in "
               "pinned16MiB; workspace loan=%zu bytes\n",
               sequence_quality_->teacher.rows.size(),
               sequence_quality_->workspace_bytes);
#else
  throw std::runtime_error("sequence monitor requires HIP");
#endif
}
bool DeepSeek4Backend::has_idle_maintenance() const {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
  if(w_.adaptive_runtime && !parked_) return true;
#endif
  return sequence_quality_ &&
         (!sequence_quality_->disabled || sequence_quality_->rollback_id);
}
void DeepSeek4Backend::cancel_sequence_quality() {
  auto state = sequence_quality_;
  if (!state)
    return;
  ScopedSequenceQualityAllocation allocation_scope(state->allocation_budget);
  try {
    // Call on the inference owner, including the HTTP worker's final cancel
    // pass.
    if (state->sandbox.ctx || state->sandbox.layer_range_cache) {
      if (!backend_)
        throw std::runtime_error("quality cache outlived backend");
      ggml_backend_synchronize(backend_);
      free_deepseek4_cache(state->sandbox);
    }
    std::vector<DeepSeek4LayerCache>().swap(state->sandbox.layers);
    std::vector<float>().swap(state->hc);
    std::vector<float>().swap(state->embedding);
    std::vector<int32_t>().swap(state->previous);
    std::vector<int32_t>().swap(state->input);
    std::vector<float>().swap(state->logits);
    if(state->adapter_bytes) {
      state->allocation_budget.refund_unowned(state->adapter_bytes);
      state->adapter_bytes=0;
    }
    std::string().swap(state->current_case);
    state->allocation_budget.graph_workspace.reset();
    state->monitor.cancel();
    state->monitor.release_after_retirement();
    if(state->admitted_graphs) {
      const auto remaining=state->admitted_graphs->snapshot();
      if(remaining.booked||remaining.non_device||remaining.poisoned)
        throw std::runtime_error("quality physical/host owners outlived private cleanup; parent retained");
    }
    state->allocation_budget.private_host_admit=nullptr;
    state->allocation_budget.private_host_owner=nullptr;
    state->admitted_graphs.reset();
    state->workspace_lease.reset();
  } catch (...) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (w_.adaptive_runtime)
      w_.adaptive_runtime->poison_inference();
#endif
    throw;
  }
}
bool DeepSeek4Backend::run_idle_maintenance(
    const std::function<bool()> &should_cancel) {
  if ((!should_cancel || !should_cancel()) && maintain_vision_residency()) return true;
  if ((!should_cancel || !should_cancel()) && shrink_idle_workspace()) return true;
  auto state = sequence_quality_;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
  auto registry = w_.adaptive_runtime;
  if (!registry || !backend_ || parked_) {
    cancel_sequence_quality();
    return false;
  }
  auto maintenance = registry->maintenance_state();
  if (should_cancel && should_cancel()) {
    cancel_sequence_quality();return false;
  }
  // Run descriptor/capacity maintenance on the HTTP inference owner even
  // when no token request arrives. Never interrupt a local evaluator or a
  // frozen/private quality transaction merely to poll the ready queue.
  if ((!state || !state->monitor.pending()) && registry->has_owner_idle_work() &&
      maintenance->evaluators.load()==0 && maintenance->foreground.load()==0) {
    luce::deepseek4::maintenance::IdleOwnerActivity guard(maintenance,[registry]{registry->wake_maintenance();});
    if(guard && maintenance->foreground.load()==1 && maintenance->evaluators.load()==0) {
      auto stream=reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend_));
      try {
        // Quiet workspace reservation retention must not retain old expert
        // readers. Retire reproducible graphs only for real roster/retirement
        // work, under the sole idle-owner lease. Canonical KV/features survive.
        if(registry->idle_graph_retirement_needed()) {
          ggml_backend_synchronize(backend_);
          deepseek4_release_paged_gathered_runtime(paged_cache_);
          deepseek4_release_runtime_graphs(w_);
        }
        registry->pump_owner_idle(stream);
      }
      catch(...) {registry->poison_inference();throw;}
    }
  }
  if (!state || (state->disabled && !state->rollback_id))return false;
  if (state->rollback_id) {
    auto foreground = acquire_foreground_activity();
    auto stream =
        reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend_));
    if (registry->rollback_global_quality(stream, state->rollback_id)) {
      state->rollback_id = 0;
      state->disabled = state->disable_after_rollback;
      registry->record_maintenance_verdict(-1, -1,
                                           "sequence_rollback_complete");
    }
    return true;
  }
  if (should_cancel && should_cancel()) {
    cancel_sequence_quality();
    return false;
  }

  const auto cancel = [&] {
    return (should_cancel && should_cancel()) ||
           state->monitor.cancelled(
               maintenance->generation.load(), maintenance->foreground.load(),
               maintenance->pressure.load(), maintenance->stopping.load(),
               registry->baseline_ready()) ||
           registry->severe_request_cancel();
  };
  if (!state->monitor.pending())
    state->allocation_budget = {};
  state->allocation_budget.limit = state->workspace_bytes;
  ScopedSequenceQualityAllocation allocation_scope(state->allocation_budget);
  std::optional<MandatoryWorkspaceCudaProvider::Scope> mandatory_scope;
  if(mandatory_workspace_provider_&&mandatory_workspace_bound_)
    mandatory_scope.emplace(*mandatory_workspace_provider_,MandatoryWorkspaceBank::Domain::Quality,state->admitted_graphs);
  const auto previous_budget_backend = sequence_quality_backend;
  sequence_quality_backend = backend_;
  struct RestoreBudgetBackend {
    ggml_backend_t old;
    ~RestoreBudgetBackend() { sequence_quality_backend = old; }
  } restore_budget_backend{previous_budget_backend};
  try {
    if (state->persistence.valid()) {
      if (state->persistence.wait_for(std::chrono::seconds(0)) !=
          std::future_status::ready)
        return false;
      state->persistence.get();
      if (state->completed) {
        const uint64_t id = state->pending_quality_id;
        if (!state->baseline) {
          // Copy before opening the publication gate; allocation failure cannot
          // leave a serving baseline without its immutable reference.
          sq::initialize_startup_anchor(state->startup_anchor,*state->completed,
              [&]{registry->mark_global_quality_baseline_ready();});
        }
        else if (!state->completed_rollback)
          registry->confirm_global_quality(id);
        if (!state->completed_rollback)
          state->baseline = std::move(*state->completed);
        else {
          if (!id)
            throw std::runtime_error("sequence rollback lacks pending id");
          state->rollback_id = id;
          auto foreground = acquire_foreground_activity();
          auto stream = reinterpret_cast<hipStream_t>(
              ggml_backend_cuda_get_stream(backend_));
          if (registry->rollback_global_quality(stream, id))
            state->rollback_id = 0;
        }
        state->completed.reset();
        state->pending_quality_id = 0;
        if (state->rollback_id)
          return true;
      }
    }
    if (!state->monitor.pending()) {
      auto stats = registry->stats();
      // Before the first freeze no inference owner may be bound yet. The
      // startup gate guarantees that no compact publication precedes baseline.
      const uint64_t pending_id =
          state->baseline ? registry->pending_global_quality().id : 0;
      if (state->baseline && !pending_id)
        return false;
      state->pending_quality_id = pending_id;
      if (state->baseline &&
          state->monitored_compact == stats.compact_published)
        return false;
      auto foreground = acquire_foreground_activity();
      if (!foreground || maintenance->foreground.load() != 1 ||
          maintenance->evaluators.load() != 0 || maintenance->pressure.load() ||
          !registry->baseline_ready() || registry->severe_request_cancel())
        return false;
      std::shared_ptr<void> admitted_phase;
      if(w_.admitted_quality_inside_mandatory_bank) {
        if(!mandatory_workspace_provider_||!mandatory_workspace_bound_)
          throw std::runtime_error("quality mandatory bank detached before phase");
        admitted_phase=MandatoryPrivatePhase::try_acquire(
          mandatory_workspace_provider_->bank(),state->workspace_bytes,state->arena);
      } else {
        auto loans = registry->quality_workspace_loans();
        auto loan = loans ? loans->try_borrow(state->workspace_bytes)
                          : OptionalWorkspaceLoans::Reservation{};
        if(loan)admitted_phase=std::move(loan.lease);
      }
      if (!admitted_phase) {
        if (!state->reported_deferred)
          std::fprintf(stderr, "[ds41-sequence-quality] deferred: no admitted "
                               "owner workspace loan\n");
        state->reported_deferred = true;
        return false;
      }
      state->reported_deferred = false;
      state->workspace_lease = std::move(admitted_phase);
      if(mandatory_workspace_provider_&&mandatory_workspace_bound_) {
        state->admitted_graphs=pinned_shared_owner<AdmittedPrivateWorkspace>(state->arena,state->workspace_lease,state->workspace_bytes,state->arena);
        state->allocation_budget.private_host_owner=state->admitted_graphs.get();
        state->allocation_budget.private_host_admit=&AdmittedPrivateWorkspace::host_accounting;
        if(!state->admitted_graphs->update_non_device_reserved(state->allocation_budget.host))
          throw std::runtime_error("private quality host admission exceeds quota");
        mandatory_scope.reset();
        mandatory_scope.emplace(*mandatory_workspace_provider_,MandatoryWorkspaceBank::Domain::Quality,state->admitted_graphs);
      }
      state->reported_classification=false;
      auto stream =
          reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend_));
      if (state->pending_quality_id) {
        if (!registry->expose_global_quality_candidate(
                stream, state->pending_quality_id)) {
          cancel_sequence_quality();
          return false;
        }
        stats = registry->stats();
      }
      auto freeze = registry->acquire_owner_freeze(
          stream, state->arena, state->journal_backup.data(),
          state->journal_backup.size());
      sq::Result identity;
      identity.precision_epoch = stats.compact_published;
      identity.teacher_hash = state->teacher.manifest_hash;
      identity.source_identity = state->teacher.source_identity;
      identity.runtime_configuration = state->runtime_id;
      if(sq::runtime_environment_identity()!=state->environment_identity)
        throw std::runtime_error("sequence evidence runtime environment changed");
      identity.reference_identity=state->reference_identity;
      identity.precision_manifest = "roster-sha256="+registry->frozen_roster_fingerprint()+
          ";canonical-scope=descriptor-only;native=verified-official-source;learned=sidecar-content-id";
      state->monitor.begin(std::move(identity), state->teacher.rows.size(),
                           sq::OwnerLease{std::move(freeze),
                                          std::move(foreground),
                                          maintenance->generation.load()});
      if (cancel()) {
        cancel_sequence_quality();
        return false;
      }
      size_t max_prefix = 0;
      for (const auto &r : state->teacher.rows)
        max_prefix = std::max(max_prefix, r.prefix.size());
      const size_t adapter_bytes =
          (max_prefix * size_t(w_.n_embd) * (size_t(w_.n_hc) + 1) +
           size_t(w_.n_vocab)) *
              sizeof(float) +
          2 * max_prefix * sizeof(int32_t);
      if (!state->allocation_budget.admit(adapter_bytes))
        throw std::runtime_error(
            "quality adapter vectors exceed admitted workspace");
      state->adapter_bytes=adapter_bytes;
      // Keep capacity stable across rows; these buffers are private to the job.
      state->hc.reserve(max_prefix * size_t(w_.n_embd) * size_t(w_.n_hc));
      state->embedding.reserve(max_prefix * size_t(w_.n_embd));
      state->previous.reserve(max_prefix);
      state->input.reserve(max_prefix);
      state->logits.reserve(size_t(w_.n_vocab));
      state->private_device_before=state->admitted_graphs?state->admitted_graphs->snapshot().device_physical:0;
      size_t total = 0;
      if (hipMemGetInfo(&state->gpu_free_before, &total) != hipSuccess)
        throw std::runtime_error("quality GPU accounting unavailable");
      if(!ggml_backend_cuda_get_scratch_stats(backend_,&state->scratch_before))
        throw std::runtime_error("quality backend scratch provenance unavailable");
      if (!create_deepseek4_cache(
              backend_, w_, std::min(256, cfg_.device.max_ctx), state->sandbox))
        throw std::runtime_error("private quality KV allocation failed");
      state->sandbox.prefill_mode = cache_.prefill_mode;
      state->job_compact = stats.compact_published;
    }
    if (cancel()) {
      cancel_sequence_quality();
      return false;
    }
    auto check_quota = [&] {
      size_t available=0,total=0;
      if(hipMemGetInfo(&available,&total)!=hipSuccess)
        throw std::runtime_error("quality GPU accounting unavailable");
      const size_t delta=state->gpu_free_before>available?state->gpu_free_before-available:0;
      ggml_cuda_scratch_stats now{};
      const bool known=ggml_backend_cuda_get_scratch_stats(backend_,&now);
      const size_t pool_growth=known&&now.physical>=state->scratch_before.physical?now.physical-state->scratch_before.physical:0;
      bool classified=false,invalid_private=false;size_t private_device=0,residual=delta;
      MandatoryWorkspaceBank::Snapshot bank{};
      if(known&&mandatory_workspace_provider_&&mandatory_workspace_bound_&&state->workspace_lease&&state->admitted_graphs) {
        bank=mandatory_workspace_provider_->bank()->snapshot();
        const auto separate=state->admitted_graphs->snapshot();
        invalid_private=separate.poisoned||separate.non_device>separate.cap||separate.booked>separate.cap-std::min(separate.non_device,separate.cap);
        const unsigned required=MandatoryWorkspaceBank::PoolPhysical|MandatoryWorkspaceBank::GraphPhysical;
        if(!bank.poisoned&&(bank.coverage&required)==required&&bank.opaque&&
           !separate.poisoned&&separate.non_device<=separate.cap&&separate.booked<=separate.cap-separate.non_device) {
          private_device=separate.device_physical>state->private_device_before?separate.device_physical-state->private_device_before:0;
          residual=delta>pool_growth?delta-pool_growth:0;
          residual=residual>private_device?residual-private_device:0;
          classified=mandatory_workspace_provider_->validate_opaque_residual(residual);
        }
      }
      const bool bank_poisoned=mandatory_workspace_provider_&&mandatory_workspace_provider_->bank()->snapshot().poisoned;
      const bool failure=invalid_private||(classified?false:delta>state->workspace_bytes)||bank_poisoned;
      if(invalid_private||bank_poisoned)registry->poison_inference();
      if(failure||(classified&&delta>state->workspace_bytes&&!state->reported_classification)) {
        const size_t next=state->monitor.next_row();
        const auto *row=next<state->teacher.rows.size()?&state->teacher.rows[next]:nullptr;
        std::fprintf(stderr,"[ds41-sequence-quality-provenance] next_row=%zu case=%s step=%zu prefix_tokens=%zu classified=%d global_free_before=%zu global_free_now=%zu global_delta=%zu pool_known=%d pool_before=%zu pool_now=%zu pool_live=%zu pool_cached=%zu pool_peak=%zu pool_new=%zu pool_freed=%zu tracked_device=%zu private_proven_device=%zu unclassified_positive=%zu bank_used=%zu bank_cap=%zu opaque_RESERVED=%zu; pool mandatory/private512 separate, coverage remains partial\n",
          next,row?row->identity.case_id.c_str():"completed",row?size_t(row->identity.step):0,row?row->prefix.size():0,int(classified),
          state->gpu_free_before,available,delta,int(known),state->scratch_before.physical,now.physical,now.in_use,now.cached,now.peak_physical,
          now.allocated>=state->scratch_before.allocated?now.allocated-state->scratch_before.allocated:0,
          now.released>=state->scratch_before.released?now.released-state->scratch_before.released:0,
          state->allocation_budget.device,private_device,residual,bank.used,bank.capacity,bank.opaque);
        state->reported_classification=classified;
      }
      if(failure)throw std::runtime_error("quality global growth lacks bounded ticketed backend/private attribution");
    };
    check_quota();
    const size_t index = state->monitor.next_row();
    const auto &row = state->teacher.rows.at(index);
    auto &input=state->input;
    if (row.identity.step == 0) {
      deepseek4_quality_prepare_seed(state->sandbox);
      reset_deepseek4_cache(state->sandbox);
      state->hc.clear();
      state->previous.clear();
      state->current_case = row.identity.case_id;
      input = row.prefix;
    } else {
      if (state->current_case != row.identity.case_id ||
          row.prefix.size() != state->previous.size() + 1 ||
          !std::equal(state->previous.begin(), state->previous.end(),
                      row.prefix.begin()))
        throw std::runtime_error(
            "quality private continuation prefix mismatch");
      input = {row.prefix.back()};
    }
    const int position = state->sandbox.cur_pos;
    if (size_t(position) + input.size() != row.prefix.size())
      throw std::runtime_error("quality private KV position mismatch");
    state->embedding.resize(input.size() * size_t(w_.n_embd));
    w_.embedder.embed(input.data(), int(input.size()), state->embedding.data());
    if (cancel()) {
      cancel_sequence_quality();
      return false;
    }
    auto &logits=state->logits;
    logits.clear();
    if (!deepseek4_step_layer_range(
            backend_, cfg_.device.gpu, w_, state->sandbox, state->hc,
            state->embedding.data(), int(input.size()), position, 0, w_.n_layer,
            &logits, input.data()))
      throw std::runtime_error("quality private target forward failed");
    if (cancel()) {
      cancel_sequence_quality();
      return false;
    }
    check_quota();
    if (logits.size() != row.logits.size() ||
        size_t(state->sandbox.cur_pos) != row.prefix.size())
      throw std::runtime_error("quality private logits/KV shape mismatch");
    // Match the normal prefill-to-decode handoff: logits are already read,
    // while persistent KV, compressor, HC and Engram state remain owned.
    if (row.identity.step == 0)
      deepseek4_release_prefill_scratch(state->sandbox, nullptr);
    state->monitor.record(state->job_compact, index,
                          sq::compare(row.logits.data(), logits.data(),
                                      logits.size(), row.token));
    state->previous = row.prefix;
    if (index + 1 < state->teacher.rows.size())
      return true;
    auto result = state->monitor.finish();
    state->monitored_compact = result.precision_epoch;
    std::optional<sq::AnchoredVerdict> verdict;
    if (state->baseline) {
      if(!state->startup_anchor)throw std::logic_error("accepted baseline lacks startup quality anchor");
      verdict = sq::assess_anchored(*state->startup_anchor,*state->baseline,
                                    result,state->identities,state->policy);
    }
    const auto path =
        std::filesystem::path(state->result_directory) /
        ("sequence-epoch-" + std::to_string(result.precision_epoch) + "-" +
         std::to_string(
             std::chrono::steady_clock::now().time_since_epoch().count()) +
         ".json");
    if (state->baseline) {
      auto before = *state->baseline;
      auto anchor = *state->startup_anchor;
      auto ids = state->identities;
      auto policy = state->policy;
      state->persistence = std::async(
          std::launch::async, [phase=state->workspace_lease,path, before = std::move(before), anchor=std::move(anchor), result,
                               ids = std::move(ids), policy] {
            sq::persist_anchored_assessment(path, anchor, before, result, ids, policy);
          });
    } else
      state->persistence = std::async(std::launch::async, [phase=state->workspace_lease,path, result] {
        sq::persist_result(path, result);
      });
    const bool rollback = verdict && verdict->rollback_requested;
    registry->record_maintenance_verdict(
        -1, -1,
        rollback ? "sequence_rollback_requested"
                 : (state->baseline ? "sequence_nonregression"
                                    : "sequence_baseline"));
    std::fprintf(stderr,
                 "[ds41-sequence-quality] epoch=%llu rows=%zu "
                 "rollback_requested=%d result=%s\n",
                 (unsigned long long)result.precision_epoch, result.rows.size(),
                 int(rollback), path.c_str());
    std::fprintf(stderr,
                 "[ds41-sequence-quality] tracked allocation peak=%zu "
                 "host_live=%zu device_live=%zu quota=%zu (backend "
                 "scratch/executables not included)\n",
                 state->allocation_budget.peak, state->allocation_budget.host,
                 state->allocation_budget.device, state->workspace_bytes);
    state->completed = std::move(result);
    state->completed_rollback = rollback;
    cancel_sequence_quality(); // Freeze ends after private graph retirement.
    // Confirmation/rollback follows only after the background result is
    // durable.
    return true;
  } catch (const std::exception &error) {
    std::fprintf(stderr,
                 "[ds41-sequence-quality] failed closed: %s; tracked host=%zu "
                 "device=%zu peak=%zu rejected=%zu limit=%zu\n",
                 error.what(), state->allocation_budget.host,
                 state->allocation_budget.device, state->allocation_budget.peak,
                 state->allocation_budget.rejected,
                 state->allocation_budget.limit);
    std::fprintf(
        stderr,
        "[ds41-sequence-quality] allocation rejection reason=%s kind=%s key=%p "
        "entries=%zu/%zu conflicting_kind=%s conflicting_capacity=%zu\n",
        state->allocation_budget.failure_name(),
        state->allocation_budget.rejected_kind,
        const_cast<void *>(state->allocation_budget.rejected_key),
        state->allocation_budget.entries_used(),
        state->allocation_budget.arenas.size(),
        state->allocation_budget.conflicting_kind,
        state->allocation_budget.conflicting_capacity);
    if (state->baseline)
      registry->mark_global_quality_baseline_ready(false);
    try {
      cancel_sequence_quality();
    } catch (...) {
      registry->poison_inference();
      state->disabled = true;
      throw;
    }
    state->disabled = true;
    state->disable_after_rollback = true;
    const uint64_t pending_id = (state->baseline || state->pending_quality_id)
                                    ? registry->pending_global_quality().id
                                    : 0;
    if (pending_id) {
      state->rollback_id = pending_id;
      auto guard = acquire_foreground_activity();
      auto stream =
          reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend_));
      if (registry->rollback_global_quality(stream, pending_id))
        state->rollback_id = 0;
    }
    registry->record_maintenance_verdict(-1, -1, "sequence_monitor_disabled");
    return false;
  }
#else
  (void)should_cancel;
  return false;
#endif
}
} // namespace luce::common
