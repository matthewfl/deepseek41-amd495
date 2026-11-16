#include "dspark_kernel_defaults.h"
#include "common/admitted_host_payload.h"
#include "common/host_heap.h"
#include "quality_forced_decode.h"
#include "adaptive_paged_policy.h"
#include "adaptive_prefill_policy.h"
#include "dspark_request_progress.h"
#include "diagnostic_workspace_plan.h"
#include "mtp_memory_admission.h"
#include "startup_execution_working_set.h"
#include "startup_workspace_plan.h"
#include "paged_workspace_admission.h"
#include "startup_physical_readmission.h"
#include "prepared_model_descriptors.h"
#include "prepared_dspark_descriptors.h"
#include "../common/mandatory_workspace_cuda_provider.h"
#include "../common/pinned_graph_metadata.h"
#include "../common/qualified_workspace_profile.h"
#include "../common/pinned_snapshot_buffer.h"
// DeepSeek4Backend implementation — AR-only decode, chunked prefill.
#include "deepseek4_roctx.h"

#include "deepseek4_backend.h"
#include "deepseek4_vocab.h"
#include "deepseek4_cluster.h"
#include "cluster/cluster_decision_hooks.h"
#include "thinking_budget.h"
#include "deepseek4_internal.h"
#include "deepseek4_prefill_plan.h"
#include "deepseek4_image_spans.h"
#include "deepseek4_image_budget.h"
#include "deepseek4_image_assembly.h"
#include "deepseek4_image_admission.h"
#include "../common/vision/image_decode.h"
#include "luce.h"
#include "deepseek4_snapshot.h"
#include "deepseek4_page_layout.h"
#include "common/dynamic_backend.h"
#include "common/io_utils.h"
#include "common/peer_access.h"
#include "common/platform_env.h"
#include "common/sampler.h"
#include "common/dspark_head.h"
#include "pflash/pflash_compress.h"
#include "common/moe_hybrid_expert_cache.h"
#include "common/moe_hybrid_routing_stats.h"

#include <optional>
#include <set>
#include <nlohmann/json.hpp>

#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
#include "common/gpu_runtime_compat.h"
#include "common/pinned_mtp_rollback.h"
#include "adaptive_mixed_registry.h"
#include "expert_foreground_activity.h"
#endif

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include "ggml-cuda.h"

#include <algorithm>
#include <charconv>
#include <system_error>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <cinttypes>
#include <fstream>
#include <atomic>
#include <condition_variable>
#include <exception>
#include <functional>
#include <mutex>
#include <limits>
#include <new>
#include <sstream>
#include <utility>

namespace luce::common {

class DeepSeek4ImagePrompt final : public ImagePromptPayload {
public:
    bool matches(const std::vector<int32_t> & tokens) const override {
        return tokens == prepared_.tokens;
    }
    vision::ImageSpanView spans() const { return {spans_.data(), spans_.size()}; }

private:
    friend class DeepSeek4Backend;
    DeepSeek4ImagePrompt(const DeepSeek4Backend * owner,
                        vision::PreparedImagePrompt prepared,
                        std::vector<EncodedImage> encoded)
        : owner_(owner), prepared_(std::move(prepared)), encoded_(std::move(encoded)) {
        for (const auto & image : prepared_.images) spans_.push_back(image.layout.span);
    }

    bool embed_chunk(const CpuEmbedder & embedder, size_t position, int count, float * output,
                     const std::function<bool()> & cancelled = {}) const {
        if (!output || count <= 0 || embedder.n_embd <= 0) return false;
        if (!wait_for_images(position, size_t(count), cancelled)) return false;
        std::vector<float> result;
        std::string error;
        const bool ok = vision::embed_image_prompt_chunk(
            prepared_, materialized_, embedder.n_vocab, size_t(embedder.n_embd),
            position, size_t(count),
            [&](const int32_t * ids, size_t n, float * rows) {
                return n <= size_t(std::numeric_limits<int>::max()) &&
                    embedder.embed(ids, int(n), rows);
            }, result, error);
        if (ok) std::copy(result.begin(), result.end(), output);
        return ok;
    }

    // Streaming encode: images arrive in prompt order. A chunk waits only for
    // the images it contains; failure or cancellation releases every waiter.
    size_t images_needed(size_t position, size_t count) const {
        size_t needed = 0;
        for (size_t i = 0; i < spans_.size(); ++i) {
            if (spans_[i].block_begin < position + count && spans_[i].block_end > position) needed = i + 1;
        }
        return needed;
    }
    // `cancelled` (polled while waiting) lets a request that ends early stop
    // waiting for images it no longer needs.
    bool wait_for_images(size_t position, size_t count,
                         const std::function<bool()> & cancelled = {}) const {
        const size_t needed = images_needed(position, count);
        std::unique_lock<std::mutex> lock(stream_mutex_);
        while (!stream_failed_ && ready_ < needed) {
            if (cancelled && cancelled()) return false;
            stream_ready_.wait_for(lock, std::chrono::milliseconds(50));
        }
        return ready_ >= needed;
    }
    // Non-blocking: every image overlapping [position, position + count) is in.
    bool images_ready(size_t position, size_t count) const {
        const size_t needed = images_needed(position, count);
        std::lock_guard<std::mutex> lock(stream_mutex_);
        return ready_ >= needed;
    }
    void wait_images_for(size_t position, size_t count, int timeout_ms) const {
        const size_t needed = images_needed(position, count);
        std::unique_lock<std::mutex> lock(stream_mutex_);
        stream_ready_.wait_for(lock, std::chrono::milliseconds(timeout_ms),
                               [&] { return stream_failed_ || ready_ >= needed; });
    }
    bool stream_failed() const {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        return stream_failed_;
    }
    // A new encode of every image; the stream settles when it ends.
    void begin_stream() const {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        materialized_.assign(prepared_.images.size(), {});
        ready_ = 0;
        stream_failed_ = false;
        cancelled_.store(false);
    }
    void publish_image(size_t index, std::vector<float> rows) const {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        materialized_[index] = std::move(rows);
        ready_ = index + 1;
        stream_ready_.notify_all();
    }
    void settle_stream(bool ok) const {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        stream_failed_ = stream_failed_ || !ok;
        stream_ready_.notify_all();
    }
    // Stops a queued or running encode at its next image. The worker owns a
    // reference to the payload, so nothing needs to wait for it.
    void cancel_stream() const { cancelled_.store(true); }
    bool stream_cancelled() const { return cancelled_.load(); }
    bool complete() const {
        std::lock_guard<std::mutex> lock(stream_mutex_);
        return !materialized_.empty() && ready_ == materialized_.size();
    }

    const DeepSeek4Backend * const owner_;
    const vision::PreparedImagePrompt prepared_;
    const std::vector<EncodedImage> encoded_;
    std::vector<vision::TokenSpan> spans_;
    mutable std::vector<std::vector<float>> materialized_;
    mutable std::mutex stream_mutex_;
    mutable std::condition_variable stream_ready_;
    mutable size_t ready_ = 0;
    mutable bool stream_failed_ = false;
    mutable std::atomic<bool> cancelled_{false};
};

static size_t ds4_device_headroom_bytes(int device);

namespace {
using Clock = std::chrono::steady_clock;

#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
// Lifecycle controls run on the same serialized execution owner as generate:
// HTTP execute_job or the sequential daemon loop. Queued foreground guards
// are not GPU users. Native owner-control transition asserts that distinction.
static uint64_t adaptive_mtp_weight_bytes(const DSparkDrafter &draft,uint64_t ceiling=8ull<<30) {
    const uint64_t payload=draft.core.buf?ggml_backend_buffer_get_size(draft.core.buf):0;
    const uint64_t heads=draft.head_buf?ggml_backend_buffer_get_size(draft.head_buf):0;
    const uint64_t owner=(std::getenv("LUCE_DS41_MTP_HOST_MAPPED") && std::strcmp(std::getenv("LUCE_DS41_MTP_HOST_MAPPED"),"1")==0)?uint64_t(::sysconf(_SC_PAGESIZE)):0;
    if(!payload || payload>ceiling || heads>ceiling-payload || owner>ceiling-payload-heads)
        throw std::runtime_error("actual draft pinned/device weights exceed admitted MTP ceiling");
    if(draft.adaptive_pinned_workspace_bytes>ceiling-payload-heads-owner)
        throw std::runtime_error("MTP pinned journal/rollback exceed admitted MTP ceiling");
    return payload+heads+owner+draft.adaptive_pinned_workspace_bytes;
}
class AdaptiveMtpControl {
    std::shared_ptr<luce::deepseek4::AdaptiveMixedRegistry> registry_;
    bool active_ = false;
public:
    explicit AdaptiveMtpControl(std::shared_ptr<luce::deepseek4::AdaptiveMixedRegistry> registry)
        : registry_(std::move(registry)) {
        if (!registry_) return;
        registry_->begin_mtp_owner_control_transition();
        active_ = true;
    }
    bool drain() const {
        if (!registry_) return true;
        const auto deadline = Clock::now()+std::chrono::seconds(10);
        do {
            if (registry_->mtp_transition_quiescent()) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        } while (Clock::now()<deadline);
        return false;
    }
    void materialized(uint64_t bytes) {if(registry_)registry_->set_mtp_materialized_bytes(bytes);}
    void finish() {if(active_){registry_->finish_mtp_reserve_transition();active_=false;}}
    ~AdaptiveMtpControl() {
        if(active_)try{finish();}catch(const std::exception &error){
            // A failed drain remains closed: never reopen admission on guess.
            std::fprintf(stderr,"[ds41-mtp] transition stays closed: %s\n",error.what());
        }
    }
};
#endif

static double elapsed_s(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
}

static uint64_t elapsed_us(Clock::time_point start, Clock::time_point end) {
    return (uint64_t)std::chrono::duration_cast<std::chrono::microseconds>(end - start).count();
}

// True only when the variable is set to "0" (a default-on switch turned off).
static bool env_flag_disabled(const char * name) {
    const char * value = std::getenv(name);
    return value && std::strcmp(value, "0") == 0;
}

static bool env_flag_enabled(const char * name) {
    const char * value = std::getenv(name);
    return value && value[0] && std::strcmp(value, "0") != 0;
}

// The expert usage profile that ranks placement: LUCE_DS4_HOTNESS_CSV, or
// else the route counts earlier runs learned into LUCE_DS4_ROUTING_STATS_OUT.
static const char * ds4_usage_profile_path() {
    const char * given = std::getenv("LUCE_DS4_HOTNESS_CSV");
    if (given && *given) return given;
    const char * learned = std::getenv("LUCE_DS4_ROUTING_STATS_OUT");
    if (learned && *learned && std::ifstream(learned).good()) return learned;
    return nullptr;
}

struct AffineMmqPrefillScope {
    bool active = false;

    explicit AffineMmqPrefillScope(bool speculative_decode) {
        // A dedicated phase-only switch matters here: setting the ordinary
        // MMQ opt-in in the server environment exposes it while DSpark's
        // persistent graphs are initialized, before this scope exists. Keep
        // the master switch absent at startup and raise it only around the
        // target prefill call.
        static const bool configured =
            env_flag_enabled("LUCE_CUDA_MMQ_FP2_AFFINE_PREFILL_ONLY");
        active = speculative_decode && configured;
        set_enabled(true);
    }

    void set_enabled(bool enabled) {
        if (!active) return;
        if (enabled) {
            set_environment_variable(
                "LUCE_CUDA_MMQ_FP2_AFFINE", "1", true);
            unset_environment_variable(
                "LUCE_CUDA_MMQ_FP2_AFFINE_RUNTIME_DISABLE");
        } else {
            unset_environment_variable("LUCE_CUDA_MMQ_FP2_AFFINE");
            set_environment_variable(
                "LUCE_CUDA_MMQ_FP2_AFFINE_RUNTIME_DISABLE", "1", true);
        }
    }

    ~AffineMmqPrefillScope() {
        if (active) {
            set_enabled(false);
        }
    }
};

struct PackedFp3DecodeScope {
    bool active = false;

    explicit PackedFp3DecodeScope(bool speculative_decode) {
        // The packed FP3 MMVQ specialization is faster for q4 verification
        // on gfx1151, but slower for the heterogeneous expert sub-batches
        // used by bulk prefill. Keep the configured kernel available to the
        // decoder while selecting the reference FP3 kernel during prefill.
        active = speculative_decode &&
            env_flag_enabled(
                "LUCE_CUDA_MMVQ_MOE_FP3_PACKED24_DECODE_ONLY") &&
            env_flag_enabled("LUCE_CUDA_MMVQ_MOE_FP3_PACKED24");
        if (active) {
            set_environment_variable(
                "LUCE_CUDA_MMVQ_MOE_FP3_PACKED24_RUNTIME_DISABLE",
                "1", true);
        }
    }

    ~PackedFp3DecodeScope() {
        if (active) {
            unset_environment_variable(
                "LUCE_CUDA_MMVQ_MOE_FP3_PACKED24_RUNTIME_DISABLE");
        }
    }
};
static bool positive_env_double(const char * name, double fallback,
                                double & out, std::string * err) {
    out = fallback;
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return true;
    char * end = nullptr;
    const double parsed = std::strtod(raw, &end);
    if (end == raw || *end != '\0' || !std::isfinite(parsed) ||
        parsed <= 0.0) {
        if (err) {
            *err = std::string(name) + " must be a finite value greater than zero";
        }
        return false;
    }
    out = parsed;
    return true;
}

static bool env_int_in_range(const char * name, int fallback,
                             int minimum, int maximum,
                             int & out, std::string * err) {
    out = fallback;
    const char * raw = std::getenv(name);
    if (!raw || !*raw) return true;

    int parsed = 0;
    const char * end = raw + std::strlen(raw);
    const auto result = std::from_chars(raw, end, parsed);
    if (result.ec != std::errc{} || result.ptr != end ||
        parsed < minimum || parsed > maximum) {
        if (err) {
            *err = std::string(name) + " must be an integer from " +
                   std::to_string(minimum) + " through " +
                   std::to_string(maximum);
        }
        return false;
    }
    out = parsed;
    return true;
}

static bool is_gfx_device(int gpu, const char * arch) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    cudaDeviceProp prop{};
    return cudaGetDeviceProperties(&prop, gpu) == cudaSuccess &&
           std::strncmp(prop.gcnArchName, arch, std::strlen(arch)) == 0;
#else
    (void) gpu;
    (void) arch;
    return false;
#endif
}

static bool configure_dspark_mmvq_defaults(int gpu, bool spec, bool paged) {
    if (env_flag_enabled("LUCE_DS4_Q6_VERIFY")) {
        std::fprintf(stderr,
                     "[deepseek4] q=6 verification is unsupported; use q=5\n");
        return false;
    }
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (!spec) {
        return true;
    }

    cudaDeviceProp prop{};
    const bool have_prop = cudaGetDeviceProperties(&prop, gpu) == cudaSuccess;
    const bool qualified_wave32 = have_prop &&
        (std::strncmp(prop.gcnArchName, "gfx1151", 7) == 0 ||
         std::strncmp(prop.gcnArchName, "gfx1201", 7) == 0);
    if (const char * failed = apply_dspark_grouped_mmid_defaults(
            spec, paged, qualified_wave32, std::getenv,
            [](const char * name, const char * value) {
                return set_environment_variable(name, value, false);
            })) {
        std::fprintf(stderr, "[deepseek4] failed to default %s for DSpark\n", failed);
        return false;
    }

    // q=5 verification is an explicit AMD-only path and needs the plain quantized
    // verifier matmuls to stay on MMVQ. The process-wide crossover applies to
    // both owners in the heterogeneous graph, so set it before inspecting the
    // target device (which is gfx1201 in the R9700 + gfx1151 launch).
    if (env_flag_enabled("LUCE_DS4_Q5_VERIFY")) {
        if (std::getenv("LUCE_MMVQ_MAX_NCOLS") == nullptr &&
            set_environment_variable("LUCE_MMVQ_MAX_NCOLS", "5", false) != 0) {
            std::fprintf(stderr,
                         "[deepseek4] failed to set LUCE_MMVQ_MAX_NCOLS=5\n");
            return false;
        }
        if (std::strcmp(std::getenv("LUCE_MMVQ_MAX_NCOLS"), "5") == 0) {
            std::fprintf(stderr,
                         "[deepseek4] AMD DSpark q=5: defaulting "
                         "LUCE_MMVQ_MAX_NCOLS=5\n");
        }

        const char * fp4_x4 = std::getenv("LUCE_CUDA_MMVQ_FP4_X4");
        if (!fp4_x4 && set_environment_variable("LUCE_CUDA_MMVQ_FP4_X4", "1", false) != 0) {
            std::fprintf(stderr,
                         "[deepseek4] failed to enable ROCmFP4 x4 MMVQ\n");
            return false;
        }
        fp4_x4 = std::getenv("LUCE_CUDA_MMVQ_FP4_X4");
        // Zero deliberately selects the generic five-column MMVQ fallback.
        if (!fp4_x4 ||
            (std::strcmp(fp4_x4, "0") != 0 &&
             std::strcmp(fp4_x4, "1") != 0)) {
            std::fprintf(stderr,
                         "[deepseek4] LUCE_CUDA_MMVQ_FP4_X4 must be 0 or 1\n");
            return false;
        }

        if (std::strcmp(fp4_x4, "1") == 0 &&
            std::getenv("LUCE_CUDA_MMVQ_FP4_Q5_X4_PLUS1") == nullptr &&
            qualified_wave32 &&
            set_environment_variable("LUCE_CUDA_MMVQ_FP4_Q5_X4_PLUS1", "1", false) == 0) {
            std::fprintf(stderr,
                         "[deepseek4] %s DSpark q5: defaulting "
                         "ROCmFP4 x4+1 MMVQ\n",
                         prop.gcnArchName);
        }
        return true;
    }

    if (std::getenv("LUCE_MMVQ_MAX_NCOLS") != nullptr) {
        return true;
    }

    if (!have_prop ||
        std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0) {
        return true;
    }

    if (set_environment_variable("LUCE_MMVQ_MAX_NCOLS", "4", false) == 0) {
        std::fprintf(stderr,
                     "[deepseek4] gfx1151 DSpark: defaulting "
                     "LUCE_MMVQ_MAX_NCOLS=4\n");
    }
#else
    (void) gpu;
    (void) paged;
#endif
    return true;
}

// Monolithic paged serving packs up to sixteen chronological prompt rows.
// The gfx1151 dense ROCmFP4 weight-reuse kernel preserves single-column
// arithmetic through that width. Keep those projections on MMVQ while
// honoring an explicit LUCE_MMVQ_MAX_NCOLS setting.
static void configure_gfx1151_paged_mmvq_default(int gpu, bool paged_attention,
                                                bool spec) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (!paged_attention || spec ||
        !is_gfx_device(gpu, "gfx1151")) {
        return;
    }
    if (std::getenv("LUCE_MMVQ_MAX_NCOLS") == nullptr &&
        set_environment_variable("LUCE_MMVQ_MAX_NCOLS", "16", false) == 0) {
        std::fprintf(stderr,
                     "[deepseek4] gfx1151 paged serving: defaulting "
                     "LUCE_MMVQ_MAX_NCOLS=16 (ROCmFP4 weight-reuse MMVQ)\n");
    }
    for (const char * name : {"LUCE_CUDA_MMVQ_FP4_X4",
                              "LUCE_CUDA_MMVQ_FP4_Q5_X4_PLUS1",
                              "LUCE_CUDA_MMVQ_MOE_FP3_PACKED24"}) {
        if (set_environment_variable(name, "1", false) != 0) {
            std::fprintf(stderr, "[deepseek4] failed to default %s=1\n", name);
        }
    }
#else
    (void) gpu;
    (void) paged_attention;
#endif
}

#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
// One gfx1151 device-profile entry: a process default installed only when
// the variable is unset. An explicit value, including 0, is an operator
// override and the per-path kill switch, so it is never overwritten.
struct Gfx1151ProfileDefault {
    const char * name;
    const char * value;
};

// Returns false only when the environment could not be updated. `changed`
// reports whether at least one default was installed, so the caller prints
// its banner once and only when the profile actually acted.
static bool apply_gfx1151_profile_defaults(
        const Gfx1151ProfileDefault * defaults, size_t count, bool & changed) {
    for (size_t i = 0; i < count; ++i) {
        const Gfx1151ProfileDefault & setting = defaults[i];
        if (std::getenv(setting.name) != nullptr) {
            continue;
        }
        if (set_environment_variable(setting.name, setting.value, false) != 0) {
            std::fprintf(stderr,
                         "[deepseek4] failed to set %s=%s\n",
                         setting.name, setting.value);
            return false;
        }
        changed = true;
    }
    return true;
}
#endif

// gfx1151 DSpark device profile. The qualified Strix Halo configuration is
// the fused whole-model verifier driven by the acceptance-and-cost adaptive
// width controller over q2..q5 (q5 is the cap, not a fixed width), plus the
// exact-path buffer and padding defaults it was measured with (8K 317/42,
// 123K 281/36 tok/s, identical output). It runs before the MMVQ crossover
// defaults, which read LUCE_DS4_Q5_VERIFY.
//
// LUCE_DS4_SPARSE_DECODE_FLASH is deliberately not part of the profile:
// it can change generated tokens and stays an explicit opt-in (64ed6f97a;
// test_failed_init_preserves_sparse_opt_in asserts init() leaves it alone).
// Returns false when a default could not be installed, so init() never
// continues with a partially applied verifier profile.
static bool configure_gfx1151_dspark_verifier_defaults(int gpu, bool spec) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (!spec ||
        !is_gfx_device(gpu, "gfx1151")) {
        return true;
    }

    constexpr Gfx1151ProfileDefault defaults[] = {
        // Fused verify is part of the qualified configuration: without it
        // the dense full-expert verify path makes q5 cost more than q4 and
        // the controller never promotes.
        {"LUCE_DS4_Q5_VERIFY", "1"},
        {"LUCE_DS4_ADAPTIVE_WIDTH", "1"},
        {"LUCE_DS4_FUSED_VERIFY", "1"},
        // A q5 verifier advances through four ratio-4 phases. Narrow
        // compressed-history buckets create short-lived graph shapes and
        // repeatedly recapture the native HIP graph. A 128-row bucket
        // reduced a 256-token 123K run from ten verifier shapes to six, while
        // the extra masked work stayed below the saved build/recapture cost
        // at both 32K and 123K.
        {"LUCE_DS4_COMP_PAD_STRIDE", "128"},
        // Compact pinned host buffers remove repeated pageable copies from
        // rollback and from the three-layer drafter context without changing
        // the target graph or accepted tokens.
        {"LUCE_DS4_PINNED_ROLLBACK", "1"},
        {"LUCE_DS4_DRAFT_CONTEXT_KV_CACHE", "1"},
        // Greedy speculative verification consumes only the winning token
        // per lane. Reducing the vocabulary logits on-device avoids copying
        // q*n_vocab floats back to the host and selects the same IDs.
        // Callers that explicitly request verifier logits still receive them.
        {"LUCE_DS4_GPU_ARGMAX_VERIFY", "1"},
    };
    bool changed = false;
    if (!apply_gfx1151_profile_defaults(
            defaults, sizeof(defaults) / sizeof(defaults[0]), changed)) {
        return false;
    }
    if (changed) {
        std::fprintf(stderr,
                     "[deepseek4] gfx1151 DSpark: defaulting fused verify with "
                     "adaptive width (q2-q5), 128-row graph padding, pinned "
                     "rollback state, and GPU argmax on\n");
    }
    return true;
#else
    (void) gpu;
    return true;
#endif
}

static ggml_mixed_mmq_policy gfx1151_mix_mmq_prefill_policy(
        int gpu, PrefillAttentionMode mode) {
    // Read explicit policy without changing the process environment. The
    // returned value is carried by this model's graph operations.
    const char * value = std::getenv("LUCE_DS4_MIX_MMQ_PREFILL");
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, gpu) == cudaSuccess) {
        return deepseek4_mix_mmq_prefill_policy(mode, prop.gcnArchName, value);
    }
#else
    (void) gpu;
    (void) mode;
#endif
    return deepseek4_mix_mmq_prefill_policy(mode, nullptr, value);
}

static bool configure_gfx1151_sparse_prefill_kernel_defaults(
        int gpu, PrefillAttentionMode mode) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (mode != PrefillAttentionMode::Sparse) {
        return true;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, gpu) != cudaSuccess ||
        std::strncmp(prop.gcnArchName, "gfx1151", 7) != 0) {
        return true;
    }

    // gfx1151 sparse-prefill kernel profile: the rocWMMA streaming and dense
    // high-ratio attention paths, the indexer m32 cache, F16 indexer queries,
    // F16 selected-KV transport, and the analytic causal window were
    // qualified together (identical output, +10% prefill from the causal
    // window alone).
    constexpr Gfx1151ProfileDefault defaults[] = {
        {"GGML_CUDA_MLA_STREAM_WMMA", "1"},
        // Qualified at1024/2048rows and four fresh128K streams; explicit0
        // retains the reference two-pass path without changing admission.
        {"GGML_CUDA_DS41_PREFILL_FUSED64", "1"},
        // Qualified exact tail publication through the complete owner family
        // and real stager. Only this HIP/gfx1151 sparse profile defaults on;
        // explicit0 retains the chronological per-row reference graph.
        {"LUCE_DS41_RAW_RING_TAIL_SPANS", "1"},
        {"GGML_CUDA_MLA_STREAM_WMMA_HEAD_GROUPS", "2"},
        {"GGML_CUDA_MLA_DENSE_WMMA", "1"},
        {"GGML_CUDA_MLA_DENSE_HIGH_RATIO", "1"},
        {"GGML_DS4_INDEXER_M32_CACHE_B", "1"},
        {"LUCE_DS4_INDEXER_F16_Q", "1"},
        {"LUCE_DS4_PREFILL_F16_KV_ALL", "1"},
        {"LUCE_DS4_DIRECT_CONTIGUOUS_CAUSAL", "1"},
    };
    bool changed = false;
    if (!apply_gfx1151_profile_defaults(
            defaults, sizeof(defaults) / sizeof(defaults[0]), changed)) {
        return false;
    }
    if (changed) {
        std::fprintf(stderr,
                     "[deepseek4] gfx1151 sparse prefill: defaulting "
                     "qualified WMMA, F16-KV, and indexer kernels on\n");
    }
#else
    (void) gpu;
    (void) mode;
#endif
    return true;
}

static void configure_gfx1201_hybrid_sub_batch_default(int gpu) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (std::getenv("LUCE_MMQ_SUB_BATCH") != nullptr) {
        return;
    }

    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, gpu) != cudaSuccess ||
        std::strncmp(prop.gcnArchName, "gfx1201", 7) != 0) {
        return;
    }

    // The generic HIP fallback is q=1 because reduced-stack MMQ is unsafe on
    // older AMD parts.  ROCmFPX MMVQ on gfx1201 is qualified through q=4;
    // using that width removes 75% of hot-owner launches while retaining the
    // stable vector kernel instead of the pathological full-batch MMQ path.
    if (set_environment_variable("LUCE_MMQ_SUB_BATCH", "4", false) == 0) {
        std::fprintf(stderr,
                     "[deepseek4] gfx1201 hybrid prefill: defaulting hot "
                     "expert sub-batch to 4\n");
    }
#else
    (void) gpu;
#endif
}

struct Ds4MoeTpConfig {
    bool requested = false;
    bool in_process = false;
    bool backend_valid = true;
    PlacementBackend secondary_backend = PlacementBackend::Auto;
    int secondary_gpu = 0;
    bool all_on_secondary = false;
    bool concentrate_secondary = false;
    bool profile_hot_on_secondary = false;
};

static Ds4MoeTpConfig ds4_moe_tp_config(int local_gpu) {
    Ds4MoeTpConfig result;
    result.requested = env_flag_enabled("LUCE_DS4_MOE_TP");
    result.in_process = result.requested &&
        env_flag_enabled("LUCE_DS4_MOE_TP_INPROC");
    result.all_on_secondary = result.requested &&
        env_flag_enabled("LUCE_DS4_MOE_TP_ALL_COLD");
    result.concentrate_secondary = result.requested &&
        env_flag_enabled("LUCE_DS4_MOE_TP_CONCENTRATE_COLD");
    result.profile_hot_on_secondary = result.in_process &&
        env_flag_enabled("LUCE_DS4_MOE_TP_PEER_HOT");

    const char * raw = std::getenv("LUCE_DS4_MOE_TP_BACKEND");
    if (!raw || !*raw) raw = std::getenv("LUCE_MOE_TP_BACKEND");
    if (!raw || !*raw) {
#if defined(LUCE_BACKEND_MIXED)
        result.secondary_backend =
            compiled_placement_backend() == PlacementBackend::Cuda
            ? PlacementBackend::Hip : PlacementBackend::Cuda;
#else
        result.secondary_backend = compiled_placement_backend();
#endif
    } else {
        result.backend_valid = parse_placement_backend(
            raw, result.secondary_backend) &&
            result.secondary_backend != PlacementBackend::Auto;
    }

    const char * gpu_raw = std::getenv("LUCE_DS4_MOE_TP_GPU");
    if (!gpu_raw || !*gpu_raw) {
        gpu_raw = std::getenv("LUCE_MOE_EXPERT_COMPUTE_IPC_GPU");
    }
    if (gpu_raw && *gpu_raw) {
        result.secondary_gpu = std::max(0, std::atoi(gpu_raw));
    } else if (result.backend_valid &&
               result.secondary_backend != compiled_placement_backend()) {
        // CUDA and HIP have independent device namespaces. The first device
        // in the peer runtime is therefore backend:0 even when the target is
        // also device zero in its own runtime.
        result.secondary_gpu = 0;
    } else {
        result.secondary_gpu = local_gpu == 0 ? 1 : 0;
    }
    return result;
}

static bool ds4_draft_backend(PlacementBackend & out) {
    const char * raw = std::getenv("LUCE_DS4_DRAFT_BACKEND");
    if (!raw || !*raw) {
        out = compiled_placement_backend();
        return true;
    }
    return parse_placement_backend(raw, out) &&
           out != PlacementBackend::Auto;
}

static double gib(uint64_t bytes) {
    return (double) bytes / 1024.0 / 1024.0 / 1024.0;
}


static double ms(uint64_t us) {
    return (double)us / 1000.0;
}

static uint64_t layer_expert_bytes(const DeepSeek4Layer & layer, int n_expert) {
    if (n_expert <= 0) return 0;
    uint64_t bytes = 0;
    if (layer.ffn_gate_exps) bytes += ggml_nbytes(layer.ffn_gate_exps) / (uint64_t) n_expert;
    if (layer.ffn_up_exps) bytes += ggml_nbytes(layer.ffn_up_exps) / (uint64_t) n_expert;
    if (layer.ffn_down_exps) bytes += ggml_nbytes(layer.ffn_down_exps) / (uint64_t) n_expert;
    return bytes;
}

static uint64_t layer_shared_expert_bytes(const DeepSeek4Layer & layer) {
    uint64_t bytes = 0;
    if (layer.ffn_gate_shexp) bytes += ggml_nbytes(layer.ffn_gate_shexp);
    if (layer.ffn_up_shexp) bytes += ggml_nbytes(layer.ffn_up_shexp);
    if (layer.ffn_down_shexp) bytes += ggml_nbytes(layer.ffn_down_shexp);
    return bytes;
}

struct Ds4ExpertMemoryInfo {
    std::vector<uint64_t> layer_expert_bytes;
    uint64_t total_expert_bytes = 0;
    uint64_t bytes_per_uniform_round = 0;
    uint64_t hot_bytes = 0;
    uint64_t cold_bytes = 0;
    int total_hot = 0;
    int total_cold = 0;
};

struct Ds4HybridBudgetInfo {
    Ds4ExpertMemoryInfo mem;
    size_t gpu_free = 0;
    size_t gpu_total = 0;
    uint64_t core_bytes = 0;
    uint64_t kv_bytes = 0;
    uint64_t warm_bytes = 256ULL * 1024 * 1024;
    uint64_t safety_bytes = 512ULL * 1024 * 1024;
    uint64_t expert_budget = 0;
    int max_hot_per_layer = 0;
};

static bool compute_ds4_expert_memory_info(const DeepSeek4Weights & w,
                                           const MoeHybridPlacement * placement,
                                           Ds4ExpertMemoryInfo & out,
                                           std::string * err) {
    out = {};
    out.layer_expert_bytes.assign((size_t) w.n_layer, 0);
    for (int il = 0; il < w.n_layer; ++il) {
        const uint64_t bytes = layer_expert_bytes(w.layers[(size_t) il], w.n_expert);
        out.layer_expert_bytes[(size_t) il] = bytes;
        out.total_expert_bytes += bytes * (uint64_t) w.n_expert;
        out.bytes_per_uniform_round += bytes;
    }
    if (out.bytes_per_uniform_round == 0) {
        if (err) *err = "expert tensor metadata missing after partial load";
        return false;
    }
    if (!placement) return true;
    if (!placement->matches(w.n_layer, w.n_expert, w.n_expert_used)) {
        if (err) *err = "placement does not match DS4 dimensions";
        return false;
    }
    out.total_hot = placement->total_hot;
    out.total_cold = w.n_layer * w.n_expert - placement->total_hot;
    for (int il = 0; il < w.n_layer; ++il) {
        const uint64_t layer_bytes = out.layer_expert_bytes[(size_t) il];
        const uint64_t hot_count = (uint64_t) placement->hot_counts[(size_t) il];
        out.hot_bytes += layer_bytes * hot_count;
        out.cold_bytes += layer_bytes * ((uint64_t) w.n_expert - hot_count);
    }
    return true;
}

static void log_ds4_expert_memory_info(const char * tag,
                                       const Ds4ExpertMemoryInfo & info,
                                       int n_layer) {
    (void) n_layer;
    std::fprintf(stderr,
                 "[deepseek4] %s expert_memory: total=%.2f GiB uniform_round=%.2f MiB hot=%d %.2f GiB cold=%d %.2f GiB\n",
                 tag,
                 gib(info.total_expert_bytes),
                 (double) info.bytes_per_uniform_round / 1024.0 / 1024.0,
                 info.total_hot,
                 gib(info.hot_bytes),
                 info.total_cold,
                 gib(info.cold_bytes));
}

static uint64_t estimate_ds4_cache_bytes(const DeepSeek4Weights & w, int max_ctx) {
    size_t total_bytes = 0;
    for (int il = 0; il < w.n_layer; ++il) {
        const DeepSeek4LayerGeometry g = deepseek4_layer_geometry(w, il);
        total_bytes += (size_t) g.raw_rows * (size_t) g.head_dim * sizeof(uint16_t);
        if (!g.has_comp) continue;
        const size_t comp_cap = (size_t) g.comp_capacity(max_ctx);
        total_bytes += comp_cap * (size_t) g.head_dim * sizeof(uint16_t);
        if (g.has_comp_state()) {
            total_bytes += (size_t) g.comp_state_rows * (size_t) g.comp_width * sizeof(float) * 2;
        }
        if (g.has_index) {
            // index_comp_kv is per-head. The full multi-head width lives
            // only in fixed-size state scratch and does not scale with context.
            total_bytes += comp_cap * (size_t) g.index_dim * sizeof(uint16_t);
            if (g.has_index_state()) {
                total_bytes += (size_t) g.index_state_rows * (size_t) g.index_state_width * sizeof(float) * 2;
            }
        }
    }

    total_bytes += (size_t) w.n_hc * (size_t) w.n_embd * sizeof(float);
    return total_bytes;
}

static void fill_prefix_hot_placement(const DeepSeek4Weights & w,
                                      int hot_per_layer,
                                      MoeHybridPlacement & out) {
    out = {};
    out.n_layer = w.n_layer;
    out.n_expert = w.n_expert;
    out.n_expert_used = w.n_expert_used;
    out.hot_counts.assign((size_t) w.n_layer, hot_per_layer);
    out.hot_expert_ids.resize((size_t) w.n_layer);
    out.total_hot = hot_per_layer * w.n_layer;
    for (int il = 0; il < w.n_layer; ++il) {
        auto & ids = out.hot_expert_ids[(size_t) il];
        ids.reserve((size_t) hot_per_layer);
        for (int ie = 0; ie < hot_per_layer; ++ie) {
            ids.push_back((int32_t) ie);
        }
    }
}

// Cross-runtime joins are much more expensive than native peer handoffs. Keep
// approximately the same expert residency as the uniform placement, but
// concentrate the cold owner into complete layers. A partial cold layer costs
// another cross-runtime join and some CUDA prefill paths require a complete
// expert stack, so retain the small remainder on the target backend.
static int fill_concentrated_cold_placement(const DeepSeek4Weights & w,
                                            int hot_per_layer,
                                            MoeHybridPlacement & out) {
    out = {};
    out.n_layer = w.n_layer;
    out.n_expert = w.n_expert;
    out.n_expert_used = w.n_expert_used;
    out.hot_counts.assign((size_t) w.n_layer, w.n_expert);
    out.hot_expert_ids.resize((size_t) w.n_layer);

    const int requested_cold =
        w.n_layer * std::max(0, w.n_expert - hot_per_layer);
    int cold_remaining = w.n_expert > 0
        ? requested_cold / w.n_expert * w.n_expert : 0;
    const int retained_local = requested_cold - cold_remaining;
    for (int il = w.n_layer - 1; il >= 0; --il) {
        const int cold = std::min(w.n_expert, cold_remaining);
        const int hot = w.n_expert - cold;
        out.hot_counts[(size_t) il] = hot;
        auto & ids = out.hot_expert_ids[(size_t) il];
        ids.reserve((size_t) hot);
        for (int ie = 0; ie < hot; ++ie) {
            ids.push_back((int32_t) ie);
        }
        out.total_hot += hot;
        cold_remaining -= cold;
    }
    return retained_local;
}

static bool fill_profiled_hot_placement(const DeepSeek4Weights & w,
                                        int hot_per_layer,
                                        const char * profile_path,
                                        bool profile_hot_on_secondary,
                                        MoeHybridPlacement & out,
                                        std::string * err) {
    MoeHybridRoutingStats stats;
    if (!MoeHybridRoutingStats::load_csv(profile_path, stats, err)) {
        return false;
    }
    if (stats.n_layer != w.n_layer || stats.n_expert != w.n_expert) {
        if (err) {
            *err = "routing profile shape does not match DeepSeek V4 target";
        }
        return false;
    }

    out = {};
    out.n_layer = w.n_layer;
    out.n_expert = w.n_expert;
    out.n_expert_used = w.n_expert_used;
    out.hot_counts.assign((size_t)w.n_layer, hot_per_layer);
    out.hot_expert_ids.resize((size_t)w.n_layer);
    out.total_hot = hot_per_layer * w.n_layer;
    for (int il = 0; il < w.n_layer; ++il) {
        auto & ids = out.hot_expert_ids[(size_t)il];
        if (!profile_hot_on_secondary) {
            std::vector<int> ranked = stats.hot_experts(il, hot_per_layer);
            ids.assign(ranked.begin(), ranked.end());
            continue;
        }

        // `hot` is the primary-backend side of MoeHybridPlacement.  On a
        // memory-rich iGPU paired with a smaller, faster dGPU, filling that
        // primary side with the most frequently routed experts starves the
        // dGPU of useful work. Reserve the peer-sized complement for the
        // hottest experts and keep every other expert on the primary. This
        // changes ownership only; route order and reduction semantics stay
        // unchanged.
        const int peer_count = w.n_expert - hot_per_layer;
        const std::vector<int> ranked_peer =
            stats.hot_experts(il, peer_count);
        std::vector<uint8_t> on_peer((size_t)w.n_expert, 0);
        for (int expert : ranked_peer) {
            if (expert >= 0 && expert < w.n_expert) {
                on_peer[(size_t)expert] = 1;
            }
        }
        ids.reserve((size_t)hot_per_layer);
        for (int expert = 0; expert < w.n_expert; ++expert) {
            if (!on_peer[(size_t)expert]) {
                ids.push_back((int32_t)expert);
            }
        }
        if ((int)ids.size() != hot_per_layer) {
            if (err) {
                *err = "routing profile did not yield a complete expert ranking";
            }
            return false;
        }
    }
    return true;
}

// Assign the same total number of resident experts as the uniform placement,
// but distribute those slots across layers to minimize the predicted owner
// critical path.  Uniform expert counts are a poor fit for heterogeneous EP:
// routing skew varies substantially by layer, while every layer joins on the
// slower of its primary/shared and secondary expert branches.
//
// The cost model intentionally uses measured bandwidth rather than advertised
// peak bandwidth.  It is only an allocation objective; actual placement still
// uses authoritative router statistics and evaluates every selected expert.
static bool compute_ds4_hybrid_budget_info(const DeepSeek4Weights & w,
                                           ggml_backend_t backend,
                                           int device,
                                           uint64_t kv_bytes,
                                           bool all_cold,
                                           bool with_vision,
                                           Ds4HybridBudgetInfo & out,
                                           std::string * err) {
    out = {};
    if (!backend || !ggml_backend_get_device(backend)) {
        if (err) *err = "target backend has no device";
        return false;
    }
    ggml_backend_dev_memory(
        ggml_backend_get_device(backend), &out.gpu_free, &out.gpu_total);
    if (out.gpu_total == 0) {
        if (err) *err = "could not query GPU memory";
        return false;
    }

    if (!compute_ds4_expert_memory_info(w, nullptr, out.mem, err)) {
        return false;
    }

    out.core_bytes = moe_hybrid_core_bytes_from_memory(
        "deepseek4", out.gpu_free, out.gpu_total);
    out.kv_bytes = kv_bytes;
    // Leave the same free-memory floor required by check_device_headroom()
    // after load, even when LUCE_EXPERT_BUDGET_MB does not cap the hot set.
    out.safety_bytes = std::max<uint64_t>(out.safety_bytes, ds4_device_headroom_bytes(device));

    // Both contiguous and paged KV caches are allocated on the primary,
    // including when every routed expert belongs to the secondary.
    const uint64_t retained_workspace = with_vision &&
        (vision::detail::hip_bias_launches(backend) || vision::detail::hip_av_launches(backend))
        ? vision::detail::hip_bias_workspace(backend) : 0;
    out.expert_budget = vision::remaining_expert_budget(
        out.gpu_total, out.core_bytes, out.kv_bytes, out.warm_bytes, out.safety_bytes,
        with_vision ? vision::SCRATCH_RESERVATION : 0, retained_workspace);
    if (out.expert_budget > out.mem.total_expert_bytes) {
        out.expert_budget = out.mem.total_expert_bytes;
    }
    if (const uint64_t cap_bytes = expert_budget_bytes_from_env();
        cap_bytes > 0 && cap_bytes < out.expert_budget) {
        out.expert_budget = cap_bytes;
    }
    // All-cold placement allocates no primary experts, so it does not need
    // room for even one hot round. The final headroom check still validates
    // the primary's actual persistent allocations.
    if (all_cold) return true;
    if (out.expert_budget == 0) {
        if (err) *err = "no VRAM budget available for DS4 experts";
        return false;
    }

    out.max_hot_per_layer = std::min(w.n_expert, (int) (out.expert_budget / out.mem.bytes_per_uniform_round));
    if (out.max_hot_per_layer <= 0) {
        if (err) *err = "expert budget is smaller than one uniform expert round";
        return false;
    }
    return true;
}

static MoeHybridConfig make_ds4_parent_worker_cfg(const DeepSeek4Weights & w) {
    MoeHybridConfig cfg;
    cfg.n_embd = w.n_embd;
    cfg.n_expert = w.n_expert;
    cfg.n_expert_used = w.n_expert_used;
    cfg.n_ff_exp = w.n_ff_exp;
    cfg.n_ff_shexp = w.n_ff_exp;
    cfg.n_layer = w.n_layer;
    cfg.first_moe_layer = 0;
    cfg.swiglu_clamp = w.swiglu_clamp_exp;
    cfg.mixed_mmq_policy = w.mixed_mmq_policy;
    cfg.materialize_cold_experts = false;
    return cfg;
}

static MoeHybridConfig make_ds4_parent_cpu_tail_cfg(const DeepSeek4Weights & w) {
    MoeHybridConfig cfg = make_ds4_parent_worker_cfg(w);
    cfg.materialize_hot_experts = false;
    cfg.materialize_cold_experts = true;
    cfg.cold_expert_backend = MoeHybridColdBackend::Cpu;
    return cfg;
}

static MoeLayerDesc make_ds4_expert_layer_desc(const DeepSeek4Layer & layer) {
    MoeLayerDesc desc;
    desc.ffn_gate_exps = layer.ffn_gate_exps;
    desc.ffn_up_exps = layer.ffn_up_exps;
    desc.ffn_down_exps = layer.ffn_down_exps;
    desc.ffn_gate_shexp = layer.ffn_gate_shexp;
    desc.ffn_up_shexp = layer.ffn_up_shexp;
    desc.ffn_down_shexp = layer.ffn_down_shexp;
    return desc;
}

}  // namespace

bool deepseek4_mix_mmq_prefill_default(
        PrefillAttentionMode mode, const char * gcn_arch) {
    if (!prefill_attention_mode_is_approximate(mode) || gcn_arch == nullptr ||
        std::strncmp(gcn_arch, "gfx1151", 7) != 0) {
        return false;
    }
    return gcn_arch[7] == '\0' || gcn_arch[7] == ':';
}

ggml_mixed_mmq_policy deepseek4_mix_mmq_prefill_policy(
        PrefillAttentionMode mode, const char * gcn_arch, const char * explicit_value) {
    if (explicit_value) {
        return std::strcmp(explicit_value, "0") == 0
            ? GGML_MIXED_MMQ_DISABLED : GGML_MIXED_MMQ_ENABLED;
    }
    return deepseek4_mix_mmq_prefill_default(mode, gcn_arch)
        ? GGML_MIXED_MMQ_ENABLED : GGML_MIXED_MMQ_DEFAULT;
}

void log_deepseek4_step_telemetry(const char * phase,
                         int tokens,
                         int steps,
                         double wall_s,
                         const DeepSeek4StepTelemetry & t) {
    const double tok_s = wall_s > 0.0 ? (double)tokens / wall_s : 0.0;
    std::fprintf(stderr,
        "[deepseek4-timing] %s tokens=%d steps=%d wall=%.3fs %.2f tok/s "
        "step=%.1fms embed=%.1fms attn_build=%.1fms attn_compute=%.1fms attn_read=%.1fms "
        "full_build=%.1fms full_set=%.1fms full_compute=%.1fms full_read=%.1fms "
        "ffn_build=%.1fms ffn_compute=%.1fms ffn_read=%.1fms "
        "route_build=%.1fms route_compute=%.1fms route_read=%.1fms route_select=%.1fms "
        "ffn=%.1fms hot=%.1fms cold=%.1fms combine=%.1fms partition=%.1fms "
        "ffn_hot_graph_build=%llu ffn_hot_graph_hit=%llu ffn_cold_graph_build=%llu ffn_cold_graph_hit=%llu "
        "hc_pre=%.1fms hc_pre_build=%.1fms hc_pre_input=%.1fms hc_pre_compute=%.1fms "
        "hc_post=%.1fms output=%.1fms sample=%.1fms emit=%.1fms "
        "engram_read=%.1fms engram_apply=%.1fms engram_wait=%.1fms full_set_ex_wait=%.1fms hot_sel=%d cold_sel=%d\n",
        phase, tokens, steps, wall_s, tok_s,
        ms(t.total_us), ms(t.embed_us), ms(t.attn_build_us), ms(t.attn_compute_us), ms(t.attn_read_us),
        ms(t.full_graph_build_us), ms(t.full_graph_set_us),
        ms(t.full_graph_compute_us), ms(t.full_graph_read_us),
        ms(t.ffn_build_us), ms(t.ffn_compute_us), ms(t.ffn_read_us),
        ms(t.route_build_us), ms(t.route_compute_us), ms(t.route_read_us), ms(t.route_select_us),
        ms(t.ffn_eval_us), ms(t.ffn_hot_us), ms(t.ffn_cold_us), ms(t.ffn_combine_us),
        ms(t.ffn_partition_us),
        (unsigned long long)t.ffn_hot_graph_builds, (unsigned long long)t.ffn_hot_graph_hits,
        (unsigned long long)t.ffn_cold_graph_builds, (unsigned long long)t.ffn_cold_graph_hits,
        ms(t.hc_pre_attn_us + t.hc_pre_ffn_us),
        ms(t.hc_pre_build_us),
        ms(t.hc_pre_input_us),
        ms(t.hc_pre_compute_us),
        ms(t.hc_post_attn_us + t.hc_post_ffn_us),
        ms(t.output_us), ms(t.sample_us), ms(t.emit_us),
        ms(t.engram_read_us), ms(t.engram_apply_us), ms(t.engram_wait_us),
        ms(t.full_graph_set_us >= t.engram_wait_us ? t.full_graph_set_us-t.engram_wait_us : 0),
        t.hot_selected, t.cold_selected);
}


DeepSeek4Backend::DeepSeek4Backend(DeepSeek4BackendConfig cfg)
    : cfg_(std::move(cfg)) {}

// ─── Expert-parallel cluster ───────────────────────────────────────────

bool DeepSeek4Backend::cluster_active() const {
    return hooks_ != nullptr && hooks_->is_cluster();
}

bool DeepSeek4Backend::cluster_worker() const {
    return cluster_active() && !hooks_->is_head();
}

uint64_t DeepSeek4Backend::cluster_placement_hash() const {
    return cluster_ ? cluster_->placement.hash() : 0;
}

uint64_t DeepSeek4Backend::cluster_resident_expert_bytes() const {
    return cluster_ ? cluster_->resident_expert_bytes : 0;
}

bool DeepSeek4Backend::cluster_ingraph_allreduce() const {
    return cluster_ && ds4_cluster_fused_graph_available(cluster_.get());
}

bool DeepSeek4Backend::set_cluster(const cluster::ClusterConfig * cfg,
                                   cluster::IClusterComm * comm) {
    if (!cfg || !cfg->enabled()) {
        if (cluster_ && !w_.layers.empty()) {
            std::fprintf(stderr,
                         "[deepseek4-cluster] set_cluster(nullptr) after the sharded model "
                         "was loaded; keeping the runtime (reload is not supported)\n");
            return false;
        }
        cluster_.reset();
        cache_.cluster_rt = nullptr;
        return true;
    }
    if (comm && (comm->size() != cfg->size || comm->rank() != cfg->rank)) {
        std::fprintf(stderr,
                     "[deepseek4-cluster] communicator %d/%d does not match config %d/%d\n",
                     comm->rank(), comm->size(), cfg->rank, cfg->size);
        return false;
    }
    if (cluster_) {
        // Second call (head/worker after RCCL is up): the placement-defining
        // fields must not change; the communicator is attached.
        const cluster::ClusterConfig & have = cluster_->cfg_storage;
        if (have.rank != cfg->rank || have.size != cfg->size ||
            have.placement_source != cfg->placement_source ||
            have.placement_file != cfg->placement_file ||
            have.replicate_hot != cfg->replicate_hot ||
            have.shared_expert != cfg->shared_expert) {
            std::fprintf(stderr,
                         "[deepseek4-cluster] set_cluster(): placement-defining config "
                         "changed after the expert shard was built; refusing\n");
            return false;
        }
        cluster_->cfg_storage = *cfg;
        cluster_->cfg = &cluster_->cfg_storage;
        if (comm) cluster_->comm = comm;
        cluster_->trace = cluster::cluster_env_trace();
        cache_.cluster_rt = cluster_.get();
        if (comm && cfg->size > 1 && !cluster_->fast) {
            // Every rank must reduce the same way or the collectives desync:
            // keep the fast path only if all ranks brought it up. Every rank
            // takes part in the agreement, even one with the switch off.
            const char * fe = std::getenv("LUCE_CLUSTER_FAST_REDUCE");
            cluster::FastReduce::Config fc;
            std::unique_ptr<cluster::FastReduce> fast;
            std::string ferr = "LUCE_CLUSTER_FAST_REDUCE is off";
            bool up = false;
            if (fe && std::atoi(fe) != 0) {
                fc.rank = cfg->rank;
                fc.size = cfg->size;
                fc.hca = cfg->ib_hca.substr(0, cfg->ib_hca.find(':'));
                fc.gid_index = cfg->gid_index > 0 ? cfg->gid_index : 1;
                fc.bootstrap_host = cfg->head_host;
                fc.bootstrap_port = cfg->head_port + 100;
                fc.max_elems = 81920;   // q=6 verify: 6 x 5120 reduce, 6 x 12288 Engram broadcast
                fc.slots = 256;         // ~6 verify steps of lookahead
                if (const char * e = std::getenv("LUCE_CLUSTER_FAST_REDUCE_ELEMS")) fc.max_elems = std::max(1024, std::atoi(e));
                if (const char * e = std::getenv("LUCE_CLUSTER_FAST_REDUCE_SLOTS")) fc.slots = std::max(8, std::atoi(e));
                fast = std::make_unique<cluster::FastReduce>();
                ferr.clear();
                up = fast->init(fc, &ferr);
            }
            std::vector<int32_t> ups;
            std::string aerr;
            if (!ds4_cluster_allgather_i32(*cluster_, backend_, up ? 1 : 0, ups, &aerr)) {
                std::fprintf(stderr, "[deepseek4-cluster] fast reduce agreement failed: %s\n", aerr.c_str());
                return false;
            }
            const bool all_up = std::all_of(ups.begin(), ups.end(), [](int32_t v) { return v != 0; });
            if (all_up) {
                cluster_->fast = std::move(fast);
                std::fprintf(stderr, "[deepseek4-cluster] rank %d fast reduce up on %s gid %d "
                             "(%d floats x %d slots), bootstrap :%d\n", cfg->rank, fc.hca.c_str(),
                             fc.gid_index, fc.max_elems, fc.slots, fc.bootstrap_port);
            } else if (fast) {
                std::fprintf(stderr, "[deepseek4-cluster] rank %d fast reduce unavailable, keeping "
                             "RCCL: %s\n", cfg->rank, up ? "a peer could not bring it up" : ferr.c_str());
            }
        }
        if (comm && (!cluster_agree_prefill_chunk() || !cluster_agree_drafter())) return false;
        return true;
    }
    if (backend_ && !w_.layers.empty()) {
        std::fprintf(stderr, "[deepseek4-cluster] set_cluster() must run before init()\n");
        return false;
    }
    cluster_ = std::make_unique<Ds4ClusterRuntime>();
    cluster_->cfg_storage = *cfg;
    cluster_->cfg = &cluster_->cfg_storage;
    cluster_->comm = comm;
    cluster_->trace = cluster::cluster_env_trace();
    return true;
}

// Drafting changes the shape of every verify step, and a split drafter
// all-reduces inside its own graph. Rank 0 decides whether a request drafts
// (no drafter there: every rank decodes AR), so every other rank must draft,
// and split, the way rank 0 does, or the collectives desync on the first
// speculative request.
bool DeepSeek4Backend::cluster_agree_drafter() {
    const int32_t mine = !spec_enabled_ || !spec_drafter_ ? 0 : spec_drafter_->split_size > 1 ? 2 : 1;
    std::vector<int32_t> all;
    std::string err;
    if (!ds4_cluster_allgather_i32(*cluster_, backend_, mine, all, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] drafter agreement failed: %s\n", err.c_str());
        return false;
    }
    static const char * const kMode[] = {"no drafter", "a whole drafter", "a split drafter"};
    const int32_t head = all.empty() ? 0 : all[0];
    for (size_t r = 1; head != 0 && r < all.size(); ++r) {
        if (all[r] == head) continue;
        std::fprintf(stderr, "[deepseek4-cluster] rank 0 has %s, rank %zu has %s: start every rank "
                     "with the same drafter and draft device\n", kMode[std::clamp<int32_t>(head, 0, 2)],
                     r, kMode[std::clamp<int32_t>(all[r], 0, 2)]);
        return false;
    }
    return true;
}

// The batched prefill chunk is fitted to each rank's free memory at load,
// and every chunk is a collective: all ranks must use the same one.
bool DeepSeek4Backend::cluster_agree_prefill_chunk() {
    std::string err;
    std::vector<int32_t> caps;
    if (!ds4_cluster_allgather_i32(*cluster_, backend_, hybrid_prefill_chunk_cap_, caps, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] prefill chunk agreement failed: %s\n", err.c_str());
        return false;
    }
    int agreed = 0;   // 0 = uncapped
    for (int32_t c : caps) {
        if (c > 0) agreed = agreed > 0 ? std::min(agreed, (int) c) : (int) c;
    }
    std::vector<int32_t> long_chunks;
    if (!ds4_cluster_allgather_i32(*cluster_, backend_, hybrid_long_context_chunk_, long_chunks, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] prefill chunk agreement failed: %s\n", err.c_str());
        return false;
    }
    int long_chunk = hybrid_long_context_chunk_;
    for (int32_t c : long_chunks) long_chunk = std::min(long_chunk, (int) c);
    if (agreed != hybrid_prefill_chunk_cap_ || long_chunk != hybrid_long_context_chunk_) {
        std::fprintf(stderr, "[deepseek4-cluster] rank %d prefill chunk cap %d -> %d, long-context "
                     "chunk %d -> %d (agreed across ranks)\n", cluster_->rank(),
                     hybrid_prefill_chunk_cap_, agreed, hybrid_long_context_chunk_, long_chunk);
    }
    // Every prefill chunk reads all of a rank's experts once, so the smallest
    // rank's chunk sets the whole cluster's prompt speed: name it.
    for (size_t r = 0; agreed > 0 && cluster_->rank() == 0 && r < caps.size(); ++r) {
        if (caps[r] == agreed && agreed < kDs4ClusterPipelineMinBand) {
            std::fprintf(stderr, "[deepseek4-cluster] rank %zu holds every prefill chunk to %d rows; a "
                         "smaller LUCE_EXPERT_BUDGET_MB on that rank leaves room for longer chunks\n",
                         r, agreed);
            break;
        }
    }
    hybrid_prefill_chunk_cap_ = agreed;
    hybrid_long_context_chunk_ = long_chunk;
    // The drafter swap's long-prompt chunk is agreed the same way. Every rank
    // swaps for the same requests (the decision depends on the prompt alone),
    // so the band sizes stay collective. A rank without the swap reports its
    // ordinary cap, which keeps the agreed chunk within its memory.
    const int32_t without = draft_swap_.host ? draft_swap_.cap_without : agreed;
    std::vector<int32_t> withouts;
    if (!ds4_cluster_allgather_i32(*cluster_, backend_, without, withouts, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] prefill chunk agreement failed: %s\n", err.c_str());
        return false;
    }
    int agreed_without = 0;   // 0 = uncapped
    bool all_swap = true;
    for (int32_t c : withouts) {
        if (c > 0) agreed_without = agreed_without > 0 ? std::min(agreed_without, (int) c) : (int) c;
    }
    std::vector<int32_t> swaps;
    if (!ds4_cluster_allgather_i32(*cluster_, backend_, draft_swap_.host ? 1 : 0, swaps, &err)) {
        std::fprintf(stderr, "[deepseek4-cluster] prefill chunk agreement failed: %s\n", err.c_str());
        return false;
    }
    for (int32_t v : swaps) all_swap = all_swap && v != 0;
    if (draft_swap_.host) {
        if (!all_swap) {
            // One rank cannot swap: none does, or the bands would differ.
            draft_swap_release();
            std::fprintf(stderr, "[deepseek4-cluster] rank %d draft swap off (not every rank "
                         "can swap)\n", cluster_->rank());
        } else {
            draft_swap_.cap_with = agreed;
            draft_swap_.cap_without = agreed_without;
            std::fprintf(stderr, "[deepseek4-cluster] rank %d draft swap: prefill chunk cap %d with "
                         "the drafter, %d with it swapped out (agreed across ranks)\n",
                         cluster_->rank(), agreed, agreed_without);
        }
    }
    return true;
}

bool DeepSeek4Backend::vision_owners_live() const noexcept {
    return bool(vision_) || vision_load_inflight_ || vision_resident_bytes_.load()!=0;
}
void DeepSeek4Backend::populate_vision_workspace_profile(QualifiedWorkspaceProfileInput &input) const {
    input.vision_owners_live=vision_owners_live();
    input.admitted_vision_workspace=w_.admitted_vision_workspace_bytes;
}
void DeepSeek4Backend::update_workspace_qualification(MandatoryWorkspaceBank &bank,
        const QualifiedWorkspaceProfile &profile) const {
    constexpr uint32_t scoped=MandatoryWorkspaceBank::ReceiptLoans|MandatoryWorkspaceBank::OpaquePlatform;
    const auto previous=bank.snapshot().coverage;
    const auto next=(previous&~scoped)|(previous&profile.coverage&scoped);
    if(previous!=next)
        std::fprintf(stderr,"[ds41-workspace-coverage] previous=%u next=%u qualified=%u reason=%s "
            "vision_live=%d vision_loading=%d vision_resident=%llu vision_allowance=%llu\n",
            previous,next,profile.coverage,profile.reason,int(vision_owners_live()),int(vision_load_inflight_),
            (unsigned long long)vision_resident_bytes_.load(),
            (unsigned long long)w_.admitted_vision_workspace_bytes);
    bank.set_coverage(next);
}

QualifiedWorkspaceProfile DeepSeek4Backend::qualified_workspace_profile()const {
    static_assert(MandatoryWorkspaceBank::ReceiptLoans==16u&&MandatoryWorkspaceBank::OpaquePlatform==32u,"profile coverage ABI");
    if(!mandatory_workspace_provider_||!w_.adaptive_runtime)return {};
    QualifiedWorkspaceProfileInput input;
    input.native_hip_bound=mandatory_workspace_bound_&&backend_&&mandatory_profile_gfx1151_;
    input.adaptive_ds41=w_.engram_runtime&&w_.engram_runtime->present()&&w_.shared_index_topk&&
        w_.n_layer==40&&w_.n_embd==5120&&w_.n_hc==4&&w_.head_dim==512&&w_.n_expert==384&&w_.n_vocab==129280;
    input.monolithic_local=!moe_hybrid_&&!expert_backend_&&!cluster_&&!cfg_.cluster.enabled()&&
        (cfg_.mmproj_path.empty() || lazy_vision_) && !vision_backend_ &&
        (cfg_.mmproj_gpu < 0 || cfg_.mmproj_gpu == cfg_.device.gpu);
    populate_vision_workspace_profile(input);
    input.mtp_requested=spec_requested_;
    input.admitted_paged_mtp_workspace=cfg_.paged_attention ? w_.admitted_paged_mtp_workspace : 0;
    input.mtp_live=spec_enabled_||bool(spec_drafter_)||spec_backend_||spec_drafter_parked_||draft_swap_.host;
    input.pflash_live=pflash_drafter_loaded_;
    if(auto loans=w_.adaptive_runtime->optional_workspace_loans())input.optional_released_workspace=loans->requires_workspace_drain();
    if(auto loans=w_.adaptive_runtime->quality_workspace_loans())input.optional_released_workspace|=loans->requires_workspace_drain();
    if(auto loans=w_.adaptive_runtime->mtp_decode_workspace_loans())input.mtp_workspace_booked=loans->outstanding_bytes();
    input.opaque_reserved=mandatory_workspace_provider_->ordinary_opaque_bytes();
    return qualify_workspace_profile(input);
}
uint32_t DeepSeek4Backend::qualified_workspace_profile_bits() const {
    return qualified_workspace_profile().coverage;
}

std::shared_ptr<MandatoryWorkspaceBank> DeepSeek4Backend::mandatory_workspace_bank() const {
    if(!mandatory_workspace_provider_)return {};
    auto bank=mandatory_workspace_provider_->bank();
    // Scoped bits can only be removed here; the executor must explicitly
    // re-audit a profile before restoring them. Log the first failed reason.
    update_workspace_qualification(*bank,qualified_workspace_profile());
    return bank;
}

// Main immutable weights, routing and Engram metadata now have physical owners.
// Select execution topology before creating the bank, KV, or kernel budget, so
// a lower working set preserves baseline coverage without granting fake credit
// for opaque reservations or reducing the host/cgroup guard.
bool DeepSeek4Backend::readmit_materialized_workspace() {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (!w_.adaptive_runtime || !w_.admitted_execution_floor)
        return true;
    try {
        if (mandatory_workspace_provider_ || mandatory_workspace_bound_ ||
            w_.admitted_execution_floor > w_.admitted_workspace_capacity)
            throw std::logic_error("physical re-admission requires an unbound workspace");
        const uint64_t fixed_workspace =
            w_.admitted_workspace_capacity - w_.admitted_execution_floor;
        const uint64_t future = luce::deepseek4::workspace_add(
            w_.adaptive_runtime->future_mtp_reserve_bytes(),
            w_.admitted_future_nonworkspace_bytes);
        const char *catalog = std::getenv("LUCE_DS41_CHECKPOINT_CATALOG");
        const char *legacy_draft = std::getenv("LUCE_DS4_DRAFT");
        const std::string draft_path = !cfg_.draft_path.empty() ? cfg_.draft_path
            : (spec_requested_ && legacy_draft ? legacy_draft : "");
        if (!catalog || !*catalog)
            throw std::logic_error("derived workspace lost authenticated startup sources");
        const int previous_rows = w_.admitted_prefill_max_rows;
        StartupExecutionTiers tiers;
        {
            std::unique_ptr<PreparedDSparkDescriptors> draft;
            if(!draft_path.empty())draft=PreparedDSparkDescriptors::load(draft_path,catalog,PlacementBackend::Hip);
            PreparedModelDescriptorRequest request;
            request.images = !cfg_.mmproj_path.empty();
            request.slots = cfg_.max_concurrency;
            request.max_context = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
            if (!plan_deepseek4_paged_pool_blocks(request.max_context, request.slots,
                    cfg_.kv_pool_tokens > 0 ? uint64_t(cfg_.kv_pool_tokens) : 0,
                    request.physical_blocks))
                throw std::runtime_error("physical re-admission paged geometry invalid");
            request.backend_capabilities = luce::deepseek4::graph_backend_capabilities(
                ggml_backend_name(backend_));
            if(draft)request.capture_layers = draft->drafter().capture_layer_ids;
            auto target = PreparedModelDescriptors::load(cfg_.model_path, catalog, request);
            if(!draft) {
                const auto buft = ggml_backend_get_default_buffer_type(backend_);
                const auto execution = w_.admitted_prefill_cohort_members
                    ? size_startup_prefill_cohort_working_set(*target, buft, w_.admitted_prefill_cohort_member_rows).execution
                    : size_startup_ar_execution_working_set(*target, buft, cfg_.chunk);
                if(!execution.complete||w_.admitted_cohort_rows||
                    execution.maximum_prefill_rows!=previous_rows ||
                    execution.prefill_cohort_members != w_.admitted_prefill_cohort_members ||
                    execution.prefill_cohort_history != w_.admitted_prefill_cohort_history ||
                    execution.prefill_cohort_member_rows != w_.admitted_prefill_cohort_member_rows ||
                    execution.prefill_cohort_phase_arena_bytes != w_.admitted_prefill_cohort_phase_arena_bytes ||
                    execution.prefill_cohort_packed_arena_bytes != w_.admitted_prefill_cohort_packed_arena_bytes)
                    throw std::runtime_error("physical AR re-admission proof mismatch: "+execution.reason);
                tiers.fill(execution);
            } else if(w_.admitted_cohort_rows) {
                const auto execution=size_startup_cohort_execution_working_set(*target,*draft,
                    ggml_backend_get_default_buffer_type(backend_));
                if(!execution.complete || execution.cohort_rows!=w_.admitted_cohort_rows ||
                    (execution.phase_exclusive_saved>0)!=w_.admitted_cohort_phase_handoff ||
                    execution.cohort_hilo_allocation_complete!=w_.admitted_cohort_mxfp8_hilo_allocation ||
                    execution.cohort_min_context!=w_.admitted_cohort_min_context ||
                    execution.cohort_max_context!=w_.admitted_cohort_context)
                    throw std::runtime_error("physical cohort re-admission proof mismatch: "+execution.reason);
                tiers.fill(execution);
            } else {
                if(vision_owners_live())
                    throw std::logic_error("text startup tiers require an absent image encoder");
                tiers = size_startup_execution_tiers(*target, *draft,
                    ggml_backend_get_default_buffer_type(backend_), w_.admitted_history_ceiling, cfg_.chunk, false);
            }
        }
        // All sizing descriptors and arenas are gone before authorization.
        // A fresh sample may permit growth or require a smaller physical owner.
        release_unused_host_heap();
        const auto sample = LinuxPressureProbe{}.sample();
        const auto available = std::min(sample.available, sample.cgroup_headroom);
        std::array<uint64_t, 3> floors;
        for (size_t i = 0; i < floors.size(); ++i)
            floors[i] = luce::deepseek4::workspace_add(tiers[i].execution_floor,
                w_.admitted_quality_inside_mandatory_bank ? w_.admitted_quality_workspace_bytes : 0);
        // Pressure may have retired baseline owners during metadata sizing.
        // Their released physical bytes cannot authorize execution growth.
        // This readiness snapshot qualifies this decision, not future coverage.
        const bool baseline_ready = w_.adaptive_runtime->baseline_ready();
        const auto selected = luce::deepseek4::select_startup_execution_tier(
            available, fixed_workspace, floors, future, uint64_t(8) << 30, baseline_ready);
        const auto &execution = tiers[selected];
        const auto floor = floors[selected];
        const bool preserve_baseline = baseline_ready && luce::deepseek4::startup_physical_workspace_fits(
            available, fixed_workspace, floor, future, uint64_t(8) << 30);
        if(!preserve_baseline) {
            std::fprintf(stderr,"[ds41-physical-readmission] denied available=%llu host_available=%llu "
                "cgroup_headroom=%llu fixed=%llu floor=%llu future_mtp=%llu future_nonworkspace=%llu "
                "future_total=%llu guard=8589934592 baseline_ready=%d rows=%d\n",
                (unsigned long long)available,(unsigned long long)sample.available,
                (unsigned long long)sample.cgroup_headroom,(unsigned long long)fixed_workspace,
                (unsigned long long)floor,(unsigned long long)w_.adaptive_runtime->future_mtp_reserve_bytes(),
                (unsigned long long)w_.admitted_future_nonworkspace_bytes,(unsigned long long)future,
                int(baseline_ready),execution.maximum_prefill_rows);
            throw std::runtime_error("physical execution owners do not fit with the full resident baseline and host guard");
        }
        const auto capacity = luce::deepseek4::workspace_add(fixed_workspace, floor);
        std::fprintf(stderr, "[ds41-physical-readmission] available=%llu previous_rows=%d "
            "rows=%d previous_capacity=%llu capacity=%llu future_nonworkspace=%llu "
            "host_guard=8589934592 full_baseline_fit_at_decision=%d\n",
            (unsigned long long)available, previous_rows, execution.maximum_prefill_rows,
            (unsigned long long)w_.admitted_workspace_capacity,
            (unsigned long long)capacity, (unsigned long long)future, int(preserve_baseline));
        w_.admitted_execution_floor = floor;
        w_.admitted_history_ceiling = execution.history_ceiling;
        w_.admitted_cohort_phase_handoff = execution.phase_exclusive_saved > 0;
        w_.admitted_workspace_capacity = capacity;
        w_.admitted_kernel_pool_bytes = execution.kernel_pool_bytes;
        w_.admitted_vision_workspace_bytes = execution.vision_workspace_bytes;
        if (execution.vision_workspace_bytes)
            std::fprintf(stderr,"[ds41-vision-workspace] physical_readmission_bank_bytes=%llu external_future_bytes=0\n",
                (unsigned long long)execution.vision_workspace_bytes);
        w_.admitted_prefill_max_rows = execution.maximum_prefill_rows;
        w_.admitted_prefill_image_topologies=execution.image_prefill_topologies;
        w_.admitted_prefill_cohort_members = execution.prefill_cohort_members;
        w_.admitted_prefill_cohort_history = execution.prefill_cohort_history;
        w_.admitted_prefill_cohort_member_rows = execution.prefill_cohort_member_rows;
                w_.admitted_prefill_cohort_phase_arena_bytes = execution.prefill_cohort_phase_arena_bytes;
                w_.admitted_prefill_cohort_packed_arena_bytes = execution.prefill_cohort_packed_arena_bytes;
        return true;
    } catch (const std::exception &error) {
        std::fprintf(stderr, "[ds41-physical-readmission] failed closed: %s\n", error.what());
        return false;
    }
#else
    return true;
#endif
}

DeepSeek4Backend::OperatingWorkspaceProfile DeepSeek4Backend::size_operating_workspace(
        uint32_t history, int rows, StartupExecutionSizingCache *sizing, bool images) {
    for (const auto &profile : operating_profiles_)
        if (profile.history == history && profile.rows == rows &&
            profile.execution.image_prefill_topologies==images) return profile;
    const char *catalog = std::getenv("LUCE_DS41_CHECKPOINT_CATALOG");
    if (!catalog || !*catalog || cfg_.draft_path.empty())
        throw std::logic_error("operating workspace lost its authenticated target/draft sources");
    std::unique_ptr<PreparedDSparkDescriptors> draft;
    std::unique_ptr<PreparedModelDescriptors> target;
    if (!sizing) {
        draft = PreparedDSparkDescriptors::load(cfg_.draft_path, catalog, PlacementBackend::Hip);
        PreparedModelDescriptorRequest request;
        request.images = !cfg_.mmproj_path.empty();
        request.slots = cfg_.max_concurrency;
        request.max_context = uint32_t(cfg_.max_ctx);
        request.capture_layers = draft->drafter().capture_layer_ids;
        request.backend_capabilities = luce::deepseek4::graph_backend_capabilities(ggml_backend_name(backend_));
        if (!plan_deepseek4_paged_pool_blocks(request.max_context, request.slots,
                cfg_.kv_pool_tokens > 0 ? uint64_t(cfg_.kv_pool_tokens) : 0, request.physical_blocks))
            throw std::logic_error("invalid operating workspace paged geometry");
        target = PreparedModelDescriptors::load(cfg_.model_path, catalog, request);
    }
    auto execution = size_startup_execution_working_set(
        sizing ? sizing->target : *target, sizing ? sizing->draft : *draft,
        ggml_backend_get_default_buffer_type(backend_), rows, false, history, sizing, images);
    if (!execution.complete) throw std::runtime_error("operating workspace sizing: " + execution.reason);
    if (!workspace_fixed_bytes_)
        workspace_fixed_bytes_ = w_.admitted_workspace_capacity - w_.admitted_execution_floor;
    const uint64_t fixed = workspace_fixed_bytes_;
    const uint64_t extra_quality = w_.admitted_quality_inside_mandatory_bank
        ? w_.admitted_quality_workspace_bytes : 0;
    OperatingWorkspaceProfile profile{history, rows, execution,
        luce::deepseek4::workspace_add(fixed,
            luce::deepseek4::workspace_add(execution.execution_floor, extra_quality))};
    operating_profiles_.push_back(profile);
    release_unused_host_heap();
    return profile;
}

DeepSeek4Backend::OperatingWorkspaceProfile DeepSeek4Backend::workspace_profile_for_phase(
        OperatingWorkspaceProfile profile,bool images,bool retain_kernel_pool) const {
    if(images && !profile.execution.image_prefill_topologies)
        throw std::logic_error("image execution requires an image-phase workspace proof");
    // A dormant encoder owns no bank tickets. Its next image must explicitly
    // readmit the complete encoder profile before any allocation can occur.
    if(!images && !vision_owners_live() && profile.execution.vision_workspace_bytes) {
        const auto bytes=profile.execution.vision_workspace_bytes;
        if(bytes>profile.capacity || bytes>profile.execution.execution_floor)
            throw std::logic_error("invalid phase vision workspace proof");
        profile.capacity-=bytes;
        profile.execution.execution_floor-=bytes;
        profile.execution.vision_workspace_bytes=0;
    }
    const auto required=profile.execution.kernel_pool_bytes;
    const auto effective=retain_kernel_pool?std::max(required,w_.admitted_kernel_pool_bytes):required;
    profile.execution.execution_floor=luce::deepseek4::execution_floor_with_kernel_pool(
        profile.execution.execution_floor,required,effective);
    profile.execution.kernel_pool_bytes=effective;
    profile.capacity=luce::deepseek4::workspace_add(workspace_fixed_bytes_,
        luce::deepseek4::workspace_add(profile.execution.execution_floor,
            w_.admitted_quality_inside_mandatory_bank?w_.admitted_quality_workspace_bytes:0));
    return profile;
}

// Mutable only on the single serialized metadata worker. Descriptors are
// payload-free and never borrow live weights, graph caches, streams or tickets.
struct DeepSeek4Backend::IntervalWorkspaceSizingContext {
    const uint32_t physical_blocks;
    const std::string model,draft_path,catalog;
    PreparedModelDescriptorRequest descriptor;
    ggml_backend_buffer_type_t buft;
    std::unique_ptr<PreparedDSparkDescriptors> draft;
    std::unique_ptr<PreparedModelDescriptors> target;
    std::unique_ptr<StartupExecutionSizingCache> cache;
    IntervalWorkspaceSizingContext(std::string m,std::string d,std::string c,
            PreparedModelDescriptorRequest request,ggml_backend_buffer_type_t b)
        :physical_blocks(request.physical_blocks),model(std::move(m)),draft_path(std::move(d)),catalog(std::move(c)),
         descriptor(std::move(request)),buft(b){}
    void prepare() {
        if(!draft)draft=PreparedDSparkDescriptors::load(draft_path,catalog,PlacementBackend::Hip);
        if(!target) {
            descriptor.capture_layers=draft->drafter().capture_layer_ids;
            target=PreparedModelDescriptors::load(model,catalog,descriptor);
        }
        if(!cache)cache=std::make_unique<StartupExecutionSizingCache>(StartupExecutionSizingCache{*target,*draft,buft,{}, {}});
    }
};

bool DeepSeek4Backend::poll_interval_workspace() {
    if(!interval_workspace_job_.valid())return true;
    if(interval_workspace_job_.wait_for(std::chrono::seconds(0))!=std::future_status::ready)return false;
    auto profile=interval_workspace_job_.get();
    if(profile) {
        // Bounded immutable sidecar; never append exact receipts to broad
        // operating_profiles_ or give them global history/row authority.
        constexpr size_t cache_limit=16;
        if(interval_workspace_profiles_.size()>=cache_limit)interval_workspace_profiles_.erase(interval_workspace_profiles_.begin());
        interval_workspace_profiles_.push_back(std::move(profile));
    }
    return true;
}

void DeepSeek4Backend::request_interval_workspace(const luce::deepseek4::PrefillIntervalKey &key) {
    if(!poll_interval_workspace())return;
    if(std::any_of(interval_workspace_profiles_.begin(),interval_workspace_profiles_.end(),
        [&](const auto &p){return p->key==key;}))return;
    const auto model=cfg_.model_path,draft_path=cfg_.draft_path;
    const char *env=std::getenv("LUCE_DS41_CHECKPOINT_CATALOG");const std::string catalog=env?env:"";
    PreparedModelDescriptorRequest descriptor;
    descriptor.images=!cfg_.mmproj_path.empty();descriptor.slots=key.slots;
    descriptor.max_context=uint32_t(cfg_.max_ctx);descriptor.physical_blocks=key.physical_blocks;
    descriptor.backend_capabilities=luce::deepseek4::graph_backend_capabilities(ggml_backend_name(backend_));
    const auto buft=ggml_backend_get_default_buffer_type(backend_);
    if(!interval_workspace_sizing_ || interval_workspace_sizing_->physical_blocks!=key.physical_blocks ||
            interval_workspace_sizing_->catalog!=catalog)
        interval_workspace_sizing_=std::make_shared<IntervalWorkspaceSizingContext>(model,draft_path,catalog,descriptor,buft);
    auto sizing=interval_workspace_sizing_;
    interval_workspace_job_=std::async(std::launch::async,[key,sizing]() {
        const auto started=std::chrono::steady_clock::now();
        auto profile=std::make_shared<IntervalWorkspaceProfile>();profile->key=key;
        try {
            sizing->prepare();
            DeepSeek4PrefillOwnerRequest interval;
            interval.max_context=int(sizing->descriptor.max_context);interval.prefix_tokens=int(key.end);
            interval.true_prompt_tokens=int(key.prompt_tokens);
            interval.dependency_tokens=int(key.dependency_tokens);
            interval.first_token=int(key.start);interval.end_token=int(key.end);
            interval.maximum_chunk_rows=int(key.rows);interval.history_ceiling=int(key.end+1);
            interval.bounded_cache=true;interval.images=false;interval.include_image_topologies=false;
            interval.checkpoint=int(key.checkpoint);interval.decoders_present=key.decoders_present;
            interval.allocator_max_chunk_bytes=size_t(key.allocator_policy);interval.retain_diagnostics=true;
            auto receipt=std::make_shared<DeepSeek4PrefillOwnerPlan>();
            const auto verifier_key=std::make_pair(key.execution_history,false);
            if(sizing->cache->verifiers.size()>=16 && !sizing->cache->verifiers.count(verifier_key))
                sizing->cache->verifiers.erase(sizing->cache->verifiers.begin());
            profile->execution=size_startup_execution_working_set(*sizing->target,*sizing->draft,sizing->buft,int(key.rows),false,
                key.execution_history,sizing->cache.get(),false,&interval,receipt.get());
            if(profile->execution.complete)profile->receipt=std::move(receipt);
        }catch(const std::exception &error){profile->execution.complete=false;profile->execution.reason=error.what();}
        const double planning_ms=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
        std::fprintf(stderr,"[ds41-interval-proof] first=%u end=%u prompt=%u history=%u rows=%u complete=%d floor=%llu planning_ms=%.3f reason=%s\n",
            key.start,key.end,key.prompt_tokens,key.execution_history,key.rows,int(profile->execution.complete),
            (unsigned long long)profile->execution.execution_floor,planning_ms,profile->execution.reason.c_str());
        return std::shared_ptr<const IntervalWorkspaceProfile>(std::move(profile));
    });
}

std::shared_ptr<const DeepSeek4PrefillOwnerPlan> DeepSeek4Backend::prefill_interval_receipt(
        luce::deepseek4::PrefillIntervalOwner owner,const luce::deepseek4::PrefillIntervalKey &key) {
    if(!interval_workspace_permit_.matches(owner,key)||!interval_workspace_selected_)return {};
    const auto bank=mandatory_workspace_bank();
    if(!bank||bank!=interval_workspace_bank_.lock())return {};
    const auto state=bank->snapshot();
    if(state.capacity<interval_workspace_permit_.capacity()||state.stager_generation||state.pending||state.prepaid||
            state.coverage!=MandatoryWorkspaceBank::Required||!state.opaque||state.paused||state.stopped||state.poisoned||
            interval_workspace_selected_->execution.kernel_pool_bytes>w_.admitted_kernel_pool_bytes)return {};
    // One-shot metadata handoff; the stager must acquire its real bank ticket.
    auto receipt=interval_workspace_selected_->receipt;interval_workspace_permit_.reset();return receipt;
}

WorkspaceReadiness DeepSeek4Backend::service_prefill_interval() {
    if(!interval_workspace_active_)return WorkspaceReadiness::ready;
    auto registry=w_.adaptive_runtime;
    if(!registry||!registry->mtp_transition_quiescent())return WorkspaceReadiness::owner_draining;
    const auto bank=mandatory_workspace_bank();
    const auto &profile=*interval_workspace_selected_;
    if(profile.execution.kernel_pool_bytes>w_.admitted_kernel_pool_bytes) {
        registry->finish_optional_owner_control_transition();interval_workspace_active_=false;
        interval_workspace_permit_.reset();return WorkspaceReadiness::profile_exhausted;
    }
    const auto quality=w_.admitted_quality_inside_mandatory_bank?w_.admitted_quality_workspace_bytes:0;
    auto floor=luce::deepseek4::workspace_add(profile.execution.execution_floor,quality);
    floor=luce::deepseek4::workspace_add(floor,vision_owners_live()?DS41_VISION_WORKSPACE_BYTES:0);
    floor=luce::deepseek4::workspace_add(floor,w_.admitted_kernel_pool_bytes-profile.execution.kernel_pool_bytes);
    const auto required=luce::deepseek4::workspace_add(workspace_fixed_bytes_,floor);
    const bool funded=bank&&bank->snapshot().capacity>=required;
    registry->finish_optional_owner_control_transition();interval_workspace_active_=false;
    if(!funded){interval_workspace_permit_.reset();return WorkspaceReadiness::profile_exhausted;}
    interval_workspace_bank_=bank;
    if(!interval_workspace_permit_.publish(interval_workspace_owner_,profile.key,required))
        return WorkspaceReadiness::profile_exhausted;
    return WorkspaceReadiness::ready;
}

WorkspaceReadiness DeepSeek4Backend::prepare_prefill_interval(luce::deepseek4::PrefillIntervalOwner owner,
        const luce::deepseek4::PrefillIntervalKey &key) {
    if(!key.valid()||!owner.valid()||!key.execution_history||key.decoders_present||cfg_.draft_path.empty())
        return WorkspaceReadiness::profile_exhausted;
    if(interval_workspace_active_)return service_prefill_interval();
    if(workspace_growth_pending())return WorkspaceReadiness::owner_draining;
    if(!workspace_fixed_bytes_)
        workspace_fixed_bytes_=w_.admitted_workspace_capacity-w_.admitted_execution_floor;
    interval_workspace_permit_.reset(); // Never reuse a previous invocation's permit.
    interval_workspace_permit_.select(owner,key);interval_workspace_owner_=owner;
    (void)poll_interval_workspace();
    auto found=std::find_if(interval_workspace_profiles_.begin(),interval_workspace_profiles_.end(),
        [&](const auto &p){return p->key==key;});
    if(found==interval_workspace_profiles_.end()){request_interval_workspace(key);return WorkspaceReadiness::proof_pending;}
    const auto &profile=**found;
    if(!profile.execution.complete||!profile.receipt||profile.execution.kernel_pool_bytes>w_.admitted_kernel_pool_bytes)
        return WorkspaceReadiness::profile_exhausted;
    const auto bank=mandatory_workspace_bank();auto registry=w_.adaptive_runtime;
    const auto quality=w_.admitted_quality_inside_mandatory_bank?w_.admitted_quality_workspace_bytes:0;
    auto floor=luce::deepseek4::workspace_add(profile.execution.execution_floor,quality);
    floor=luce::deepseek4::workspace_add(floor,vision_owners_live()?DS41_VISION_WORKSPACE_BYTES:0);
    floor=luce::deepseek4::workspace_add(floor,w_.admitted_kernel_pool_bytes-profile.execution.kernel_pool_bytes);
    if(!bank||!registry||bank->snapshot().stager_generation||
            bank->snapshot().capacity<luce::deepseek4::workspace_add(workspace_fixed_bytes_,floor))
        return WorkspaceReadiness::profile_exhausted;
    // Existing funded bank only. No resize, expert reclaim, or relaxed broad
    // authority. Old peer graphs retire before the scoped receipt is issued.
    ggml_backend_synchronize(backend_);
    deepseek4_release_paged_gathered_runtime(paged_cache_);deepseek4_release_runtime_graphs(w_);
    registry->begin_optional_owner_control_transition(0);
    interval_workspace_selected_=*found;interval_workspace_active_=true;
    return service_prefill_interval();
}

bool DeepSeek4Backend::poll_workspace_profiles() {
    // The owner only transfers immutable results. The metadata worker never
    // accesses live model weights, graph caches, bank tickets or HIP streams.
    if (!workspace_proof_job_.valid()) return true;
    if (workspace_proof_job_.wait_for(std::chrono::seconds(0)) != std::future_status::ready) return false;
    auto profiles=workspace_proof_job_.get();
    for(auto &profile:profiles) {
        if(profile.execution.complete) {
            profile.capacity=luce::deepseek4::workspace_add(workspace_fixed_bytes_,
                luce::deepseek4::workspace_add(profile.execution.execution_floor,
                    w_.admitted_quality_inside_mandatory_bank?w_.admitted_quality_workspace_bytes:0));
            operating_profiles_.push_back(std::move(profile));
        }
        else workspace_failed_proofs_.emplace_back(profile.history,profile.rows,profile.execution.image_prefill_topologies);
    }
    return true;
}

std::optional<DeepSeek4Backend::OperatingWorkspaceProfile> DeepSeek4Backend::cached_workspace_profile(
        uint32_t required,int maximum_rows,bool images,uint64_t current,
        uint64_t headroom,uint64_t deficit,uint64_t optional) const {
    std::optional<OperatingWorkspaceProfile> best;
    for(const auto &proof:operating_profiles_) {
        if(proof.execution.image_prefill_topologies!=images ||
                proof.history<required || proof.history>uint32_t(cfg_.max_ctx) || proof.rows>maximum_rows ||
                (images && proof.rows<1280) ||
                (workspace_growth_history_ceiling_ && proof.history>workspace_growth_history_ceiling_)) continue;
        auto profile=workspace_profile_for_phase(proof,images);
        if(!ds41_workspace_profile_fits(profile.capacity,current,headroom,deficit,optional))continue;
        // Reuse any already-proven covering history before asking the worker
        // for new geometric/tight variants. Prefer throughput, then less spare.
        if(!best || profile.rows>best->rows ||
                (profile.rows==best->rows && profile.history<best->history)) best=std::move(profile);
    }
    return best;
}

bool DeepSeek4Backend::request_workspace_profiles(const std::vector<uint32_t> &histories,
                                                 const std::vector<int> &rows, bool images) {
    if(!poll_workspace_profiles()) return false;
    std::vector<std::pair<uint32_t,int>> missing;
    for (auto history : histories) for (int row : rows) {
        const auto key=std::make_tuple(history,row,images);
        if (std::find(workspace_failed_proofs_.begin(),workspace_failed_proofs_.end(),key)!=workspace_failed_proofs_.end()) continue;
        if (std::none_of(operating_profiles_.begin(),operating_profiles_.end(),[&](const auto &p){
                return p.history==history && p.rows==row && p.execution.image_prefill_topologies==images;}))
            missing.emplace_back(history,row);
    }
    if (missing.empty()) return true;
    const auto model=cfg_.model_path, draft_path=cfg_.draft_path;
    const char *catalog_env=std::getenv("LUCE_DS41_CHECKPOINT_CATALOG");
    const std::string catalog=catalog_env?catalog_env:"";
    PreparedModelDescriptorRequest request;
    request.images=!cfg_.mmproj_path.empty();request.slots=cfg_.max_concurrency;
    request.max_context=uint32_t(cfg_.max_ctx);
    request.backend_capabilities=luce::deepseek4::graph_backend_capabilities(ggml_backend_name(backend_));
    if (!plan_deepseek4_paged_pool_blocks(request.max_context,request.slots,
            cfg_.kv_pool_tokens>0?uint64_t(cfg_.kv_pool_tokens):0,request.physical_blocks))
        throw std::logic_error("invalid asynchronous operating workspace geometry");
    const auto buft=ggml_backend_get_default_buffer_type(backend_);
    const uint64_t fixed=workspace_fixed_bytes_;
    const uint64_t quality=w_.admitted_quality_inside_mandatory_bank?w_.admitted_quality_workspace_bytes:0;
    workspace_proof_job_=std::async(std::launch::async,
        [missing=std::move(missing),model,draft_path,catalog,request,buft,fixed,quality,images]() mutable {
            std::vector<OperatingWorkspaceProfile> results;
            try {
                auto draft=PreparedDSparkDescriptors::load(draft_path,catalog,PlacementBackend::Hip);
                request.capture_layers=draft->drafter().capture_layer_ids;
                auto target=PreparedModelDescriptors::load(model,catalog,request);
                StartupExecutionSizingCache sizing{*target,*draft,buft,{}, {}};
                for (const auto &[history,row] : missing) {
                    auto execution=size_startup_execution_working_set(*target,*draft,buft,row,false,history,&sizing,images);
                    if(execution.complete && execution.image_prefill_topologies!=images) {
                        execution.complete=false;execution.reason="workspace phase capability mismatch";
                    }
                    // Failure receipts are keyed by the requested phase too.
                    if(!execution.complete)execution.image_prefill_topologies=images;
                    uint64_t capacity=0;
                    if (execution.complete)
                        capacity=luce::deepseek4::workspace_add(fixed,
                            luce::deepseek4::workspace_add(execution.execution_floor,quality));
                    std::fprintf(stderr,"[ds41-workspace-proof] history=%u rows=%d image_phase=%d complete=%d capacity=%llu "
                        "kernel_pool=%llu reason=%s\n",history,row,int(images),int(execution.complete),
                        (unsigned long long)capacity,(unsigned long long)execution.kernel_pool_bytes,execution.reason.c_str());
                    results.push_back({history,row,std::move(execution),capacity});
                }
            } catch(const std::exception &error) {
                std::fprintf(stderr,"[ds41-workspace-proof] failed: %s\n",error.what());
                results.clear();
                for(const auto &[history,row]:missing) {
                    StartupExecutionWorkingSet failed;failed.image_prefill_topologies=images;
                    results.push_back({history,row,std::move(failed),0});
                }
            }
            return results;
        });
    return false;
}

Ds41WorkspaceDemand DeepSeek4Backend::workspace_transition_demand(uint32_t required,bool images) const {
    Ds41WorkspaceDemand demand;
    demand.include(required,images);
    demand.include(workspace_growth_required_,workspace_growth_images_);
    if(seq_engine_) {
        const auto peers=seq_engine_->live_workspace_demand();
        demand.include(peers.history,peers.images);
    }
    return demand;
}

bool DeepSeek4Backend::workspace_execution_ready(uint32_t required,bool images) const {
    if(!w_.adaptive_runtime || !w_.admitted_history_ceiling) return true;
    return !paged_workspace_growth_blocks_ && !workspace_growth_active_ && !interval_workspace_active_ && !workspace_growth_required_ && required<=w_.admitted_history_ceiling &&
        (!images || (w_.admitted_prefill_image_topologies && w_.admitted_prefill_max_rows>=1280 &&
            (cfg_.mmproj_path.empty() || w_.admitted_vision_workspace_bytes>=DS41_VISION_WORKSPACE_BYTES))) &&
        (!w_.adaptive_runtime || !w_.adaptive_runtime->severe_request_cancel());
}

void DeepSeek4Backend::forecast_prefill_workspace(uint32_t full_history,bool images) {
    auto registry=w_.adaptive_runtime;
    if (!registry) return;
    if(!full_history)workspace_forecast_row_ceiling_=0;
    if (!full_history || !w_.admitted_history_ceiling || images ||
            workspace_growth_pending() || idle_cache_under_memory_pressure()) {
        (void)registry->reserve_workspace_forecast(0);
        return;
    }
    int preferred=ds41_workspace_preferred_rows(warm_workspace_rows_ ? warm_workspace_rows_ :
        w_.admitted_prefill_max_rows,w_.admitted_prefill_max_rows,cfg_.chunk,true,false);
    if(workspace_forecast_row_ceiling_)preferred=std::min(preferred,workspace_forecast_row_ceiling_);
    const uint32_t history=workspace_transition_demand(full_history,false).history;
    (void)request_workspace_profiles({history},{preferred});
    std::optional<OperatingWorkspaceProfile> target;
    for (const auto &proof:operating_profiles_) {
        if (proof.execution.image_prefill_topologies || !proof.execution.complete || proof.history<history || proof.rows!=preferred) continue;
        auto candidate=workspace_profile_for_phase(proof,false);
        if (!target || candidate.capacity<target->capacity) target=std::move(candidate);
    }
    if (!target) return; // Metadata owns no admission; current rows keep running.
    const auto bank=mandatory_workspace_bank();
    if (!bank) return;
    const auto current=bank->snapshot().capacity;
    if (target->capacity<=current) {(void)registry->reserve_workspace_forecast(0);return;}
    const auto next=BaselineGrowthAdmission::workspace_forecast_tranche_capacity(current,target->capacity);
    const auto delta=next-current;
    if (!registry->reserve_workspace_forecast(delta)) return;
    if (!registry->commit_workspace_forecast(next)) return;
    // Only the admission budget changes. Normal funded-row publication still
    // drains its existing owner lifecycle before changing executable geometry.
    w_.admitted_workspace_capacity=next;
    w_.admitted_execution_floor+=delta;
    std::fprintf(stderr,"[ds41-workspace-forecast] history=%u rows=%d old=%zu capacity=%llu proof_capacity=%zu complete=%d committed=1\n",
        target->history,target->rows,current,(unsigned long long)next,target->capacity,int(next==target->capacity));
}

bool DeepSeek4Backend::discover_prefill_workspace_rows(uint32_t required,bool images) {
    // Metadata discovery never enters an owner transition or changes current
    // execution readiness. Ready bulk must be able to discover larger rows
    // without first overflowing its already-admitted history.
    if (!w_.adaptive_runtime || !w_.admitted_history_ceiling || images ||
            workspace_growth_pending()) return false;
    const int preferred=ds41_workspace_preferred_rows(warm_workspace_rows_ ? warm_workspace_rows_ : w_.admitted_prefill_max_rows,
        w_.admitted_prefill_max_rows,cfg_.chunk,true,false);
    if (preferred<=w_.admitted_prefill_max_rows) return false;
    const auto history=workspace_transition_demand(required,false).history;
    const auto bank=mandatory_workspace_bank();
    if(!bank)return false;
    if(cached_prefill_workspace_row_upgrade(history,bank->snapshot().capacity))return true;
    if(idle_cache_under_memory_pressure())return false;
    const auto histories=ds41_workspace_history_candidates(history,128,uint32_t(cfg_.max_ctx));
    (void)request_workspace_profiles(histories,{preferred});
    return bool(cached_prefill_workspace_row_upgrade(history,bank->snapshot().capacity));
}

std::optional<DeepSeek4Backend::OperatingWorkspaceProfile>
DeepSeek4Backend::cached_prefill_workspace_row_upgrade(uint32_t required,uint64_t capacity) const {
    const int preferred=ds41_workspace_preferred_rows(warm_workspace_rows_ ? warm_workspace_rows_ : w_.admitted_prefill_max_rows,
        w_.admitted_prefill_max_rows,cfg_.chunk,true,false);
    // Historical geometry is not a live demand. A past decoder's spare
    // history may yield to larger bulk rows, while every current canonical
    // peer and the in-flight transaction remain covered. Bank/pool stay funded.
    auto proof=cached_workspace_profile(workspace_transition_demand(required,false).history,
        preferred,false,capacity,0,0,0);
    if (!proof || proof->rows<=w_.admitted_prefill_max_rows) return std::nullopt;
    return proof;
}

bool DeepSeek4Backend::resize_workspace_kernel_pool(uint64_t bytes) {
    if(bytes==w_.admitted_kernel_pool_bytes)return true;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if(!bytes || bytes>SIZE_MAX || !backend_ || !mandatory_workspace_provider_)
        throw std::logic_error("kernel policy resize requires the bound execution owner");
    if(!ggml_backend_cuda_retire_completed_graph_memos(backend_))return false;
    if(!ggml_backend_cuda_resize_eager_pool_budget(backend_,size_t(w_.admitted_kernel_pool_bytes),size_t(bytes)))
        return false;
    // The registry freeze remains held. Record physical policy authority even
    // if later validation throws, so cancellation can select a covered proof.
    w_.admitted_kernel_pool_bytes=bytes;
    return true;
#else
    (void)bytes;return false;
#endif
}

void DeepSeek4Backend::publish_workspace_profile(const OperatingWorkspaceProfile &profile,
                                                uint64_t actual_capacity) {
    interval_workspace_permit_.reset();
    // The execution owner publishes one complete proof after fencing old
    // graphs and resizing the bank. Validate every derived value first: a
    // rejected proof must not leave a mixture of old and new authority.
    if (w_.adaptive_runtime && !w_.adaptive_runtime->execution_owner_thread())
        throw std::logic_error("workspace publication requires the execution owner");
    const auto &execution=profile.execution;
    const uint64_t quality=w_.admitted_quality_inside_mandatory_bank?w_.admitted_quality_workspace_bytes:0;
    const auto floor=luce::deepseek4::workspace_add(execution.execution_floor,quality);
    const auto capacity=luce::deepseek4::workspace_add(workspace_fixed_bytes_,floor);
    if (!execution.complete || !profile.history || profile.history>uint32_t(cfg_.max_ctx) ||
            profile.rows<1 || execution.history_ceiling!=profile.history ||
            execution.maximum_prefill_rows!=profile.rows ||
            execution.kernel_pool_bytes!=w_.admitted_kernel_pool_bytes ||
            execution.kernel_pool_bytes>execution.execution_floor ||
            execution.vision_workspace_bytes>execution.execution_floor ||
            profile.capacity!=capacity || actual_capacity<capacity)
        throw std::logic_error("invalid workspace publication proof or bank capacity");
    const bool cohort=execution.cohort_rows!=0;
    const bool prefill_cohort=execution.prefill_cohort_members!=0;
    if ((cohort && (!execution.cohort_min_context ||
                    execution.cohort_min_context>execution.cohort_max_context ||
                    execution.cohort_max_context>uint32_t(cfg_.max_ctx))) ||
            (!cohort && (execution.cohort_min_context || execution.cohort_max_context ||
                         execution.cohort_hilo_allocation_complete)) ||
            (prefill_cohort && (!execution.prefill_cohort_history || !execution.prefill_cohort_member_rows ||
                               execution.prefill_cohort_history>uint32_t(cfg_.max_ctx))) ||
            (!prefill_cohort && (execution.prefill_cohort_history || execution.prefill_cohort_member_rows ||
                                execution.prefill_cohort_phase_arena_bytes || execution.prefill_cohort_packed_arena_bytes)))
        throw std::logic_error("invalid workspace publication cohort geometry");
    const auto retained_floor=luce::deepseek4::workspace_add(floor,actual_capacity-capacity);

    w_.admitted_history_ceiling=profile.history;
    w_.admitted_prefill_max_rows=profile.rows;
    w_.admitted_prefill_image_topologies=execution.image_prefill_topologies;
    w_.admitted_workspace_capacity=actual_capacity;
    w_.admitted_execution_floor=retained_floor;
    w_.admitted_kernel_pool_bytes=execution.kernel_pool_bytes;
    w_.admitted_vision_workspace_bytes=execution.vision_workspace_bytes;
    w_.admitted_cohort_phase_handoff=execution.phase_exclusive_saved>0;
    w_.admitted_cohort_rows=execution.cohort_rows;
    w_.admitted_cohort_min_context=execution.cohort_min_context;
    w_.admitted_cohort_context=execution.cohort_max_context;
    w_.admitted_cohort_mxfp8_hilo_allocation=execution.cohort_hilo_allocation_complete;
    w_.admitted_prefill_cohort_members=execution.prefill_cohort_members;
    w_.admitted_prefill_cohort_history=execution.prefill_cohort_history;
    w_.admitted_prefill_cohort_member_rows=execution.prefill_cohort_member_rows;
    w_.admitted_prefill_cohort_phase_arena_bytes=execution.prefill_cohort_phase_arena_bytes;
    w_.admitted_prefill_cohort_packed_arena_bytes=execution.prefill_cohort_packed_arena_bytes;
}

// Canonical KV and reproducible graph geometry have independent lifetimes.
// Rebase cached receipts after a real KV migration; async receipts are rebased
// on owner mailbox consumption too, never trusted with an old fixed charge.
void DeepSeek4Backend::rebase_workspace_fixed(uint64_t bytes) {
    interval_workspace_permit_.reset();
    workspace_fixed_bytes_=bytes;
    const uint64_t quality=w_.admitted_quality_inside_mandatory_bank?w_.admitted_quality_workspace_bytes:0;
    auto rebase=[&](OperatingWorkspaceProfile &p) {
        p.capacity=luce::deepseek4::workspace_add(bytes,
            luce::deepseek4::workspace_add(p.execution.execution_floor,quality));
    };
    for(auto &p:operating_profiles_)rebase(p);
    if(growing_workspace_.execution.complete)rebase(growing_workspace_);
}

WorkspaceReadiness DeepSeek4Backend::resize_paged_workspace(uint32_t blocks) {
    if(interval_workspace_active_)return WorkspaceReadiness::owner_draining;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    auto registry=w_.adaptive_runtime;
    auto bank=mandatory_workspace_bank();
    if(!registry || !bank || !w_.admitted_paged_pool_bytes || !paged_cache_.pool || !blocks)
        return WorkspaceReadiness::profile_exhausted;
    if(blocks==paged_cache_.plan.physical_blocks && !paged_workspace_growth_blocks_)
        return WorkspaceReadiness::ready;
    if(workspace_growth_active_ || workspace_growth_required_ || bank->snapshot().stager_generation)
        return WorkspaceReadiness::owner_draining;
    if(blocks<paged_cache_.pool->minimum_physical_blocks())return WorkspaceReadiness::profile_exhausted;
    const uint64_t bytes=size_deepseek4_paged_cache_allocation(w_,
        ggml_backend_get_default_buffer_type(backend_),paged_cache_.plan.slots,paged_cache_.plan.max_ctx,blocks);
    if(!workspace_fixed_bytes_)
        workspace_fixed_bytes_=w_.admitted_workspace_capacity-w_.admitted_execution_floor;
    if(!paged_workspace_growth_blocks_) {
        if(bytes>(16ull<<30))return WorkspaceReadiness::profile_exhausted;
        if(!registry->reserve_workspace_forecast(0))return WorkspaceReadiness::owner_draining;
        ggml_backend_synchronize(backend_);
        deepseek4_release_paged_gathered_runtime(paged_cache_);
        deepseek4_release_runtime_graphs(w_);
        // Entire replacement backing coexists with old KV, including raw and
        // compressor state and pinned metadata. Old bytes are not future credit.
        const auto peak=luce::deepseek4::plan_paged_workspace_migration(bank->snapshot().capacity,
            workspace_fixed_bytes_,w_.admitted_paged_pool_bytes,bytes).peak_capacity;
        registry->begin_optional_owner_control_transition(bytes);
        paged_workspace_growth_blocks_=blocks;paged_workspace_growth_capacity_=peak;
        paged_workspace_growth_started_=std::chrono::steady_clock::now();
    } else if(blocks!=paged_workspace_growth_blocks_)return WorkspaceReadiness::owner_draining;
    if(!registry->mtp_transition_quiescent())return WorkspaceReadiness::owner_draining;
    const auto funding=registry->prepare_workspace_materialization();
    if(funding!=luce::deepseek4::AdaptiveMixedRegistry::WorkspaceMaterialization::ready) {
        // Match the bounded control budget of geometry admission. In
        // particular, do not freeze ordinary cold-pair preparation forever
        // when the remaining deficit cannot be paid by a resident native.
        if(std::chrono::steady_clock::now()-paged_workspace_growth_started_>=std::chrono::seconds(2)) {
            registry->finish_optional_owner_control_transition();
            paged_workspace_growth_blocks_=0;paged_workspace_growth_capacity_=0;
        }
        return funding==luce::deepseek4::AdaptiveMixedRegistry::WorkspaceMaterialization::owner_draining
            ? WorkspaceReadiness::owner_draining : WorkspaceReadiness::memory_pressure;
    }
    const uint64_t before=bank->snapshot().capacity;
    if(before>paged_workspace_growth_capacity_)
        throw std::logic_error("KV funding raced another workspace publication");
    const uint64_t delta=paged_workspace_growth_capacity_-before;
    if(delta && !registry->transfer_optional_workspace_to_bank(paged_workspace_growth_capacity_))
        return WorkspaceReadiness::owner_draining;
    bool migrated=false;
    try {migrated=resize_deepseek4_paged_cache(backend_,w_,blocks,paged_cache_);}
    catch(const std::bad_alloc &) {} // Migration leaves the previous owners intact.
    catch(...) {
        // The migration preserves old cache owners on failure. Return unused
        // peak budget where possible; retained unrelated tickets may prevent
        // that shrink, so reconcile the authoritative bank metadata either way.
        (void)bank->resize_after_admission(before);
        w_.admitted_workspace_capacity=bank->snapshot().capacity;
        w_.admitted_execution_floor=w_.admitted_workspace_capacity-workspace_fixed_bytes_;
        registry->finish_optional_owner_control_transition();
        paged_workspace_growth_blocks_=0;paged_workspace_growth_capacity_=0;
        throw;
    }
    if(migrated) {
        const auto old=w_.admitted_paged_pool_bytes;
        if(old>workspace_fixed_bytes_ || old>before)throw std::logic_error("KV fixed allowance underflow");
        const auto migration=luce::deepseek4::plan_paged_workspace_migration(before,workspace_fixed_bytes_,old,bytes);
        rebase_workspace_fixed(migration.fixed_after);
        w_.admitted_paged_pool_bytes=bytes;
        // The migration helper's cleanup has fenced and destroyed old backing
        // before returning. A live unrelated ticket may still defer shrinking.
        (void)bank->resize_after_admission(migration.steady_capacity);
    } else (void)bank->resize_after_admission(before);
    w_.admitted_workspace_capacity=bank->snapshot().capacity;
    w_.admitted_execution_floor=w_.admitted_workspace_capacity-workspace_fixed_bytes_;
    registry->finish_optional_owner_control_transition();
    std::fprintf(stderr,"[ds41-kv-workspace] migrated=%d blocks=%u backing=%llu bank=%llu fixed=%llu peak=%llu\n",
        int(migrated),paged_cache_.plan.physical_blocks,(unsigned long long)w_.admitted_paged_pool_bytes,
        (unsigned long long)w_.admitted_workspace_capacity,(unsigned long long)workspace_fixed_bytes_,
        (unsigned long long)paged_workspace_growth_capacity_);
    paged_workspace_growth_blocks_=0;paged_workspace_growth_capacity_=0;
    return migrated?WorkspaceReadiness::ready:WorkspaceReadiness::memory_pressure;
#else
    (void)blocks;return WorkspaceReadiness::ready;
#endif
}

WorkspaceReadiness DeepSeek4Backend::abort_workspace_growth() {
    interval_workspace_permit_.reset();
    if(interval_workspace_active_) {
        auto registry=w_.adaptive_runtime;
        if(!registry||!registry->mtp_transition_quiescent())return WorkspaceReadiness::owner_draining;
        registry->finish_optional_owner_control_transition();interval_workspace_active_=false;
    }
    interval_workspace_selected_.reset();

    if(paged_workspace_growth_blocks_) {
        auto registry=w_.adaptive_runtime;
        if(!registry || !registry->mtp_transition_quiescent())return WorkspaceReadiness::owner_draining;
        registry->finish_optional_owner_control_transition();
        paged_workspace_growth_blocks_=0;paged_workspace_growth_capacity_=0;
    }
    if(!workspace_growth_active_ && !workspace_growth_required_)return WorkspaceReadiness::ready;
    auto registry=w_.adaptive_runtime;
    if(registry && !registry->execution_owner_thread())
        throw std::logic_error("workspace abort requires the execution owner");
    if(!mandatory_workspace_provider_)return WorkspaceReadiness::profile_exhausted;
    const auto bank=mandatory_workspace_provider_->bank();
    if(bank->snapshot().stager_generation)return WorkspaceReadiness::owner_draining;
    if(workspace_growth_active_) {
        if(!registry || !registry->mtp_transition_quiescent())return WorkspaceReadiness::owner_draining;
    }
    if(backend_)ggml_backend_synchronize(backend_);
    deepseek4_release_paged_gathered_runtime(paged_cache_);
    deepseek4_release_runtime_graphs(w_);
    const auto capacity=bank->snapshot().capacity;
    const uint64_t quality=w_.admitted_quality_inside_mandatory_bank?w_.admitted_quality_workspace_bytes:0;
    std::optional<OperatingWorkspaceProfile> fallback;
    for(const auto &proof:operating_profiles_) {
        if(!proof.execution.complete || proof.execution.kernel_pool_bytes>w_.admitted_kernel_pool_bytes)continue;
        const auto profile=workspace_profile_for_phase(proof,false);
        if(profile.capacity>capacity || profile.capacity<workspace_fixed_bytes_+quality)continue;
        const bool committed=profile.history==w_.admitted_history_ceiling && profile.rows==w_.admitted_prefill_max_rows;
        const bool previous_committed=fallback && fallback->history==w_.admitted_history_ceiling &&
            fallback->rows==w_.admitted_prefill_max_rows;
        if(!fallback || (committed && !previous_committed) ||
                (!previous_committed && (profile.history>fallback->history ||
                    (profile.history==fallback->history && profile.rows>fallback->rows)))) fallback=profile;
    }
    // A shrink is always backed by a cached complete profile. Never restore
    // stale row/history metadata merely because the cancelled request is gone.
    if(!fallback)return WorkspaceReadiness::profile_exhausted;
    publish_workspace_profile(*fallback,capacity);
    if(workspace_growth_active_)registry->finish_optional_owner_control_transition();
    workspace_growth_active_=false;workspace_growth_existing_bank_only_=false;
    workspace_growth_required_=0;workspace_growth_images_=false;
    workspace_growth_row_ceiling_=0;workspace_growth_history_ceiling_=0;
    growing_workspace_={};
    workspace_growth_idle_shrink_=false;
    return WorkspaceReadiness::ready;
}

WorkspaceReadiness DeepSeek4Backend::ensure_workspace_history(uint32_t required, bool image_block,
                                               bool recover_prefill_rows, bool existing_bank_only) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (!w_.adaptive_runtime || !w_.admitted_history_ceiling) return WorkspaceReadiness::ready;
    if(interval_workspace_active_||paged_workspace_growth_blocks_)return WorkspaceReadiness::owner_draining;
    if (!warm_workspace_history_) {
        workspace_fixed_bytes_ = w_.admitted_workspace_capacity - w_.admitted_execution_floor;
        warm_workspace_history_ = w_.admitted_history_ceiling;
        warm_workspace_rows_ = w_.admitted_prefill_max_rows;
    }
    auto registry = w_.adaptive_runtime;
    if (!registry->reserve_workspace_forecast(0)) return WorkspaceReadiness::owner_draining;
    if(workspace_growth_required_) {
        workspace_growth_required_=std::max(workspace_growth_required_,required);
        workspace_growth_images_=workspace_growth_images_ || image_block;
    }
    const auto transaction_demand=workspace_transition_demand(required,image_block);
    required=transaction_demand.history;image_block=transaction_demand.images;
    // A poll for an unrelated shorter row cannot change an in-flight owner
    // transaction. A genuinely larger/new-image demand requires a new proof.
    if(workspace_growth_active_ && (required>growing_workspace_.history ||
            (image_block && (!growing_workspace_.execution.image_prefill_topologies || growing_workspace_.rows<1280 ||
                (!cfg_.mmproj_path.empty() && growing_workspace_.execution.vision_workspace_bytes<DS41_VISION_WORKSPACE_BYTES))))) {
        if(!registry->mtp_transition_quiescent())return WorkspaceReadiness::owner_draining;
        registry->finish_optional_owner_control_transition();
        workspace_growth_active_=false;
        workspace_growth_existing_bank_only_=false;
        workspace_growth_idle_shrink_=false;
        workspace_growth_row_ceiling_=0;workspace_growth_history_ceiling_=0;
    }
    const bool phase_rebalance_needed=!image_block && !vision_owners_live() &&
        (w_.admitted_vision_workspace_bytes>0 ||
            (!cfg_.draft_path.empty() && !cfg_.mmproj_path.empty() && w_.admitted_prefill_image_topologies));
    const int preferred_rows = ds41_workspace_preferred_rows(warm_workspace_rows_,
        w_.admitted_prefill_max_rows, cfg_.chunk, true, image_block);
    const bool recover_rows = recover_prefill_rows &&
        w_.admitted_prefill_max_rows < preferred_rows;
    if (!workspace_growth_active_ && !workspace_growth_required_ && !recover_rows &&
            !phase_rebalance_needed && required <= w_.admitted_history_ceiling &&
            (!image_block || (w_.admitted_prefill_image_topologies && w_.admitted_prefill_max_rows >= 1280 &&
                (cfg_.mmproj_path.empty() || w_.admitted_vision_workspace_bytes>=DS41_VISION_WORKSPACE_BYTES))))
        return registry->severe_request_cancel()?WorkspaceReadiness::memory_pressure:WorkspaceReadiness::ready;
    auto bank = mandatory_workspace_bank();
    if (!bank) throw std::logic_error("operating workspace has no admitted bank");
    if (!workspace_growth_active_) {
        auto histories = ds41_workspace_history_candidates(required,
            w_.admitted_history_ceiling, uint32_t(cfg_.max_ctx));
        if (workspace_growth_history_ceiling_ >= required &&
                workspace_growth_history_ceiling_ < histories.front())
            histories = {workspace_growth_history_ceiling_};
        // At a new bulk-prefill boundary, reconsider previously yielded row
        // capacity using cached allocation proofs and current admission room.
        // Decode-only growth preserves its smaller execution profile.
        int maximum_rows = ds41_workspace_preferred_rows(warm_workspace_rows_,
            w_.admitted_prefill_max_rows, cfg_.chunk, recover_prefill_rows, image_block);
        if (workspace_growth_row_ceiling_ && !image_block)
            maximum_rows = std::min(maximum_rows, workspace_growth_row_ceiling_);
        auto rows=image_block?std::vector<int>{maximum_rows}:ds41_workspace_row_candidates(maximum_rows);
        (void)poll_workspace_profiles();
        const auto room = registry->workspace_growth_room();
        const auto optional = registry->optional_physical_bytes();
        auto cached=existing_bank_only
            ? cached_prefill_workspace_row_upgrade(required,bank->snapshot().capacity)
            : cached_workspace_profile(required,maximum_rows,image_block,
                bank->snapshot().capacity,room.headroom,room.deficit,optional);
        // A funded row upgrade is optional. Never turn a stale discovery into
        // an unrestricted allocation or a request to demote resident experts.
        if (existing_bank_only && !cached) return WorkspaceReadiness::ready;
        // A usable smaller cached proof must not permanently hide the
        // requested batch class. Prove the preferred shape asynchronously;
        // continue immediately with the existing proven fallback this pass.
        if(cached && recover_prefill_rows && cached->rows < maximum_rows) {
            auto preferred_histories=histories;
            if(std::find(preferred_histories.begin(),preferred_histories.end(),cached->history)==preferred_histories.end())
                preferred_histories.push_back(cached->history);
            (void)request_workspace_profiles(preferred_histories,rows,image_block);
        }
        if(!cached) {
            if(!request_workspace_profiles(histories,rows,image_block)) return WorkspaceReadiness::proof_pending;
            // The worker can complete between the first poll and the request;
            // consume that newly published proof before reporting exhaustion.
            cached=cached_workspace_profile(required,maximum_rows,image_block,
                bank->snapshot().capacity,room.headroom,room.deficit,optional);
        }
        const bool selected=bool(cached);
        if(cached) growing_workspace_=*cached;
        if (selected && growing_workspace_.history != histories.front())
            std::fprintf(stderr,"[ds41-workspace-tight-growth] required=%u preferred=%u selected=%u rows=%d capacity=%zu\n",
                required,histories.front(),growing_workspace_.history,
                growing_workspace_.rows,growing_workspace_.capacity);
        if (!selected) {
            return optional?WorkspaceReadiness::memory_pressure:WorkspaceReadiness::profile_exhausted;
        }
        if (growing_workspace_.history == w_.admitted_history_ceiling &&
                growing_workspace_.rows == w_.admitted_prefill_max_rows &&
                growing_workspace_.execution.vision_workspace_bytes==w_.admitted_vision_workspace_bytes &&
                growing_workspace_.execution.kernel_pool_bytes==w_.admitted_kernel_pool_bytes &&
                bank->snapshot().capacity>=growing_workspace_.capacity) {
            publish_workspace_profile(growing_workspace_,bank->snapshot().capacity);
            workspace_growth_required_=0;workspace_growth_images_=false;
            workspace_growth_row_ceiling_ = 0;
            workspace_growth_history_ceiling_ = 0;
            return WorkspaceReadiness::ready;
        }
        workspace_growth_required_=required;workspace_growth_images_=image_block;
        ggml_backend_synchronize(backend_);
        deepseek4_release_paged_gathered_runtime(paged_cache_);
        // Reproducible model graphs can retain optional expert versions even
        // after demotion. Their real owners must retire before asking the
        // worker to pay for this transition from those versions' bytes.
        deepseek4_release_runtime_graphs(w_);
        // A smaller row class can use less workspace at a longer history.
        // Release an unfunded old promise before materialization so it cannot
        // deadlock admission. A quiet, funded bank stays reserved for later
        // preferred-row proofs instead of being surrendered to experts.
        if (!workspace_growth_idle_shrink_ && !existing_bank_only && growing_workspace_.capacity < bank->snapshot().capacity) {
            const auto current=bank->snapshot().capacity;
            const auto room=registry->workspace_growth_room();
            const bool pressure=idle_cache_under_memory_pressure();
            const auto retained=ds41_workspace_fallback_capacity(current,growing_workspace_.capacity,
                w_.admitted_history_ceiling,growing_workspace_.history,pressure,room.deficit);
            if (retained<current) {
                if (!bank->resize_after_admission(retained)) return WorkspaceReadiness::owner_draining;
                w_.admitted_workspace_capacity=retained;
                w_.admitted_execution_floor=retained-workspace_fixed_bytes_;
                std::fprintf(stderr,"[ds41-workspace-release] phase=selected old=%zu minimum=%zu retained=%zu deficit=%llu pressure=%d\n",
                    current,growing_workspace_.capacity,retained,(unsigned long long)room.deficit,int(pressure));
            }
        }
        const auto capacity = bank->snapshot().capacity;
        const auto delta = growing_workspace_.capacity > capacity ? growing_workspace_.capacity - capacity : 0;
        registry->begin_optional_owner_control_transition(std::min<uint64_t>(delta, uint64_t(16) << 30));
        workspace_growth_active_ = true;
        workspace_growth_existing_bank_only_ = existing_bank_only;
        workspace_growth_started_ = std::chrono::steady_clock::now();
    }
    if (!registry->mtp_transition_quiescent()) return WorkspaceReadiness::owner_draining;
    // Funding may change while background owners drain. Do not demote experts
    // just to defend excess retained capacity: shed it to the selected complete
    // proof first. Geometry remains unpublished until the normal handoff.
    if (!workspace_growth_idle_shrink_ && !workspace_growth_existing_bank_only_ && growing_workspace_.capacity < bank->snapshot().capacity) {
        const auto current=bank->snapshot().capacity;
        const auto room=registry->workspace_growth_room();
        const auto retained=ds41_workspace_fallback_capacity(current,growing_workspace_.capacity,
            w_.admitted_history_ceiling,growing_workspace_.history,false,room.deficit);
        if (retained<current) {
            if (!bank->resize_after_admission(retained)) return WorkspaceReadiness::owner_draining;
            w_.admitted_workspace_capacity=retained;
            w_.admitted_execution_floor=retained-workspace_fixed_bytes_;
            std::fprintf(stderr,"[ds41-workspace-release] phase=drained old=%zu minimum=%zu retained=%zu deficit=%llu\n",
                current,growing_workspace_.capacity,retained,(unsigned long long)room.deficit);
        }
    }
    // A row-only upgrade changes geometry within an existing reservation.
    // Drain the same owner/loan lifecycle as mandatory growth, but never
    // reclaim experts or wait for physical materialization to fund it.
    const auto materialization=workspace_growth_existing_bank_only_
        ? luce::deepseek4::AdaptiveMixedRegistry::WorkspaceMaterialization::ready
        : registry->prepare_workspace_materialization();
    if (materialization!=luce::deepseek4::AdaptiveMixedRegistry::WorkspaceMaterialization::ready) {

        const auto elapsed = std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::steady_clock::now() - workspace_growth_started_).count();
        const int smaller = image_block ? 0 : ds41_workspace_retry_rows(growing_workspace_.rows,
            uint64_t(std::max<int64_t>(0, elapsed)));
        const uint32_t tighter = smaller ? 0 : ds41_workspace_retry_history(
            required, growing_workspace_.history, growing_workspace_.rows,
            uint64_t(std::max<int64_t>(0, elapsed)));
        if (smaller || tighter) {
            // Quiescence was established above. Abort the optional reservation
            // before retrying another fully sized, explicitly admitted profile.
            registry->finish_optional_owner_control_transition();
            workspace_growth_active_ = false;
            workspace_growth_existing_bank_only_ = false;
            workspace_growth_idle_shrink_=false;
            workspace_growth_row_ceiling_ = smaller ? smaller : growing_workspace_.rows;
            if (tighter) workspace_growth_history_ceiling_ = tighter;
            std::fprintf(stderr,"[ds41-workspace-retry] history=%u rows=%d next_rows=%d next_history=%u waited_ms=%lld baseline_preserved=1\n",
                growing_workspace_.history,growing_workspace_.rows,
                workspace_growth_row_ceiling_,tighter ? tighter : growing_workspace_.history,
                (long long)elapsed);
        }
        return materialization==luce::deepseek4::AdaptiveMixedRegistry::WorkspaceMaterialization::owner_draining ?
            WorkspaceReadiness::owner_draining : WorkspaceReadiness::memory_pressure;
    }
    auto current = bank->snapshot().capacity;
    if (workspace_growth_existing_bank_only_ && growing_workspace_.capacity > current)
        throw std::logic_error("funded row upgrade exceeded its admitted bank");
    if (growing_workspace_.capacity > current) {
        const auto delta = std::min<uint64_t>(growing_workspace_.capacity-current,uint64_t(16)<<30);
        if(!registry->transfer_optional_workspace_to_bank(current+delta))
            return WorkspaceReadiness::owner_draining;
        w_.admitted_workspace_capacity=bank->snapshot().capacity;
        w_.admitted_execution_floor=w_.admitted_workspace_capacity-workspace_fixed_bytes_;
    }
    if(bank->snapshot().capacity<growing_workspace_.capacity) {
        registry->finish_optional_owner_control_transition();
        workspace_growth_active_=false;workspace_growth_existing_bank_only_=false;
        return WorkspaceReadiness::owner_draining;
    }
    if(growing_workspace_.history<workspace_growth_required_)
        throw std::logic_error("workspace transaction would commit below its request bound");
    // Scratch has no persistent values. The low-level API fences/retire-checks
    // old allocations and replay before trimming, then installs the new lazy
    // policy. No old+new physical arena overlap is needed.
    if(!resize_workspace_kernel_pool(growing_workspace_.execution.kernel_pool_bytes))
        return WorkspaceReadiness::owner_draining;
    if(workspace_growth_idle_shrink_ && growing_workspace_.capacity<bank->snapshot().capacity)
        (void)bank->resize_after_admission(growing_workspace_.capacity);
    publish_workspace_profile(growing_workspace_,bank->snapshot().capacity);
    if(workspace_growth_row_ceiling_)
        workspace_forecast_row_ceiling_=growing_workspace_.rows;
    registry->finish_optional_owner_control_transition();
    workspace_growth_active_=false;workspace_growth_existing_bank_only_=false;
    workspace_growth_idle_shrink_=false;
    workspace_growth_row_ceiling_ = 0;
    workspace_growth_history_ceiling_ = 0;
    workspace_growth_required_=0;workspace_growth_images_=false;
    std::fprintf(stderr, "[ds41-workspace-growth] history=%u rows=%d capacity=%zu baseline_preserved=1\n",
        w_.admitted_history_ceiling, w_.admitted_prefill_max_rows, bank->snapshot().capacity);
    return WorkspaceReadiness::ready;
#else
    (void)required; (void)image_block; (void)existing_bank_only;
    return WorkspaceReadiness::ready;
#endif
}

bool DeepSeek4Backend::shrink_idle_workspace() {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (!warm_workspace_history_ || !w_.admitted_history_ceiling ||
            (seq_engine_ && seq_engine_->has_active_requests())) return false;
    if(w_.admitted_paged_pool_bytes && paged_cache_.pool) {
        if(paged_workspace_growth_blocks_ && paged_workspace_growth_blocks_<paged_cache_.plan.physical_blocks)
            return resize_paged_workspace(paged_workspace_growth_blocks_)==WorkspaceReadiness::ready;
        if(!workspace_growth_pending()) {
            const uint64_t minimum=paged_cache_.pool->minimum_physical_blocks();
            const uint64_t target=std::max<uint64_t>(64,(minimum+63)/64*64);
            if(target*2<=paged_cache_.plan.physical_blocks) {
                // Normal idle control, never admission/destructor cleanup.
                // A shrink still needs a complete second backing while copying.
                const auto bytes=size_deepseek4_paged_cache_allocation(w_,
                    ggml_backend_get_default_buffer_type(backend_),paged_cache_.plan.slots,
                    paged_cache_.plan.max_ctx,uint32_t(target));
                const auto room=w_.adaptive_runtime->workspace_growth_room();
                if(!room.deficit && bytes<=room.headroom)
                    return resize_paged_workspace(uint32_t(target))==WorkspaceReadiness::ready;
            }
        }
    }
    // No live sequence owns this transaction anymore. Idle maintenance must
    // settle cancellation, never resume the departed cohort's growth demand.
    if (workspace_growth_pending()) {
        if(workspace_growth_idle_shrink_)
            return ensure_workspace_history(growing_workspace_.history,false,false,true)==WorkspaceReadiness::ready;
        return abort_workspace_growth()==WorkspaceReadiness::ready;
    }
    const bool pressure = idle_cache_under_memory_pressure();
    // Retain the proven operating capacity through quiet gaps. Giving it to
    // optional experts forces the next prompt to encode sole-copy demotions
    // before it can reclaim that same capacity, often timing out to tiny rows.
    // This retains an admission budget, not preallocated maximum-context KV.
    // Actual host pressure still returns the workspace toward its warm floor.
    const uint32_t history = pressure ? warm_workspace_history_ : w_.admitted_history_ceiling;
    int rows = pressure ? std::min(warm_workspace_rows_, w_.admitted_prefill_max_rows)
                        : w_.admitted_prefill_max_rows;
    if (pressure) {
        if (rows > 512) rows = 512;
        else if (rows > 128) rows = 128;
    }
    if (!pressure && w_.admitted_history_ceiling == history &&
            w_.admitted_prefill_max_rows == rows &&
            (vision_owners_live() || (!w_.admitted_vision_workspace_bytes &&
                (!w_.admitted_prefill_image_topologies || cfg_.draft_path.empty() || cfg_.mmproj_path.empty())))) return false;
    auto profile = workspace_profile_for_phase(size_operating_workspace(history, rows),false,!pressure);
    auto bank = mandatory_workspace_bank();
    if(w_.admitted_history_ceiling==profile.history && w_.admitted_prefill_max_rows==profile.rows &&
            w_.admitted_kernel_pool_bytes==profile.execution.kernel_pool_bytes &&
            w_.admitted_vision_workspace_bytes==profile.execution.vision_workspace_bytes &&
            bank->snapshot().capacity<=profile.capacity)return false;
    ggml_backend_synchronize(backend_);
    deepseek4_release_paged_gathered_runtime(paged_cache_);
    deepseek4_release_runtime_graphs(w_);
    if(profile.execution.kernel_pool_bytes!=w_.admitted_kernel_pool_bytes) {
        // Keep one explicit idle transaction across polls; cleanup paths never
        // start it. Its smaller policy must retire before bank bytes return.
        if(!w_.adaptive_runtime->reserve_workspace_forecast(0))return false;
        growing_workspace_=profile;
        workspace_growth_required_=profile.history;workspace_growth_images_=false;
        w_.adaptive_runtime->begin_optional_owner_control_transition(0);
        workspace_growth_active_=true;workspace_growth_existing_bank_only_=true;
        workspace_growth_idle_shrink_=true;
        workspace_growth_started_=std::chrono::steady_clock::now();
        return ensure_workspace_history(profile.history,false,false,true)==WorkspaceReadiness::ready;
    }
    const auto current=bank->snapshot().capacity;
    const auto retained=profile.capacity<current ? ds41_workspace_fallback_capacity(current,profile.capacity,
        w_.admitted_history_ceiling,profile.history,pressure,
        w_.adaptive_runtime ? w_.adaptive_runtime->workspace_growth_room().deficit : 0) : profile.capacity;
    if (retained!=current && !bank->resize_after_admission(retained)) return false;
    publish_workspace_profile(profile,bank->snapshot().capacity);
    std::fprintf(stderr, "[ds41-workspace-shrink] history=%u rows=%d capacity=%zu baseline_preserved=1\n",
        profile.history, profile.rows, bank->snapshot().capacity);
    return true;
#else
    return false;
#endif
}

bool DeepSeek4Backend::configure_mandatory_workspace() {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if(!w_.adaptive_runtime)return true;
    try {
        const size_t capacity=w_.admitted_workspace_capacity;
        if(!mandatory_workspace_provider_) {
            auto bank=MandatoryWorkspaceBank::create_pinned(w_.adaptive_runtime->owner_metadata_pool(),capacity);
            auto pool=w_.adaptive_runtime->owner_metadata_pool();
            mandatory_workspace_provider_=pinned_shared_owner<MandatoryWorkspaceCudaProvider>(pool,bank,size_t(1)<<30,pool,size_t(256)<<20);
        }
        auto bank=mandatory_workspace_provider_->bank();
        if(bank->snapshot().capacity!=capacity || bank->snapshot().poisoned)
            throw std::runtime_error("mandatory workspace capacity/state changed across lifecycle");
        if(!mandatory_workspace_bound_) {
            if(!ggml_backend_cuda_set_workspace_provider(backend_,mandatory_workspace_provider_))
                throw std::runtime_error("mandatory workspace requires zero preexisting pools and a clean provider boundary");
            mandatory_workspace_bound_=true;
        }
        if (w_.admitted_kernel_pool_bytes) {
            if (w_.admitted_kernel_pool_bytes > SIZE_MAX ||
                w_.admitted_kernel_pool_bytes > capacity)
                throw std::runtime_error("admitted kernel pool exceeds mandatory workspace");
            const size_t pool_bytes = size_t(w_.admitted_kernel_pool_bytes);
            ggml_cuda_eager_pool_stats existing{};
            if (ggml_backend_cuda_get_eager_pool_stats(backend_, &existing)) {
                // Reconfiguration can occur with retained live graphs. Never
                // reinstall policy or retire owners merely to repeat binding.
                if (existing.limit != pool_bytes)
                    throw std::runtime_error("admitted kernel pool changed across lifecycle");
            } else {
                auto budget = std::make_shared<ggml_cuda_eager_pool_budget>(
                    mandatory_workspace_provider_, pool_bytes);
                if (!ggml_backend_cuda_set_eager_pool_budget(backend_, std::move(budget)))
                    throw std::runtime_error(
                        "admitted kernel pool requires the bound provider and qualified eager stream0");
            }
        }
        if(w_.engram_runtime&&!w_.engram_runtime->immutable_storage_pinned()){
            const size_t bytes=w_.engram_runtime->immutable_storage_bytes();
            auto ticket=ggml_backend_cuda_reserve_workspace(backend_,bytes,ggml_cuda_workspace_kind::HostGraphBuffer);
            auto owner=PinnedGraphMetadata::create(w_.adaptive_runtime->owner_metadata_pool(),bytes,std::move(ticket));
            w_.engram_runtime->bind_immutable_storage(owner,owner->data(),owner->size());
        }
        mandatory_profile_gfx1151_=is_gfx_device(cfg_.device.gpu,"gfx1151");
        const auto profile=qualified_workspace_profile();
        const uint32_t scoped=profile.coverage;
        mandatory_no_receipt_profile_=profile.no_receipt_profile;
        bank->set_coverage(MandatoryWorkspaceBank::PoolPhysical|MandatoryWorkspaceBank::GraphPhysical|scoped);
        w_.adaptive_runtime->bind_mandatory_workspace(bank);
        w_.adaptive_runtime->bind_demand_backend(backend_);
        std::fprintf(stderr,"[ds41-workspace] mandatory bank=%zuB opaque_ordinary=%zuB opaque_replay=%zuB opaque_total=%zuB INSIDE bank; coverage=%u/63; Stager/Decode audit pending; quality_parent=%d (default separate), session/MTP permanent buckets separate\n",capacity,mandatory_workspace_provider_->ordinary_opaque_bytes(),mandatory_workspace_provider_->replay_opaque_bytes(),mandatory_workspace_provider_->total_opaque_bytes(),bank->snapshot().coverage,int(w_.admitted_quality_inside_mandatory_bank));
        return true;
    }catch(const std::exception&e){std::fprintf(stderr,"[ds41-workspace] configuration failed closed: %s\n",e.what());return false;}
#else
    return true;
#endif
}
bool DeepSeek4Backend::detach_mandatory_workspace() {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if(!mandatory_workspace_bound_)return true;
    if(backend_)ggml_backend_cuda_trim_pool(backend_);
    if(!ggml_backend_cuda_clear_workspace_provider(cfg_.device.gpu,mandatory_workspace_provider_)) {
        mandatory_workspace_provider_->bank()->poison();
        std::fprintf(stderr,"[ds41-workspace] detach rejected: live physical tickets remain; readiness closed\n");return false;
    }
    mandatory_workspace_bound_=false;
#endif
    return true;
}

DeepSeek4Backend::~DeepSeek4Backend() {
    shutdown();
}

ImagePrepareStatus DeepSeek4Backend::prepare_images(
        std::vector<int32_t> & tokens, std::vector<EncodedImage> images,
        uint64_t context_capacity, uint64_t output_reserve,
        ImagePromptHandle & payload, std::string & error) const {
    if (images.empty()) {
        // With a projector loaded, a marker left in a text prompt would be
        // embedded as an ordinary token. Text-only backends skip the scan.
        if (image_capable_) {
            const int32_t marker = vision::ImageTokenizerContract{}.marker;
            for (int32_t token : tokens) {
                if (token == marker || token < 0 || token >= w_.n_vocab) {
                    error = "unbound image marker or invalid token in rendered prompt";
                    return ImagePrepareStatus::invalid;
                }
            }
        }
        payload.reset();
        return ImagePrepareStatus::ok;
    }
    if (!image_capable_) {
        error = "image input requires a validated --mmproj projector and heterogeneous HIP sparse prefill";
        return ImagePrepareStatus::invalid;
    }
    try {
        if (images.size() > MAX_REQUEST_IMAGES) {
            error = "too many images in request";
            return ImagePrepareStatus::invalid;
        }
        // Image requests queue like text ones: a waiting request holds only
        // its patches (a few MB per image); the encoded rows exist only once
        // it runs, so the slots bound them. Short host memory is capacity.
        if (!vision::check_deepseek4_image_host_preparation(4ULL * 1024 * 1024 * 1024, error)) {
            return ImagePrepareStatus::busy;
        }
        std::vector<vision::ImagePatchInput> patches;
        patches.reserve(images.size());
        size_t encoded_bytes = 0;
        for (const auto & image : images) {
            if (image.bytes.size() > 16ULL * 1024 * 1024 ||
                encoded_bytes > 32ULL * 1024 * 1024 - image.bytes.size()) {
                error = "images exceed request byte limit";
                return ImagePrepareStatus::invalid;
            }
            encoded_bytes += image.bytes.size();
            auto decoded = vision::decode_image({image.bytes.data(), image.bytes.size()});
            if (!decoded) { error = decoded.status.message; return ImagePrepareStatus::invalid; }
            auto processed = vision::preprocess_rgb(decoded.image.view(), 0);
            if (!processed) { error = processed.status.message; return ImagePrepareStatus::invalid; }
            patches.push_back({processed.image.plan, std::move(processed.image.patches_bf16)});
        }
        vision::ImagePromptLimits limits;
        limits.context_capacity = context_capacity;
        limits.output_reserve = output_reserve;
        limits.max_expanded_tokens = std::min(context_capacity, vision::MAX_PREPARED_PROMPT_TOKENS);
        auto prepared = vision::prepare_image_prompt(tokens, patches, limits);
        if (!prepared) { error = prepared.message; return ImagePrepareStatus::invalid; }
        auto binding = std::shared_ptr<DeepSeek4ImagePrompt>(
            new DeepSeek4ImagePrompt(this, std::move(prepared), std::move(images)));
        if (!vision::valid_image_spans(binding->spans(), binding->prepared_.tokens.size())) {
            error = "invalid prepared image spans";
            return ImagePrepareStatus::invalid;
        }
        std::vector<int32_t> expanded = binding->prepared_.tokens;
        tokens.swap(expanded);
        payload = std::move(binding);
        return ImagePrepareStatus::ok;
    } catch (const std::bad_alloc &) {
        error = "image preparation allocation failed";
        return ImagePrepareStatus::invalid;
    }
}

vision::ImageSpanView DeepSeek4Backend::image_spans(const ImagePromptHandle & handle) const {
    auto images = std::dynamic_pointer_cast<const DeepSeek4ImagePrompt>(handle);
    return images && images->owner_ == this ? images->spans() : vision::ImageSpanView{};
}

bool DeepSeek4Backend::image_chunk_ready(const ImagePromptHandle & handle, size_t position,
                                       size_t count, std::string & error) const {
    auto images = std::dynamic_pointer_cast<const DeepSeek4ImagePrompt>(handle);
    if (!images || images->owner_ != this) {
        error = "image binding does not belong to this backend";
        return false;
    }
    if (images->stream_failed() || images->stream_cancelled()) {
        error = "image encoding failed or was cancelled";
        return false;
    }
    return images->images_ready(position, count);
}

bool DeepSeek4Backend::embed_image_chunk(const ImagePromptHandle & handle, size_t position,
                                       size_t count, float * output, std::string & error) const {
    auto images = std::dynamic_pointer_cast<const DeepSeek4ImagePrompt>(handle);
    if (!images || images->owner_ != this || count > size_t(std::numeric_limits<int>::max())) {
        error = "invalid image embedding binding or row count";
        return false;
    }
    if (!images->embed_chunk(w_.embedder, position, int(count), output)) {
        error = "image embedding rows are unavailable or invalid";
        return false;
    }
    return true;
}

bool DeepSeek4Backend::encode_image_request(const std::vector<int32_t> & prompt,
                                            const ImagePromptHandle & handle, std::string & error) {
    auto images = std::dynamic_pointer_cast<const DeepSeek4ImagePrompt>(handle);
    if (!images || images->owner_ != this || !images->matches(prompt)) {
        error = "image binding does not match this prompt";
        return false;
    }
    if (vision_backend_ && !lazy_vision_) {
        // The encoder has its own GPU: queue and return, so admission never
        // stalls the batch. Staged prefill takes each image as it lands.
        // Adaptive lazy residency is serialized on the inference owner: its
        // load/drain/retirement gate must also cover a separate encoder GPU.
        images->begin_stream();
        enqueue_image_encode(std::move(images));
        return true;
    }
    DaemonIO io;
    const auto t0 = Clock::now();
    if (!materialize_images(images, io, error)) return false;
    std::fprintf(stderr, "[deepseek4] batched image request encoded in %.0f ms on the target GPU\n",
                 elapsed_s(t0) * 1000.0);
    return true;
}

DeepSeek4Cache * DeepSeek4Backend::image_staging_cache(int slot) {
    if (slot == 0) return cache_.buf ? &cache_ : nullptr;
    if (slot < 1 || size_t(slot) > image_staging_caches_.size()) return nullptr;
    return image_staging_caches_[size_t(slot) - 1].get();
}

bool DeepSeek4Backend::begin_staged_prefill(StagedPrefill & item) {
    // Without images the item is a text prompt (sparse text staging).
    const auto * images = item.images
        ? dynamic_cast<const DeepSeek4ImagePrompt *>(item.images.get()) : nullptr;
    if ((item.images && !images) || (!images && !text_staging_) ||
        !item.staging || item.prefix < DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS ||
        item.prefix > int(item.prompt.size()) || item.prefix > item.staging->max_ctx) {
        item.error = "invalid staged prefill request";
        return false;
    }
    reset_deepseek4_cache(*item.staging);
    item.staging->prefill_mode = PrefillAttentionMode::Sparse;
    item.done = 0;
    return true;
}

bool DeepSeek4Backend::run_staged_text_chunk(StagedPrefill & item, int max_rows,
                                             std::string & error) {
    constexpr int min_rows = DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS;
    if (item.images || !item.staging || item.finished() ||
        !moe_hybrid_ || !(expert_runtime_.compute || expert_backend_)) {
        error = "staged text prefill is not available for this placement";
        return false;
    }
    const int remaining = item.prefix - item.done;
    // The row budget is the caller's (it trades decode stalls against the
    // per-chunk fixed cost); only the late-context scratch bound applies.
    // Same placement-aware cap as single-request sparse prefill: only the
    // qualified R9700 + Strix Halo placement takes 2K chunks at long context.
    const int capped = deepseek4_hybrid_prefill_chunk_tokens(
        std::max(min_rows, max_rows), item.prefix,
        hybrid_prefill_chunk_cap_, hybrid_long_context_chunk_);
    int n = deepseek4_hybrid_prefill_step_tokens(
        std::max(min_rows, capped), item.done, remaining);
    n = std::min(n, remaining);
    if (n < remaining && remaining - n < min_rows) n = remaining - min_rows;
    if (n < min_rows) n = remaining;  // the whole short tail in one chunk
    std::vector<float> embed(size_t(n) * size_t(w_.n_embd));
    if (!w_.embedder.embed(item.prompt.data() + item.done, n, embed.data())) {
        error = "staged prefill embedding failed";
        return false;
    }
    std::vector<float> hc_state;
    if (!deepseek4_step_layer_range(
            backend_, cfg_.device.gpu, w_, *item.staging, hc_state,
            embed.data(), n, item.done, 0, w_.n_layer, nullptr,
            item.prompt.data() + item.done, nullptr,
            /*allow_decode_graph_reuse=*/true, nullptr, moe_hybrid_.get(),
            expert_runtime_.compute ? &expert_runtime_ : nullptr,
            routing_stats_.get(), vision::ImageSpanView{})) {
        error = "staged text prefill failed";
        return false;
    }
    item.done += n;
    return true;
}

bool DeepSeek4Backend::begin_staged_pass(const std::vector<StagedPrefill *> & items, int row_budget,
                                         DeepSeek4PrefillPass & pass, std::vector<int> & rows) {
    // One pass takes the next chunk of every ready, unfinished request while
    // the budget lasts: whole image blocks only (a block may exceed the
    // budget), never a chunk or a tail below the layer-major minimum, and only
    // rows whose images the encoder has already published.
    constexpr int min_rows = DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS;
    rows.assign(items.size(), 0);
    std::vector<DeepSeek4PrefillSeq> seqs;
    std::vector<size_t> members;
    std::vector<std::vector<float>> embeds;
    int budget = row_budget;
    for (size_t k = 0; k < items.size(); ++k) {
        StagedPrefill * item = items[k];
        if (item->finished() || budget < min_rows) continue;
        const auto * images = static_cast<const DeepSeek4ImagePrompt *>(item->images.get());
        int n = 0;
        if (images) {
            if (images->stream_failed()) {
                item->error = "image encoding failed";
                continue;
            }
            n = vision::staged_prefill_chunk(images->spans(), uint64_t(item->done),
                                             item->prefix - item->done, budget, min_rows);
            if (n == 0) {
                item->error = "staged prefill could not be chunked";
                continue;
            }
            if (!images->images_ready(size_t(item->done), size_t(n))) continue;
        } else {
            // Text: the budget's worth of rows, never leaving a tail below the
            // layer-major minimum for the next pass.
            const int remaining = item->prefix - item->done;
            n = std::min(remaining, budget);
            if (n < remaining && remaining - n < min_rows) n = remaining - min_rows;
            // A short tail that fits the remaining budget goes in whole.
            if (n < min_rows && remaining <= budget) n = remaining;
            if (n < min_rows) continue;
        }
        std::vector<float> embed(size_t(n) * size_t(w_.n_embd));
        const bool embedded = images
            ? images->embed_chunk(w_.embedder, size_t(item->done), n, embed.data())
            : w_.embedder.embed(item->prompt.data() + item->done, n, embed.data());
        if (!embedded) {
            item->error = "staged prefill embedding failed";
            continue;
        }
        embeds.push_back(std::move(embed));
        DeepSeek4PrefillSeq seq;
        seq.cache = item->staging;
        seq.embed = embeds.back().data();
        seq.token_ids = item->prompt.data() + item->done;
        seq.n_tokens = n;
        seq.kv_start = item->done;
        if (images) seq.image_spans = images->spans();
        seqs.push_back(seq);
        members.push_back(k);
        budget -= n;
    }
    if (seqs.empty()) return false;
    std::string error;
    if (!pass.begin(backend_, cfg_.device.gpu, w_, seqs, error)) {
        for (size_t k : members) items[k]->error = error.empty() ? "staged prefill failed" : error;
        return false;
    }
    for (size_t m = 0; m < members.size(); ++m) rows[members[m]] = seqs[m].n_tokens;
    return true;
}

void DeepSeek4Backend::wait_staged_ready(const StagedPrefill & item, int row_budget,
                                         int timeout_ms) const {
    const auto * images = static_cast<const DeepSeek4ImagePrompt *>(item.images.get());
    if (!images || item.finished()) return;
    // Wake as soon as the next chunk's images are in, not all of them.
    const int n = vision::staged_prefill_chunk(images->spans(), uint64_t(item.done),
                                               item.prefix - item.done, row_budget,
                                               DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS);
    if (n > 0) images->wait_images_for(size_t(item.done), size_t(n), timeout_ms);
}

bool DeepSeek4Backend::encode_one_image(const vision::PromptImage & image,
                                        vision::ImageRaster & raster, std::string & error) {
    std::vector<float> patches(image.input.patches_bf16.size());
    for (size_t i = 0; i < patches.size(); ++i) {
        const uint32_t bits = uint32_t(image.input.patches_bf16[i]) << 16;
        std::memcpy(&patches[i], &bits, sizeof(bits));
    }
    vision::VisionOutput output;
    if (!vision_->encode(patches,
            {int(image.input.plan.vit_rows), int(image.input.plan.vit_cols)},
            output, error)) return false;
    if (output.rows <= 0 || output.columns != w_.n_embd) {
        error = "vision output shape differs from decoder dimensions";
        return false;
    }
    raster = {size_t(output.rows), size_t(output.columns), std::move(output.embeddings)};
    return true;
}

void DeepSeek4Backend::enqueue_image_encode(std::shared_ptr<const DeepSeek4ImagePrompt> images) {
    std::lock_guard<std::mutex> lock(encode_mutex_);
    if (encode_stop_) {
        images->settle_stream(false);
        return;
    }
    if (!encode_worker_.joinable()) encode_worker_ = std::thread([this] { encode_worker_loop(); });
    encode_queue_.push_back(std::move(images));
    encode_ready_.notify_one();
}

void DeepSeek4Backend::encode_worker_loop() {
    for (;;) {
        std::shared_ptr<const DeepSeek4ImagePrompt> images;
        {
            std::unique_lock<std::mutex> lock(encode_mutex_);
            if (encode_queue_.empty()) {
                // Idle: hand the scratch back before sleeping.
                lock.unlock();
                vision_->release_scratch();
                lock.lock();
            }
            encode_ready_.wait(lock, [&] { return encode_stop_ || !encode_queue_.empty(); });
            if (encode_stop_) {
                for (auto & queued : encode_queue_) queued->settle_stream(false);
                encode_queue_.clear();
                return;
            }
            images = std::move(encode_queue_.front());
            encode_queue_.pop_front();
        }
        const auto t0 = Clock::now();
        bool ok = true;
        std::string error;
        try {
            const auto cancelled = [&] { return images->stream_cancelled() || encode_stop_; };
            for (size_t i = 0; ok && i < images->prepared_.images.size(); ++i) {
                vision::ImageRows one;
                ok = vision::materialize_image_rows({images->prepared_.images[i]}, image_sentinels_,
                        size_t(w_.n_embd),
                        [this](const vision::PromptImage & image, vision::ImageRaster & raster,
                               std::string & encode_error) {
                            return encode_one_image(image, raster, encode_error);
                        }, cancelled, one, error) && one.size() == 1;
                if (ok) images->publish_image(i, std::move(one.front()));
            }
        } catch (const std::exception & e) {
            // Nothing may escape the worker: fail the stream so prefill stops waiting.
            ok = false;
            error = e.what();
        }
        images->settle_stream(ok);
        if (ok) {
            std::fprintf(stderr, "[deepseek4] %zu image(s) encoded in %.0f ms on the --mmproj-device GPU\n",
                         images->prepared_.images.size(), elapsed_s(t0) * 1000.0);
        } else {
            std::fprintf(stderr, "[deepseek4] image encode stopped: %s\n",
                         error.empty() ? "cancelled" : error.c_str());
        }
    }
}

void DeepSeek4Backend::cancel_image_encode(const ImagePromptPayload & payload) const {
    if (const auto * images = dynamic_cast<const DeepSeek4ImagePrompt *>(&payload)) images->cancel_stream();
}

void DeepSeek4Backend::release_vision() {
    {
        std::lock_guard<std::mutex> lock(encode_mutex_);
        encode_stop_ = true;
        encode_ready_.notify_all();
    }
    if (encode_worker_.joinable()) encode_worker_.join();
    {
        std::lock_guard<std::mutex> lock(encode_mutex_);
        encode_stop_ = false;
    }
    vision_.reset();
}

bool DeepSeek4Backend::materialize_images(const std::shared_ptr<const DeepSeek4ImagePrompt> & handle,
                                         const DaemonIO & io, std::string & error) {
    const DeepSeek4ImagePrompt & images = *handle;
    if (io.is_cancelled() || images.stream_cancelled()) return false;
    if (lazy_vision_) {
        if (images.owner_ != this || parked_) {
            error = "image binding does not belong to the active backend";
            return false;
        }
        if (images.complete()) return true;
        if (!ensure_vision_loaded(error)) return false;
        struct ReleaseEncoderScratch {
            vision::VisionRuntime & runtime;
            ~ReleaseEncoderScratch() { runtime.release_scratch(); }
        } scratch{*vision_};
        vision::ImageRows rows;
        if (!vision::materialize_image_rows(images.prepared_.images, image_sentinels_, size_t(w_.n_embd),
                [this](const vision::PromptImage & image, vision::ImageRaster & raster,
                       std::string & encode_error) { return encode_one_image(image, raster, encode_error); },
                [&] { return io.is_cancelled() || images.stream_cancelled(); }, rows, error)) return false;
        {
            std::lock_guard<std::mutex> lock(images.stream_mutex_);
            images.materialized_ = std::move(rows);
            images.ready_ = images.materialized_.size();
        }
        vision_last_used_ = std::chrono::steady_clock::now();
        return true;
    }
    if (images.owner_ != this || !vision_ || parked_) {
        error = "image binding does not belong to the loaded backend";
        return false;
    }
    ggml_backend_synchronize(backend_);
    if (expert_backend_) ggml_backend_synchronize(expert_backend_);
    if (spec_backend_) ggml_backend_synchronize(spec_backend_);
    deepseek4_release_image_scratch(cache_, moe_hybrid_.get());
    // With the whole model on one GPU, text prefill keeps per-layer graph
    // arenas alive between requests. They are rebuilt on demand, and the
    // headroom measured below should not have to fit around them.
    if (!moe_hybrid_) deepseek4_release_runtime_graphs(w_);
    reset_deepseek4_dspark_runtime_cache();
    // Gallocr teardown leaves operator temporaries in legacy CUDA/HIP pools.
    // Retire their captured executables and activation memos through the
    // backend API before measuring headroom for the next image request.
    const auto trim_pool = [](ggml_backend_t owner, const char * name) {
        const size_t released = ggml_backend_cuda_trim_pool(owner);
        std::fprintf(stderr,
                     "[deepseek4] image transition pool trim: owner=%s released=%zu bytes\n",
                     name, released);
    };
    trim_pool(backend_, "primary");
    if (vision_backend_) trim_pool(vision_backend_, "vision");
    if (expert_backend_ && expert_backend_ != backend_) {
        trim_pool(expert_backend_, "expert");
    }
    if (spec_backend_ && spec_backend_ != backend_ && spec_backend_ != expert_backend_) {
        trim_pool(spec_backend_, "spec");
    }
    auto reserves = image_reserves_;
    const uint64_t resident_workspace = !vision_backend_ &&
        (vision::detail::hip_bias_launches(backend_) || vision::detail::hip_av_launches(backend_))
        ? vision::detail::hip_bias_workspace(backend_) : 0;
    if (resident_workspace > vision::SCRATCH_RESERVATION) {
        error = "resident vision workspace exceeds its reservation";
        return false;
    }
    // Current free memory already reflects weights, KV, optional drafter,
    // snapshots and retained backend pools. Charge only upcoming work here;
    // an encoder on its own GPU charges nothing to the target.
    reserves.primary_future_bytes = (vision_backend_ ? 0 : vision::SCRATCH_RESERVATION - resident_workspace) +
        128ULL * 1024 * 1024;
    if (!moe_hybrid_) {
        uint64_t free_bytes = 0;
        if (!vision::check_deepseek4_image_single_gpu_admission(backend_, reserves.primary_domain,
                reserves.primary_future_bytes, free_bytes, error)) {
            std::fprintf(stderr, "[deepseek4] image runtime admission failed (one GPU): required/free=%.3f/%.3f GiB: %s\n",
                         gib(reserves.primary_future_bytes), gib(free_bytes), error.c_str());
            return false;
        }
    }
    vision::ImageAdmissionReport report;
    MoeHybridConfig runtime_cfg = make_ds4_parent_worker_cfg(w_);
    runtime_cfg.materialize_cold_experts = true;
    runtime_cfg.cold_expert_backend = MoeHybridColdBackend::Gpu;
    if (moe_hybrid_ && !vision::check_deepseek4_image_runtime_admission(runtime_cfg,
            backend_, expert_backend_, reserves, report, error)) {
        std::fprintf(stderr,
            "[deepseek4] image runtime admission failed: primary required/free=%.3f/%.3f GiB "
            "cold required/free=%.3f/%.3f GiB host required/available=%.3f/%.3f GiB: %s\n",
            gib(report.primary_required_bytes), gib(report.primary_free_bytes),
            gib(report.cold_required_bytes), gib(report.cold_free_bytes),
            gib(report.host_required_bytes), gib(report.host_available_bytes), error.c_str());
        return false;
    }
    if (images.complete()) return true;
    if (vision_backend_) {
        // The encoder has its own GPU: encode image k+1 there while the target
        // prefills image k. Prefill waits per chunk in embed_chunk.
        images.begin_stream();
        enqueue_image_encode(handle);
        return true;
    }
    struct ReleaseScratch {
        vision::VisionRuntime & runtime;
        ~ReleaseScratch() { runtime.release_scratch(); }
    } release{*vision_};
    try {
        vision::ImageRows rows;
        if (!vision::materialize_image_rows(images.prepared_.images, image_sentinels_, size_t(w_.n_embd),
                [this](const vision::PromptImage & image, vision::ImageRaster & raster,
                       std::string & encode_error) {
                    return encode_one_image(image, raster, encode_error);
                }, [&] { return io.is_cancelled(); }, rows, error)) return false;
        std::lock_guard<std::mutex> lock(images.stream_mutex_);
        images.materialized_ = std::move(rows);
        images.ready_ = images.materialized_.size();
        return true;
    } catch (const std::bad_alloc &) {
        error = "image materialization allocation failed";
        return false;
    }
}

// The whole model is already on one GPU: load the projector next to it and
// check that the image scratch still fits.
bool DeepSeek4Backend::init_single_gpu_vision() {
    if (cfg_.mmproj_path.empty()) return true;
    if (lazy_vision_) {
        if (!validate_vision_image_biases()) return false;
        vision_backend_workspace_bytes_.store(vision::detail::hip_bias_workspace(backend_));
        std::string error;
        if (!vision::VisionRuntime::validate_artifact(cfg_.mmproj_path, w_.n_embd, w_.n_vocab, error)) {
            std::fprintf(stderr, "[deepseek4] vision artifact rejected: %s\n", error.c_str());
            return false;
        }
        image_capable_ = true;
        return true; // Metadata only: text requests keep all encoder memory free.
    }
    if (!load_vision()) return false;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    hipDeviceProp_t properties{};
    if (hipGetDeviceProperties(&properties, cfg_.device.gpu) != hipSuccess) {
        std::fprintf(stderr, "[deepseek4] cannot classify the image owner's memory domain\n");
        return false;
    }
    vision::ImageAdmissionReserves reserves;
    reserves.primary_domain = properties.integrated || std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY")
        ? vision::ImageMemoryDomain::HostShared : vision::ImageMemoryDomain::Dedicated;
    reserves.primary_future_bytes = estimate_ds4_cache_bytes(w_, cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192) +
        (vision_backend_ ? 0 : vision::SCRATCH_RESERVATION) + 256ULL * 1024 * 1024;
    uint64_t free_bytes = 0;
    std::string error;
    const bool admitted = vision::check_deepseek4_image_single_gpu_admission(
        backend_, reserves.primary_domain, reserves.primary_future_bytes, free_bytes, error);
    std::fprintf(stderr, "[deepseek4] image memory admission (one GPU): required/free=%.3f/%.3f GiB result=%s\n",
                 gib(reserves.primary_future_bytes), gib(free_bytes), admitted ? "admitted" : error.c_str());
    if (!admitted) return false;
    image_reserves_ = reserves;
    return true;
#else
    return false;
#endif
}

// Called only by the serialized inference owner. Encoded rows are request-owned,
// so residency is needed during encoding, not for the lifetime of image KV.
bool DeepSeek4Backend::ensure_vision_loaded(std::string & error) {
    // A bound adaptive encoder allocates through the mandatory bank. External
    // reservation cannot substitute for an absent image-phase bank proof.
    if(mandatory_workspace_bound_ &&
            (cfg_.mmproj_gpu<0 || cfg_.mmproj_gpu==cfg_.device.gpu) &&
            w_.admitted_vision_workspace_bytes<DS41_VISION_WORKSPACE_BYTES) {
        error="vision encoder requires a complete admitted image workspace before loading";
        return false;
    }
    if (vision_) {
        vision_last_used_ = std::chrono::steady_clock::now();
        return true;
    }
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    auto registry = w_.adaptive_runtime;
    struct LoadingScope {bool &flag;~LoadingScope(){flag=false;}};
    vision_load_inflight_=true;
    LoadingScope loading{vision_load_inflight_};
    bool transition = false;
    try {
        cancel_sequence_quality(); // Owner-held private leases cannot drain themselves.
        ggml_backend_synchronize(backend_);
        if (registry) {
            // Covers BF16 weights, bounded encoder arena and library workspace.
            // The same-device encoder uses bank tickets for weights and scratch.
            // Its planned bank reserve already protects those physical bytes;
            // adding them as a future external owner would double-charge them.
            const bool bank_admitted = mandatory_workspace_bound_ &&
                w_.admitted_vision_workspace_bytes >= DS41_VISION_WORKSPACE_BYTES &&
                (cfg_.mmproj_gpu < 0 || cfg_.mmproj_gpu == cfg_.device.gpu);
            registry->begin_optional_owner_control_transition(bank_admitted ? 0 : (4ull << 30));
            transition = true;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (!registry->mtp_transition_quiescent()) {
                if (std::chrono::steady_clock::now() >= deadline)
                    throw std::runtime_error("vision allocation could not drain maintenance owners");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
            registry->prepare_optional_materialization();
        }
        if (!load_vision()) throw std::runtime_error("vision encoder load failed");
        if (transition) registry->finish_optional_owner_control_transition();
        transition = false;
        vision_resident_bytes_.store(vision_->weight_bytes());
        ++vision_loads_;
        vision_last_used_ = std::chrono::steady_clock::now();
        return true;
    } catch (const std::exception & exception) {
        error = exception.what();
        // Failed construction may already have submitted copies. Retire both
        // owners before dropping any successfully published weight buffers.
        ggml_backend_synchronize(vision_backend_ ? vision_backend_ : backend_);
        vision_.reset();
        if (transition) {
            try { registry->finish_optional_owner_control_transition(); }
            catch (...) { registry->poison_inference(); }
        }
        return false;
    }
#else
    error = "on-demand vision requires HIP";
    return false;
#endif
}

bool DeepSeek4Backend::maintain_vision_residency() {
    if (!lazy_vision_ || !vision_) return false;
    const bool expired = std::chrono::steady_clock::now() - vision_last_used_ >= std::chrono::seconds(60);
    bool pressure = false;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (w_.adaptive_runtime) pressure = w_.adaptive_runtime->maintenance_snapshot().memory_decision.severe;
#endif
    if (!expired && !pressure) return false;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    auto registry = w_.adaptive_runtime;
    bool transition = false;
    try {
        cancel_sequence_quality(); // Retire same-owner private buffers before the gate.
        ggml_backend_synchronize(backend_);
        if (vision_backend_) ggml_backend_synchronize(vision_backend_);
        if (registry) {
            registry->begin_optional_owner_control_transition(0);
            transition = true;
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
            while (!registry->mtp_transition_quiescent()) {
                if (std::chrono::steady_clock::now() >= deadline)
                    throw std::runtime_error("vision retirement could not drain maintenance owners");
                std::this_thread::sleep_for(std::chrono::milliseconds(1));
            }
        }
        release_vision();
        if (transition) registry->finish_optional_owner_control_transition();
        transition = false;
        vision_resident_bytes_.store(0);
        ++vision_unloads_;
        std::fprintf(stderr, "[deepseek4] released idle vision encoder (%s)\n", pressure ? "memory pressure" : "idle");
    } catch (const std::exception & error) {
        // Retain weights if drain failed. A failed finish cannot reopen serving
        // using a stale physical-memory epoch; fail closed until teardown.
        if (transition) {
            try { registry->finish_optional_owner_control_transition(); }
            catch (...) { registry->poison_inference(); }
        }
        std::fprintf(stderr, "[deepseek4] vision retirement failed: %s\n", error.what());
        return false;
    }
#else
    return false;
#endif
    return true;
}

bool DeepSeek4Backend::validate_vision_image_biases() {
    // The projector checks the decoder's width and vocabulary when it loads.
    // Here: every layer carries a finite F32[n_expert] image router bias.
    std::vector<float> values(size_t(w_.n_expert));
    for (const auto & layer : w_.layers) {
        const auto bias = layer.ffn_gate_bias_vl;
        if (!bias || bias->type != GGML_TYPE_F32 || bias->ne[0] != w_.n_expert ||
            ggml_nelements(bias) != w_.n_expert) {
            std::fprintf(stderr, "[deepseek4] --mmproj requires one F32[n_expert] image router bias per layer\n");
            return false;
        }
        ggml_backend_tensor_get(bias, values.data(), 0, values.size() * sizeof(float));
        if (!std::all_of(values.begin(), values.end(), [](float v) { return std::isfinite(v); })) {
            std::fprintf(stderr, "[deepseek4] nonfinite image router bias\n");
            return false;
        }
    }
    return true;
}

bool DeepSeek4Backend::load_vision() {
    if (cfg_.mmproj_path.empty()) return true;
    if (!validate_vision_image_biases()) return false;
    if (cfg_.mmproj_gpu >= 0 && cfg_.mmproj_gpu != cfg_.device.gpu && !vision_backend_) {
        // The encoder only hands host rows to the decoder, so it can run on a
        // faster idle GPU (an R9700 next to a Strix Halo holding the model).
        vision_backend_ = ggml_backend_cuda_init(cfg_.mmproj_gpu);
        size_t free_bytes = 0, total_bytes = 0;
        if (vision_backend_) {
            ggml_backend_dev_memory(ggml_backend_get_device(vision_backend_), &free_bytes, &total_bytes);
        }
        if (!vision_backend_ || !vision::detail::hip_bias_workspace(vision_backend_) ||
            free_bytes < vision::SCRATCH_RESERVATION + 2ULL * 1024 * 1024 * 1024) {
            std::fprintf(stderr, "[deepseek4] --mmproj-device hip:%d is unavailable, lacks the DS4V "
                                 "vision ops, or has under 4 GiB free\n", cfg_.mmproj_gpu);
            return false;
        }
    }
    ggml_backend_t vision_owner = vision_backend_ ? vision_backend_ : backend_;
    auto runtime = std::make_unique<vision::VisionRuntime>();
    std::string error;
    if (!runtime->load(cfg_.mmproj_path, vision_owner, w_.n_embd, w_.n_vocab, error)) {
        std::fprintf(stderr, "[deepseek4] projector load failed: %s\n", error.c_str());
        return false;
    }
    std::fprintf(stderr,
        "[deepseek4] vision weights=%.3f GiB scratch reservation=%.3f GiB on %s\n",
        gib(runtime->weight_bytes()), gib(vision::SCRATCH_RESERVATION),
        vision_backend_ ? "the --mmproj-device GPU" : "the target GPU, before expert placement");
    vision::ImageSentinels sentinels;
    if (!runtime->sentinel(vision::Sentinel::Start, sentinels.start, error) ||
        !runtime->sentinel(vision::Sentinel::Pad, sentinels.pad, error) ||
        !runtime->sentinel(vision::Sentinel::Newline, sentinels.newline, error) ||
        !runtime->sentinel(vision::Sentinel::End, sentinels.end, error)) {
        std::fprintf(stderr, "[deepseek4] projector sentinels unavailable: %s\n", error.c_str());
        return false;
    }
    image_sentinels_ = std::move(sentinels);
    vision_ = std::move(runtime);
    return true;
}

bool DeepSeek4Backend::requires_monolithic_model() const {
    return cfg_.paged_attention || cfg_.fused_decode ||
           cfg_.fused_verify_f16_kv ||
           prefill_attention_mode_is_approximate(cfg_.prefill_mode);
}

// DeepSeek V4.1 runs with dense attention over its shared compressed caches
// on the host hyper-connection paths, the fused whole-model graph (decode and
// DSpark verify) and paged concurrent serving. The paths below do not
// implement its cache sharing or staggered pre-mix yet, so refuse them
// instead of silently producing wrong tokens.
bool DeepSeek4Backend::validate_model_features() const {
    if (!w_.hc_staggered_pre) return true;
    const char * unsupported = nullptr;
#if !defined(LUCE_BACKEND_HIP) && !defined(GGML_USE_HIP)
    // Qualified on ROCm only: on CUDA the candidate-block selection (past
    // 16,384 compressed rows) does not match the reference yet.
    unsupported = "a CUDA build (V4.1 is qualified on ROCm)";
#endif
    if (cfg_.fused_decode || env_flag_enabled("LUCE_DS4_FUSED_DECODE")) {
        unsupported = "fused decode";
    } else if (cfg_.fused_verify_f16_kv) {
        unsupported = "the fused verifier's F16 K/V";
    } else if (cfg_.device.is_layer_split()) {
        unsupported = "layer split";
    } else if (!cfg_.mmproj_path.empty() && !lazy_vision_) {
        unsupported = "--mmproj outside adaptive paged serving";
    }
    if (!w_.protected_experts.empty() && !w_.moe_hybrid) {
        std::fprintf(stderr, "[deepseek4] --ds4-protected-experts applies on the host routing of the "
                     "hybrid expert tier; this model is fully resident\n");
        return false;
    }
    if (unsupported) {
        std::fprintf(stderr, "[deepseek4] %s is not implemented for %s (see server/docs/DS41.md)\n",
                     unsupported, w_.arch.c_str());
        return false;
    }
    // Paged V4.1 serving is qualified with the default expert-owner kernels
    // only: with these switches it has faulted the GPU (see DS41.md, known
    // limits), so refuse them until that is understood.
    if (cfg_.paged_attention) {
        if (const char * name = ds41_paged_unqualified_kernel_switch(env_flag_enabled)) {
            std::fprintf(stderr, "[deepseek4] %s is not qualified with paged serving of %s "
                         "(see server/docs/DS41.md); unset it or drop --paged-attention\n",
                         name, w_.arch.c_str());
            return false;
        }
    }
    return true;
}

// Opens the Engram tables of a V4.1 model: every forward path then applies
// the n-gram memory at the Engram layers (deepseek4_engram.h).
bool DeepSeek4Backend::init_engram() {
    w_.engram_runtime.reset();
    if (!w_.engram.present()) return true;
    auto runtime = std::make_shared<DeepSeek4EngramRuntime>();
    std::string err;
    if (!runtime->init(w_, cfg_.model_path, &err)) {
        std::fprintf(stderr, "[deepseek4] %s\n", err.c_str());
        return false;
    }
    w_.engram_runtime = std::move(runtime);
    return true;
}

// ─── Routing adjustments and explicit expert ownership ─────────────────

// Reads --ds4-router-bias (raw little-endian f32 [n_layer][n_expert]) and
// --ds4-protected-experts ({"<layer>": [expert ids], ...}) into the weights.
bool DeepSeek4Backend::load_routing_adjustments() {
    const size_t n = (size_t) w_.n_layer * (size_t) w_.n_expert;
    w_.router_bias_delta.clear();
    w_.protected_experts.clear();
    if (!cfg_.router_bias_path.empty()) {
        std::ifstream f(cfg_.router_bias_path, std::ios::binary | std::ios::ate);
        if (!f || (size_t) f.tellg() != n * sizeof(float)) {
            std::fprintf(stderr, "[deepseek4] router bias %s must hold %zu f32 values ([%d][%d])\n",
                         cfg_.router_bias_path.c_str(), n, w_.n_layer, w_.n_expert);
            return false;
        }
        w_.router_bias_delta.resize(n);
        f.seekg(0);
        f.read(reinterpret_cast<char *>(w_.router_bias_delta.data()), (std::streamsize) (n * sizeof(float)));
        if (!f) return false;
        for (float v : w_.router_bias_delta) {
            if (!std::isfinite(v)) {
                std::fprintf(stderr, "[deepseek4] router bias %s holds a non-finite value\n",
                             cfg_.router_bias_path.c_str());
                return false;
            }
        }
    }
    if (!cfg_.protected_experts_path.empty()) {
        std::ifstream f(cfg_.protected_experts_path);
        nlohmann::json j;
        try {
            f >> j;
        } catch (const std::exception & ex) {
            std::fprintf(stderr, "[deepseek4] protected experts %s: %s\n",
                         cfg_.protected_experts_path.c_str(), ex.what());
            return false;
        }
        if (!j.is_object()) {
            std::fprintf(stderr, "[deepseek4] protected experts %s: expected an object of layer -> experts\n",
                         cfg_.protected_experts_path.c_str());
            return false;
        }
        w_.protected_experts.assign(n, 0);
        for (auto it = j.begin(); it != j.end(); ++it) {
            int layer = -1;
            const std::string & key = it.key();
            const auto parsed = std::from_chars(key.data(), key.data() + key.size(), layer);
            if (parsed.ec != std::errc() || parsed.ptr != key.data() + key.size() ||
                layer < 0 || layer >= w_.n_layer || !it.value().is_array()) {
                std::fprintf(stderr, "[deepseek4] protected experts: bad layer entry \"%s\"\n", key.c_str());
                return false;
            }
            for (const auto & e : it.value()) {
                const int expert = e.is_number_integer() ? e.get<int>() : -1;
                if (expert < 0 || expert >= w_.n_expert) {
                    std::fprintf(stderr, "[deepseek4] protected experts: bad expert in layer %d\n", layer);
                    return false;
                }
                w_.protected_experts[(size_t) layer * (size_t) w_.n_expert + (size_t) expert] = 1;
            }
        }
    }
    return true;
}

// Device routing keeps a protected expert exactly as host routing does
// (ds4_select_routed_experts): per layer it needs the selection bias without
// the router bias delta and the protected mask on the device.
bool DeepSeek4Backend::upload_protected_routing() {
    if (w_.protected_experts.empty() || w_.router_bias_delta.empty()) return true;
    const ggml_init_params params{3 * (size_t) w_.n_layer * ggml_tensor_overhead(), nullptr, true};
    w_.routing_ctx = ggml_init(params);
    if (!w_.routing_ctx) return false;
    for (DeepSeek4Layer & L : w_.layers) {
        L.native_selection_bias = ggml_new_tensor_1d(w_.routing_ctx, GGML_TYPE_F32, w_.n_expert);
        L.protected_mask = ggml_new_tensor_1d(w_.routing_ctx, GGML_TYPE_I32, w_.n_expert);
        L.router_bias_delta_dev = ggml_new_tensor_1d(w_.routing_ctx, GGML_TYPE_F32, w_.n_expert);
    }
    w_.routing_buf = ggml_backend_alloc_ctx_tensors(w_.routing_ctx, backend_);
    if (!w_.routing_buf) {
        std::fprintf(stderr, "[deepseek4] failed to allocate the protected routing tables\n");
        return false;
    }
    std::vector<float> bias((size_t) w_.n_expert);
    std::vector<int32_t> mask((size_t) w_.n_expert);
    for (int il = 0; il < w_.n_layer; ++il) {
        DeepSeek4Layer & L = w_.layers[(size_t) il];
        const size_t row = (size_t) il * (size_t) w_.n_expert;
        ggml_backend_tensor_get(L.ffn_exp_probs_b, bias.data(), 0, sizeof(float) * bias.size());
        for (int e = 0; e < w_.n_expert; ++e) {
            bias[(size_t) e] -= w_.router_bias_delta[row + (size_t) e];
            mask[(size_t) e] = w_.protected_experts[row + (size_t) e];
        }
        ggml_backend_tensor_set(L.native_selection_bias, bias.data(), 0, sizeof(float) * bias.size());
        ggml_backend_tensor_set(L.protected_mask, mask.data(), 0, sizeof(int32_t) * mask.size());
        ggml_backend_tensor_set(L.router_bias_delta_dev, w_.router_bias_delta.data() + row, 0,
                                sizeof(float) * (size_t) w_.n_expert);
    }
    return true;
}

// Adds the router bias delta to every layer's selection bias once, so routing
// pays nothing per token. Mixing weights are unaffected (they never read it).
bool DeepSeek4Backend::apply_routing_adjustments() {
    if (!load_routing_adjustments()) return false;
    if (!w_.router_bias_delta.empty()) {
        std::vector<float> bias((size_t) w_.n_expert);
        for (int il = 0; il < w_.n_layer; ++il) {
            ggml_tensor * t = w_.layers[(size_t) il].ffn_exp_probs_b;
            if (!t || t->type != GGML_TYPE_F32 || ggml_nelements(t) != w_.n_expert) {
                std::fprintf(stderr, "[deepseek4] layer %d has no F32 selection bias for --ds4-router-bias\n", il);
                return false;
            }
            ggml_backend_tensor_get(t, bias.data(), 0, sizeof(float) * bias.size());
            for (int e = 0; e < w_.n_expert; ++e) {
                bias[(size_t) e] += w_.router_bias_delta[(size_t) il * (size_t) w_.n_expert + (size_t) e];
            }
            ggml_backend_tensor_set(t, bias.data(), 0, sizeof(float) * bias.size());
        }
    }
    if (!upload_protected_routing()) return false;
    // Host routing reads a selection bias per layer and token; keep a copy.
    w_.selection_bias_host.clear();
    const bool f32_biases = std::all_of(w_.layers.begin(), w_.layers.end(), [&](const DeepSeek4Layer & L) {
        return L.ffn_exp_probs_b && L.ffn_exp_probs_b->type == GGML_TYPE_F32 &&
               ggml_nelements(L.ffn_exp_probs_b) == w_.n_expert;
    });
    if (f32_biases && !w_.layers.empty()) {
        w_.selection_bias_host.resize((size_t) w_.n_layer * (size_t) w_.n_expert);
        for (int il = 0; il < w_.n_layer; ++il) {
            ggml_backend_tensor_get(w_.layers[(size_t) il].ffn_exp_probs_b,
                                    w_.selection_bias_host.data() + (size_t) il * (size_t) w_.n_expert,
                                    0, sizeof(float) * (size_t) w_.n_expert);
        }
    }
    if (!w_.router_bias_delta.empty() || !w_.protected_experts.empty()) {
        std::fprintf(stderr, "[deepseek4] routing: router bias %s, %d protected experts\n",
                     w_.router_bias_delta.empty() ? "off" : cfg_.router_bias_path.c_str(),
                     (int) std::count(w_.protected_experts.begin(), w_.protected_experts.end(), 1));
    }
    return true;
}

// Host RAM kept free of the locked expert tier: the OS and this process's
// own host buffers (a layer-major pass keeps its HC state and embeddings,
// (n_hc + 1) * n_embd floats per token of at most one pass span, on the host).
static uint64_t ds4_host_reserve_bytes(const DeepSeek4Weights & w, int max_ctx) {
    const int span = std::min(std::max(0, max_ctx), DS4_LAYER_MAJOR_PROMPT_SPAN);
    return (5ULL << 30) + (uint64_t) span * (uint64_t) (w.n_hc + 1) * (uint64_t) w.n_embd * sizeof(float);
}

// The streamed expert cache an integrated secondary keeps in its carve when
// its experts spill to host memory (the cache itself takes whatever the carve
// has left; see init_streamed_expert_tier).
static uint64_t ds4_stream_cache_request_bytes() {
    return (uint64_t) 4608 << 20;
}

// Replaces the uniform hot set with an explicit three-tier ownership: the
// placement file (or the uniform placement when only protected experts are
// given), protected experts pinned to the primary, fitted to the primary
// budget (what the uniform placement spends) and the secondary device.
bool DeepSeek4Backend::apply_expert_ownership(bool secondary_owner, int secondary_gpu,
                                              MoeHybridConfig & hybrid_cfg) {
    if (!load_routing_adjustments()) return false;
    if (cfg_.expert_placement_path.empty() && w_.protected_experts.empty()) return true;

    std::vector<uint64_t> expert_bytes((size_t) w_.n_layer);
    for (int il = 0; il < w_.n_layer; ++il) {
        const DeepSeek4Layer & L = w_.layers[(size_t) il];
        expert_bytes[(size_t) il] = (ggml_nbytes(L.ffn_gate_exps) + ggml_nbytes(L.ffn_up_exps) +
                                     ggml_nbytes(L.ffn_down_exps)) / (uint64_t) w_.n_expert;
    }
    uint64_t primary_budget = 0;
    for (int il = 0; il < w_.n_layer; ++il) {
        primary_budget += expert_bytes[(size_t) il] * (uint64_t) moe_placement_.hot_counts[(size_t) il];
    }
    uint64_t secondary_budget = 0;
    if (secondary_owner) {
        size_t free_bytes = 0, total_bytes = 0;
        ggml_backend_dev_memory(ggml_backend_get_device(expert_backend_), &free_bytes, &total_bytes);
        uint64_t carve_reserve = 4ULL << 30;   // compute buffers on the secondary
        uint64_t host_bytes = 0;
        if (secondary_gpu >= 0) {
            // An integrated secondary also holds experts in locked host memory
            // past its carve. The carve keeps the streamed expert cache, the
            // headroom and a margin for the buffers allocated after the experts.
            carve_reserve = ds4_device_headroom_bytes(secondary_gpu) + ds4_stream_cache_request_bytes() +
                            (1ULL << 30);
            const uint64_t avail = host_available_bytes();
            const uint64_t keep = ds4_host_reserve_bytes(w_, cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192);
            const uint64_t host_want = avail > keep ? avail - keep : 0;
            host_bytes = ggml_backend_cuda_set_host_spill(secondary_gpu, carve_reserve, host_want);
            if (host_bytes + (1ULL << 30) < host_want) {
                std::fprintf(stderr, "[deepseek4] device %d: only %.2f of %.2f GiB of host memory can be locked "
                             "(RLIMIT_MEMLOCK); the rest of these experts stream from the drive. Run as a "
                             "service with LimitMEMLOCK=infinity (or as root), or raise `ulimit -l`.\n",
                             secondary_gpu, host_bytes / 1073741824.0, host_want / 1073741824.0);
            }
            if (host_bytes > 0) {
                std::fprintf(stderr, "[deepseek4] device %d: experts past the carve (keeping %.2f GiB free) "
                             "go to locked host memory, up to %.2f GiB (%.2f GiB available, %.2f GiB kept)\n",
                             secondary_gpu, carve_reserve / 1073741824.0, host_bytes / 1073741824.0,
                             avail / 1073741824.0, keep / 1073741824.0);
            }
        }
        const uint64_t capacity = (free_bytes > carve_reserve ? free_bytes - carve_reserve : 0) + host_bytes;
        secondary_budget = capacity;
    }

    MoeExpertOwnership own;
    std::string err;
    if (!cfg_.expert_placement_path.empty()) {
        if (!MoeExpertOwnership::load_json(cfg_.expert_placement_path, w_.n_layer, w_.n_expert, own, &err)) {
            std::fprintf(stderr, "[deepseek4] %s\n", err.c_str());
            return false;
        }
    } else {
        own.init(w_.n_layer, w_.n_expert,
                 secondary_owner ? MoeExpertOwnership::Secondary : MoeExpertOwnership::Stream);
        for (int il = 0; il < w_.n_layer; ++il) {
            for (int32_t e : moe_placement_.hot_expert_ids[(size_t) il]) {
                own.set(il, e, MoeExpertOwnership::Primary);
            }
        }
    }
    // Cluster rank: the rank map (--cluster-expert-placement) decides which
    // rank evaluates each expert; this rank's tiers hold only its own share.
    // Every other expert stays out of all tiers (never resident, never
    // streamed) and its routes are masked before the owners run.
    std::vector<std::vector<int32_t>> foreign((size_t) w_.n_layer);
    if (cluster_) {
        for (int il = 0; il < w_.n_layer; ++il) {
            for (int e = 0; e < w_.n_expert; ++e) {
                const size_t i = (size_t) il * (size_t) w_.n_expert + (size_t) e;
                const bool here = ds4_cluster_resident(*cluster_, il, e);
                const bool marked_remote = !own.remote.empty() && own.remote[i];
                if (here && marked_remote) {
                    std::fprintf(stderr, "[deepseek4-cluster] %s marks layer %d expert %d remote, "
                                 "but the rank map gives it to rank %d\n",
                                 cfg_.expert_placement_path.c_str(), il, e, cluster_->rank());
                    return false;
                }
                if (here) {
                    if (own.at(il, e) == MoeExpertOwnership::Stream) own.set(il, e, MoeExpertOwnership::Secondary);
                } else {
                    own.set(il, e, MoeExpertOwnership::Stream);
                    foreign[(size_t) il].push_back(e);
                }
            }
        }
    }
    for (size_t i = 0; i < w_.protected_experts.size(); ++i) {
        const int il = (int) (i / (size_t) w_.n_expert), e = (int) (i % (size_t) w_.n_expert);
        if (cluster_ && !ds4_cluster_resident(*cluster_, il, e)) continue;
        if (w_.protected_experts[i]) own.pin_primary(il, e);
    }
    MoeHybridRoutingStats usage;
    const char * usage_path = ds4_usage_profile_path();
    const bool have_usage = usage_path && *usage_path && MoeHybridRoutingStats::load_csv(usage_path, usage, &err);
    if (!own.fit_budgets(expert_bytes, primary_budget, secondary_budget, have_usage ? &usage : nullptr, &err)) {
        std::fprintf(stderr, "[deepseek4] expert ownership: %s\n", err.c_str());
        return false;
    }

    if (cluster_) {
        // Nothing of this rank's share may stream: the streamed tier would
        // also serve the other rank's experts (and a rank's sparse model copy
        // holds none of them).
        int demoted = 0;
        for (int il = 0; il < w_.n_layer; ++il) {
            for (int e = 0; e < w_.n_expert; ++e) {
                if (ds4_cluster_resident(*cluster_, il, e) &&
                    own.at(il, e) == MoeExpertOwnership::Stream) ++demoted;
            }
        }
        if (demoted > 0) {
            std::fprintf(stderr, "[deepseek4-cluster] %d of this rank's experts do not fit its "
                                 "primary and secondary devices; lower LUCE_EXPERT_BUDGET_MB or "
                                 "--max-ctx, or give the rank fewer experts\n", demoted);
            return false;
        }
        hybrid_cfg.foreign_expert_ids = foreign;
    }
    moe_placement_.hot_expert_ids = own.expert_ids(MoeExpertOwnership::Primary);
    moe_placement_.total_hot = 0;
    for (int il = 0; il < w_.n_layer; ++il) {
        moe_placement_.hot_counts[(size_t) il] = (int) moe_placement_.hot_expert_ids[(size_t) il].size();
        moe_placement_.total_hot += moe_placement_.hot_counts[(size_t) il];
    }
    moe_decode_placement_ = {};
    if (secondary_owner) hybrid_cfg.cold_expert_ids = own.expert_ids(MoeExpertOwnership::Secondary);

    using O = MoeExpertOwnership;
    std::fprintf(stderr,
                 "[deepseek4] expert ownership: primary %d experts %.2f GiB (budget %.2f GiB), "
                 "secondary %d experts %.2f GiB (budget %.2f GiB), streamed %d experts %.2f GiB\n",
                 own.count(O::Primary), gib(own.bytes(O::Primary, expert_bytes)), gib(primary_budget),
                 own.count(O::Secondary), gib(own.bytes(O::Secondary, expert_bytes)), gib(secondary_budget),
                 own.count(O::Stream), gib(own.bytes(O::Stream, expert_bytes)));
    std::fprintf(stderr, "[deepseek4] expert ownership from %s; demotions ranked by %s\n",
                 cfg_.expert_placement_path.empty() ? "the uniform placement" : cfg_.expert_placement_path.c_str(),
                 have_usage ? usage_path : "layer balance");
    return true;
}

// One line per phase of a request: where its routed expert calls went and
// what the streamed ones cost (mmap read incl. SSD faults, upload, compute).
void DeepSeek4Backend::log_route_counts(const char * phase) {
    if (!moe_hybrid_) return;
    MoeHybridStorage::RouteCounts & c = moe_hybrid_->route_counts;
    const double total = (double) std::max<uint64_t>(1, c.total());
    const MoeHybridStreamEngine::Stats & st = stream_engine_.stats();
    const MoeStreamedExpertCache::Stats cs =
        expert_cache_.ready() ? expert_cache_.stats() : MoeStreamedExpertCache::Stats{};
    // The fused graph counts no host routes; its streamed loads still show.
    if ((c.total() > 0 || cs.experts > 0) && expert_cache_.ready()) {
        const double used = (double) std::max<uint64_t>(1, cs.experts);
        std::fprintf(stderr, "[deepseek4] %s routed calls: %" PRIu64 " primary %.1f%%, secondary %.1f%%, "
                     "streamed %.1f%%; streamed %" PRIu64 " experts, cache hit %.1f%% (prefetched %.1f%%, warm %.1f%%), "
                     "loaded %" PRIu64 " (%" PRIu64 " by prefetch) %.2f GiB: read %.0f ms, upload %.0f ms, "
                     "wait %.0f ms (%" PRIu64 " missed, %" PRIu64 " late), compute %.0f ms; "
                     "prefetch accuracy %.1f%% of %" PRIu64 "\n",
                     phase, c.total(), 100.0 * (double) c.primary / total,
                     100.0 * (double) c.secondary / total, 100.0 * (double) c.streamed / total,
                     cs.experts, 100.0 * (double) cs.hits / used, 100.0 * (double) cs.prefetch_hits / used,
                     100.0 * (double) cs.warm_hits / used,
                     cs.loads, cs.prefetched, gib(cs.bytes), cs.read_us / 1000.0, cs.upload_us / 1000.0,
                     cs.wait_us / 1000.0, cs.missed, cs.late, cs.compute_us / 1000.0,
                     100.0 * (double) cs.predicted_used / (double) std::max<uint64_t>(1, cs.predicted_of),
                     cs.predicted_of);
    } else if (c.total() > 0) {
        std::fprintf(stderr, "[deepseek4] %s routed calls: %" PRIu64 " primary %.1f%%, secondary %.1f%%, "
                     "streamed %.1f%%; streamed %" PRIu64 " experts %.2f GiB: read %.0f ms, upload %.0f ms, "
                     "compute %.0f ms\n",
                     phase, c.total(), 100.0 * (double) c.primary / total,
                     100.0 * (double) c.secondary / total, 100.0 * (double) c.streamed / total,
                     st.experts, gib(st.bytes), st.read_us / 1000.0, st.upload_us / 1000.0,
                     st.compute_us / 1000.0);
    }
    reset_route_counts();
    // Runtime allocations (graph caches, prefill scratch) must stay inside
    // the headroom the fit check left; report where each phase ends.
    if (moe_hybrid_) log_device_memory(phase);
}

void DeepSeek4Backend::reset_route_counts() {
    if (moe_hybrid_) moe_hybrid_->route_counts = {};
    stream_engine_.reset_stats();
    if (expert_cache_.ready()) expert_cache_.reset_stats();
}

bool DeepSeek4Backend::validate_prefill_mode() const {
    if (cfg_.prefill_mode == PrefillAttentionMode::Exact) {
        return true;
    }
    const PlacementBackend target_backend =
        cfg_.device.backend == PlacementBackend::Auto
            ? compiled_placement_backend()
            : cfg_.device.backend;
    if (target_backend != PlacementBackend::Hip ||
        cfg_.device.is_layer_split()) {
        std::fprintf(stderr,
            "[deepseek4] %s prefill requires a single HIP target\n",
            prefill_attention_mode_name(cfg_.prefill_mode));
        return false;
    }
    if (w_.moe_hybrid || moe_hybrid_) {
        std::fprintf(stderr,
            "[deepseek4] %s prefill using heterogeneous layer-major experts\n",
            prefill_attention_mode_name(cfg_.prefill_mode));
    }
    return true;
}

bool DeepSeek4Backend::load_model() {
    const PlacementBackend target_backend =
        cfg_.device.backend == PlacementBackend::Auto
            ? compiled_placement_backend()
            : cfg_.device.backend;

    // Paged concurrency, fused decode, and layer-major prefill normally require
    // monolithic expert residency. In-process heterogeneous TP is the explicit
    // exception: its fused graph owns a fixed expert split across two local GPU
    // backends, so forcing a full load would disable the requested placement
    // before the TP runtime can initialize. init() has already rejected paged
    // deployments outside the qualified R9700 + Strix Halo topology.
    const bool force_full = env_flag_enabled("LUCE_DS4_FORCE_FULL_LOAD");
    const bool heterogeneous_tp = env_flag_enabled("LUCE_DS4_MOE_TP");
    if (!cfg_.mmproj_path.empty()) {
        // Images run on one HIP GPU holding the whole model, or on two HIP GPUs
        // that split the experts in process. Both need batched sparse prefill.
        const auto tp = ds4_moe_tp_config(cfg_.device.gpu);
        const bool two_gpu_ok = tp.in_process && tp.backend_valid &&
            tp.secondary_backend == PlacementBackend::Hip &&
            tp.secondary_gpu != cfg_.device.gpu && !tp.all_on_secondary && !force_full;
        // Batched serving keeps exact prefill for text; its image admissions
        // prefill into a sparse staging cache instead.
        if (target_backend != PlacementBackend::Hip || cfg_.device.is_layer_split() ||
            (cfg_.prefill_mode != PrefillAttentionMode::Sparse && !cfg_.paged_attention) ||
            (tp.requested && !two_gpu_ok) ||
            env_flag_enabled("LUCE_DS4_DENSE_TP_MASK")) {
            std::fprintf(stderr, "[deepseek4] --mmproj requires a HIP target with --ds4-prefill sparse, "
                                 "on one GPU or with in-process expert owners on two distinct GPUs\n");
            return false;
        }
        if (cfg_.mmproj_gpu >= 0 && tp.requested) {
            std::fprintf(stderr, "[deepseek4] --mmproj-device is for the one-GPU layout; with two GPUs "
                                 "the encoder already runs on the primary\n");
            return false;
        }
        if (!vision::detail::hip_bias_workspace(backend_)) {
            std::fprintf(stderr, "[deepseek4] --mmproj needs the DS4V vision ops, which this build lacks "
                                 "(hipBLASLt was not found when ggml-hip was configured)\n");
            return false;
        }
    }
    const bool need_monolithic =
        requires_monolithic_model() && !heterogeneous_tp;
    if (target_backend == PlacementBackend::Hip &&
        (force_full || need_monolithic)) {
        // A fully resident model has no expert owners to place.
        if (!cfg_.expert_placement_path.empty()) {
            std::fprintf(stderr, "[deepseek4] --expert-placement needs the hybrid expert tier, "
                         "which this configuration loads fully resident; add --expert-device or "
                         "drop the placement\n");
            return false;
        }
        std::fprintf(stderr,
                     "[deepseek4] monolithic execution requested "
                     "(forced=%s, paged=%s, fused_decode=%s, "
                     "fused_verify_f16_kv=%s, prefill=%s)\n",
                     force_full ? "yes" : "no",
                     cfg_.paged_attention ? "on" : "off",
                     cfg_.fused_decode ? "on" : "off",
                     cfg_.fused_verify_f16_kv ? "on" : "off",
                     prefill_attention_mode_name(cfg_.prefill_mode));
        TargetLoadPlan full_plan;
        full_plan.ds41_hilo_policy = cfg_.ds41_hilo_policy;
        if (const char *catalog = std::getenv("LUCE_DS41_CHECKPOINT_CATALOG"))
            full_plan.ds41_checkpoint_catalog = catalog;
        full_plan.load_ds4_image_bias = !cfg_.mmproj_path.empty();
        full_plan.ds41_paged_workspace = cfg_.paged_attention;
        full_plan.ds41_workspace_context = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
        full_plan.ds41_workspace_slots = cfg_.max_concurrency;
        full_plan.ds41_requested_prefill_rows = cfg_.chunk;
        full_plan.ds41_workspace_pool_tokens = cfg_.kv_pool_tokens > 0 ? uint64_t(cfg_.kv_pool_tokens) : 0;
        const char *legacy_draft = std::getenv("LUCE_DS4_DRAFT");
        full_plan.ds41_startup_draft_path = !cfg_.draft_path.empty() ? cfg_.draft_path
            : (spec_requested_ && legacy_draft ? legacy_draft : "");
        full_plan.ds41_startup_mtp = !full_plan.ds41_startup_draft_path.empty();
        if(env_flag_enabled("LUCE_DS41_SHORT_CONTEXT_DIAGNOSTIC")) {
            if(cfg_.max_ctx<1 || cfg_.max_ctx>512 || cfg_.paged_attention || !cfg_.mmproj_path.empty()) {
                std::fprintf(stderr,"[deepseek4] short diagnostic profile requires text-only monolithic context1..512\n");
                return false;
            }
            full_plan.ds41_diagnostic_max_context=cfg_.max_ctx;
        }
        // Optional single-APU placement beyond its direct allocation budget.
        // Reuse the secondary-owner's locked noncoherent host mapping, scoped
        // to weight loading; later KV and scratch allocations remain native.
        const bool monolithic_host_spill = env_flag_enabled("LUCE_DS41_MONOLITHIC_HOST_SPILL");
        if (monolithic_host_spill) {
            if (std::getenv("LUCE_HIP_NO_AUTO_UMA") == nullptr ||
                std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
                std::fprintf(stderr, "[deepseek4] monolithic host spill requires LUCE_HIP_NO_AUTO_UMA=1 and no GGML_CUDA_ENABLE_UNIFIED_MEMORY\n");
                return false;
            }
            size_t reserve = (size_t)16 << 30;
            if (const char * value = std::getenv("LUCE_DS41_WEIGHT_HEADROOM_MB")) {
                char * end = nullptr;
                const unsigned long long mb = std::strtoull(value, &end, 10);
                if (!*value || value[0] == '-' || end == value || *end ||
                    mb < 4096 || mb > 65536) {
                    std::fprintf(stderr, "[deepseek4] LUCE_DS41_WEIGHT_HEADROOM_MB must be4096..65536\n");
                    return false;
                }
                reserve = (size_t)mb << 20;
            }
            const size_t available = host_available_bytes();
            std::fprintf(stderr, "[deepseek4] monolithic weight placement: %.1f MiB native scratch headroom\n",
                         reserve / 1048576.0);
            const size_t budget = available > reserve ? available - reserve : 0;
            if (!ggml_backend_cuda_set_host_spill(cfg_.device.gpu, reserve, budget)) {
                std::fprintf(stderr, "[deepseek4] monolithic locked-host placement unavailable\n");
                return false;
            }
        }
        const bool full_loaded = load_deepseek4_gguf_partial(cfg_.model_path, backend_, full_plan, w_);
        if (monolithic_host_spill) {
            ggml_backend_cuda_set_host_spill(cfg_.device.gpu, 0, 0);
            std::fprintf(stderr, "[deepseek4] monolithic weights in locked host memory: %.2f GiB\n",
                         ggml_backend_cuda_host_spill_bytes(cfg_.device.gpu) / 1073741824.0);
        }
        if (!full_loaded) {
            std::fprintf(stderr, "[deepseek4] model tensor load failed: %s\n", luce_last_error());
            if (prefill_attention_mode_is_approximate(cfg_.prefill_mode)) {
                std::fprintf(stderr,
                    "[deepseek4] monolithic HIP load required for %s prefill\n",
                    prefill_attention_mode_name(cfg_.prefill_mode));
                return false;
            }
            std::fprintf(stderr,
                         "[deepseek4] explicit HIP full-model load failed: %s\n",
                         cfg_.model_path.c_str());
            return false;
        }
        if (!init_single_gpu_vision()) return false;
    } else if (target_backend == PlacementBackend::Hip || heterogeneous_tp) {
        std::fprintf(stderr,
                     "[deepseek4] heterogeneous target detected; using hybrid expert load path\n");
        if (!init_hybrid_model()) {
            std::fprintf(
                stderr, "[deepseek4] hybrid mode failed: %s\n",
                cfg_.model_path.c_str());
            return false;
        }
    } else if (!load_deepseek4_gguf(cfg_.model_path, backend_, w_)) {
        std::fprintf(stderr, "[deepseek4] full model load failed, trying hybrid mode...\n");
        if (!init_hybrid_model()) {
            std::fprintf(
                stderr, "[deepseek4] hybrid mode also failed: %s\n",
                cfg_.model_path.c_str());
            return false;
        }
    }

    if (!deepseek4_init_binary_vocab(w_)) return false;

    if (cfg_.expert_top_k < 0 || cfg_.expert_top_k > w_.n_expert_used) {
        std::fprintf(stderr,
                     "[deepseek4] expert top-k must be in [0,%d], got %d\n",
                     w_.n_expert_used, cfg_.expert_top_k);
        return false;
    }
    if (w_.admitted_session_snapshot_bytes && !ensure_session_snapshot_quota()) {
        std::fprintf(stderr, "[deepseek4] admitted session quota initialization failed\n");
        return false;
    }
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (session_snapshot_quota_ && w_.adaptive_runtime)
        w_.adaptive_runtime->set_optional_workspace_loans(session_snapshot_quota_);
#endif
    w_.routed_expert_top_k = cfg_.expert_top_k;
    if (!moe_hybrid_) {
        w_.mixed_mmq_policy = gfx1151_mix_mmq_prefill_policy(
            cfg_.device.gpu, cfg_.prefill_mode);
    }
    std::fprintf(stderr, "[deepseek4] model-local mixed ROCmFP MMQ: %s\n",
                 w_.mixed_mmq_policy == GGML_MIXED_MMQ_ENABLED ? "enabled" :
                 w_.mixed_mmq_policy == GGML_MIXED_MMQ_DISABLED ? "disabled" :
                 "backend default");
    w_.fused_decode = cfg_.fused_decode && !moe_hybrid_;
    w_.fused_verify_f16_kv = (cfg_.fused_verify_f16_kv && !moe_hybrid_) ||
        (moe_hybrid_ && env_flag_enabled("LUCE_DS4_HYBRID_F16_VERIFY_KV"));
    if (moe_hybrid_ && w_.fused_verify_f16_kv) {
        std::fprintf(stderr, "[deepseek4] hybrid tier: F16 verify K/V on (LUCE_DS4_HYBRID_F16_VERIFY_KV)\n");
    }
    if (cfg_.fused_decode && moe_hybrid_) {
        std::fprintf(stderr,
                     "[deepseek4] fused decode unavailable with hybrid expert placement; "
                     "using layered decode\n");
    }
    if (cfg_.fused_verify_f16_kv && moe_hybrid_) {
        std::fprintf(stderr,
                     "[deepseek4] fused verifier F16 K/V unavailable with hybrid "
                     "expert placement; using F32 verifier attention\n");
    }
    return true;
}

bool DeepSeek4Backend::load_spec_drafter() {
    if (spec_draft_path_.empty()) return true;
    if(mandatory_no_receipt_profile_){std::fprintf(stderr,"[ds41-workspace] MTP load rejected by latched no-receipt workspace profile; restart with an explicitly unqualified MTP profile\n");return false;}
    if (parked_) {
        std::fprintf(stderr,
                     "[deepseek4] cannot load DSpark drafter while target is parked\n");
        return false;
    }

    try {
    if(spec_drafter_){
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        if(w_.adaptive_runtime && !w_.adaptive_runtime->resident_mtp_bytes()){
            if(cluster_ || moe_hybrid_ || (seq_engine_ && seq_engine_->has_active_requests()))
                throw std::runtime_error("retained adaptive MTP requires a quiescent local execution owner");
            if(backend_)ggml_backend_synchronize(backend_);
            if(spec_backend_)ggml_backend_synchronize(spec_backend_);
            AdaptiveMtpControl retained(w_.adaptive_runtime);
            if(!retained.drain())throw std::runtime_error("retained MTP maintenance drain timed out");
            retained.materialized(adaptive_mtp_weight_bytes(*spec_drafter_));
            retained.finish();
        }
#endif
        return true;
    }
    ggml_backend_t draft_backend = backend_;
    int draft_gpu = cfg_.device.gpu;
    const bool separate_draft_stream =
        env_flag_enabled("LUCE_DS4_DRAFT_SEPARATE_STREAM");
    PlacementBackend draft_kind = PlacementBackend::Auto;
    // server_main makes an explicit --draft-device concrete (auto:N included),
    // so an auto backend here means "not placed": environment, then target.
    if (cfg_.draft_device.backend != PlacementBackend::Auto) {
        draft_kind = cfg_.draft_device.backend;
        draft_gpu = cfg_.draft_device.gpu;
    } else {
        if (const char * gpu = std::getenv("LUCE_DS4_DRAFT_GPU")) {
            draft_gpu = std::max(0, std::atoi(gpu));
        }
        if (!ds4_draft_backend(draft_kind)) {
            std::fprintf(stderr,
                         "[deepseek4] invalid LUCE_DS4_DRAFT_BACKEND; "
                         "expected cuda or hip\n");
            return false;
        }
    }
    const PlacementBackend target_kind = placement_backend_of(backend_);
    if (draft_kind != target_kind || draft_gpu != cfg_.device.gpu ||
        separate_draft_stream) {
        std::string backend_error;
        spec_backend_ = init_placement_backend(
            draft_kind, draft_gpu, &backend_error);
        if (!spec_backend_) {
            std::fprintf(stderr,
                         "[deepseek4] failed to initialize DSpark %s:%d: %s\n",
                         placement_backend_name(draft_kind), draft_gpu,
                         backend_error.c_str());
            return false;
        }
        draft_backend = spec_backend_;
        const bool low_priority = separate_draft_stream &&
            env_flag_enabled("LUCE_DS4_DRAFT_LOW_PRIORITY");
        const bool priority_configured = low_priority &&
            backend_pair_capabilities(backend_, spec_backend_).same_runtime &&
            ggml_backend_cuda_set_low_priority_stream(spec_backend_);
        std::fprintf(stderr,
                     "[deepseek4] DSpark backend=%s:%d target=%s:%d "
                     "separate_stream=%d low_priority=%d\n",
                     placement_backend_name(draft_kind), draft_gpu,
                     placement_backend_name(target_kind), cfg_.device.gpu,
                     (int) separate_draft_stream,
                     (int) priority_configured);
    }

    const bool mapped_draft = env_flag_enabled("LUCE_DS41_MTP_HOST_MAPPED");
    if (mapped_draft && draft_backend != backend_) {
        std::fprintf(stderr,"[ds41-mtp] single-copy mapped weights require target backend; no separate stream/head clone\n");
        if(spec_backend_){ggml_backend_free(spec_backend_);spec_backend_=nullptr;}
        return false;
    }
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if(w_.adaptive_runtime && (cluster_ || moe_hybrid_))
        throw std::runtime_error("adaptive MTP transaction requires a local native execution owner");
    if(cfg_.paged_attention && (draft_backend!=backend_ ||
        (seq_engine_ && seq_engine_->has_active_requests())))
        throw std::runtime_error("paged MTP load requires the same backend and no live sequence owners");
    if(backend_)ggml_backend_synchronize(backend_);
    if(expert_backend_)ggml_backend_synchronize(expert_backend_);
    if(spec_backend_)ggml_backend_synchronize(spec_backend_);
    AdaptiveMtpControl mtp_control(w_.adaptive_runtime);
    if(!mtp_control.drain())throw std::runtime_error("MTP maintenance drain timed out; admission remains closed");
    if(w_.adaptive_runtime)w_.adaptive_runtime->prepare_mtp_materialization();
#endif
    auto free_draft=[](DSparkDrafter *draft){if(draft){free_deepseek4_dspark_drafter(*draft);delete draft;}};
    std::unique_ptr<DSparkDrafter,decltype(free_draft)> drafter(new DSparkDrafter,free_draft);
    // LUCE_CLUSTER_DRAFT_SPLIT=1 (two ranks, drafter beside the target): each
    // rank loads its half of the routed experts and drafts with its half of
    // the heads; the partial sums meet in the drafter graph's all-reduces.
    DSparkLoadSplit draft_split{};
    if (env_flag_enabled("LUCE_CLUSTER_DRAFT_SPLIT") && cluster_ && cluster_->cfg &&
        cluster_->cfg->size == 2) {
        if (draft_backend != backend_) {
            std::fprintf(stderr,
                         "[deepseek4] LUCE_CLUSTER_DRAFT_SPLIT needs the drafter on the "
                         "target GPU (no --draft-device); drafting whole\n");
        } else {
            draft_split.rank = cluster_->cfg->rank;
            draft_split.size = cluster_->cfg->size;
        }
    }
    // The bank is already bound and KV storage may be physical by this phase.
    // Keep its nominal capacity; avoid reserving those same bytes twice.
    const auto mtp_future_workspace = [this]() -> uint64_t {
        if (mandatory_workspace_provider_) {
            const auto s=mandatory_workspace_provider_->bank()->snapshot();
            const uint64_t remaining = luce::deepseek4::mtp_unallocated_workspace(s.capacity,s.physical);
            std::fprintf(stderr,
                "[ds41-mtp-admission] bank_capacity=%zu bank_physical=%zu bank_used=%zu "
                "bank_pending=%zu bank_prepaid=%zu bank_opaque=%zu future_workspace=%llu host_guard=%llu\n",
                s.capacity, s.physical, s.used, s.pending, s.prepaid, s.opaque,
                static_cast<unsigned long long>(remaining), 8ull << 30);
            return remaining;
        }
        return w_.admitted_workspace_capacity;
    };
    if (!load_deepseek4_dspark_drafter(
            spec_draft_path_, draft_backend, *drafter,
            draft_split.size > 1 ? &draft_split : nullptr,w_.admitted_diagnostic_max_context,mtp_future_workspace(),w_.admitted_workspace_capacity)) {
        std::fprintf(stderr, "[deepseek4] DSpark drafter load FAILED: %s\n",
                     deepseek4_dspark_last_error());
        if (spec_backend_) {
            ggml_backend_free(spec_backend_);
            spec_backend_ = nullptr;
        }
        return false;
    }

    if (spec_backend_ && !clone_deepseek4_dspark_heads(*drafter, backend_)) {
        std::fprintf(stderr,
                     "[deepseek4] failed to clone DSpark sampling heads to target GPU\n");
        free_deepseek4_dspark_drafter(*drafter);
        ggml_backend_free(spec_backend_);
        spec_backend_ = nullptr;
        return false;
    }

    if (drafter->split_size > 1) {
        drafter->cluster_rt = cluster_.get();
        std::fprintf(stderr,
                     "[deepseek4] DSpark split: rank %d of %d drafts with experts %d..%d of %d "
                     "and half the heads\n",
                     drafter->split_rank, drafter->split_size, drafter->expert_first,
                     drafter->expert_first + drafter->expert_local, drafter->core.n_expert);
    }
    const DSparkDrafter & d = *drafter;
    // A drafter is trained against one target: its hyper-connection rules
    // (the staggered pre-mix of V4.1) must match the target's.
    bool compatible = d.core.hc_staggered_pre == w_.hc_staggered_pre &&
                      d.core.n_embd == w_.n_embd &&
                      d.core.n_vocab == w_.n_vocab &&
                      d.vocab_size == w_.n_vocab &&
                      d.mask_token_id >= 0 && d.mask_token_id < w_.n_vocab &&
                      (int) d.capture_layer_ids.size() == d.n_target_layers;
    for (int layer : d.capture_layer_ids) {
        compatible = compatible && layer >= 0 && layer < w_.n_layer;
    }
    if (!compatible) {
        std::fprintf(stderr,
                     "[deepseek4] DSpark drafter is incompatible with target "
                     "(target %s embd/vocab/layers=%d/%d/%d, draft %s %d/%d)\n",
                     w_.arch.c_str(), w_.n_embd, w_.n_vocab, w_.n_layer,
                     d.core.arch.c_str(), d.core.n_embd, d.vocab_size);
        free_deepseek4_dspark_drafter(*drafter);
        if (spec_backend_) {
            ggml_backend_free(spec_backend_);
            spec_backend_ = nullptr;
        }
        return false;
    }

    drafter->flash_attention = placement_backend_of(draft_backend) == PlacementBackend::Hip;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if(w_.adaptive_runtime && cfg_.paged_attention) {
        // The paged target owns its bank-admitted journal/rollback arena.
        // Dense short-snapshot owners are neither allocated nor double booked.
        mtp_control.materialized(adaptive_mtp_weight_bytes(*drafter,w_.adaptive_runtime->future_mtp_reserve_bytes()));
    } else if(w_.adaptive_runtime){
        const size_t journal=w_.adaptive_runtime->owner_freeze_journal_bytes();
        const long page=::sysconf(_SC_PAGESIZE);
        if(page<=0 || journal>(8u<<20)-131072)throw std::runtime_error("MTP journal exceeds bounded pinned pool");
        const size_t pool_bytes=((journal+131072+(2u<<20)-1)/(2u<<20))*(2u<<20);
        constexpr size_t rollback_bytes=64u<<20;
        const uint64_t weights=adaptive_mtp_weight_bytes(*drafter);
        const uint64_t extra=pool_bytes+rollback_bytes;
        if(extra>(8ull<<30)-weights)throw std::runtime_error("MTP journal/short rollback do not fit 8GiB promise");
        const auto physical=LinuxPressureProbe{}.sample();
        const uint64_t remaining_workspace=mtp_future_workspace();
        const uint64_t required=luce::deepseek4::mtp_additional_admission(extra,8ull<<30,remaining_workspace);
        std::fprintf(stderr,"[ds41-mtp] journal_admission extra=%lluB unallocated_workspace=%lluB host_guard=8GiB available=%lluB\n",(unsigned long long)extra,(unsigned long long)remaining_workspace,(unsigned long long)std::min(physical.available,physical.cgroup_headroom));
        if(std::min(physical.available,physical.cgroup_headroom)<required)
            throw std::runtime_error("MTP pinned journal/rollback physical admission denied");
        auto pool=PinnedOwnerPool::create(pool_bytes);
        auto rollback=pinned_shared_owner<PinnedMtpRollback>(pool,rollback_bytes);
        drafter->adaptive_journal_data=journal?pool->resource()->allocate(journal,64):nullptr;
        drafter->adaptive_journal_owner=pool;
        drafter->adaptive_journal_bytes=journal;
        drafter->adaptive_short_rollback_allocator=[rollback](ggml_context *ctx){return rollback->allocate_context(ctx);};
        drafter->adaptive_pinned_workspace_bytes=extra;
        const uint64_t actual=adaptive_mtp_weight_bytes(*drafter);
        std::fprintf(stderr,"[ds41-mtp] pinned_journal=%zuB pool_charge=%zuB short_rollback=%zuB total_actual=%.6fGiB\n",journal,pool_bytes,rollback_bytes,actual/1073741824.);
        mtp_control.materialized(actual);
        std::fprintf(stderr,"[ds41-mtp] materialized=%lluB future_mtp=0 host_guard=8GiB no_double_promise=1\n",(unsigned long long)actual);
    }
#endif
    spec_drafter_.reset(drafter.release());
    spec_enabled_ = true;
    spec_drafter_parked_ = false;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    mtp_control.finish();
#endif
    std::fprintf(stderr, "[deepseek4] DSpark spec-decode ENABLED (drafter=%s)\n",
                 spec_draft_path_.c_str());
    return true;
    } catch(const std::exception &error) {
        std::fprintf(stderr,"[ds41-mtp] load transaction failed: %s\n",error.what());
        if(spec_backend_ && !spec_drafter_){ggml_backend_free(spec_backend_);spec_backend_=nullptr;}
        return false;
    }
}

// LUCE_DS4_DRAFT_SWAP with the drafter on the target GPU: mirror it and size
// the long-prompt chunk as if it were absent. A no-op without the switch,
// without a drafter on the target or without room for the pinned mirror;
// false only when the sizing fails.
bool DeepSeek4Backend::setup_draft_swap() {
    // Requests run one at a time here: paged (concurrent) serving loads no
    // drafter, so no other sequence can be decoding while it is swapped out.
    if (!env_flag_enabled("LUCE_DS4_DRAFT_SWAP") || cfg_.paged_attention || !spec_drafter_ ||
        !moe_hybrid_ || spec_drafter_->core.backend != backend_ || !draft_swap_prepare()) {
        return true;
    }
    DraftSwap & s = draft_swap_;
    s.cap_with = hybrid_prefill_chunk_cap_;
    hybrid_prefill_chunk_cap_ = 0;
    prefill_sizing_extra_free_ = s.size;
    const bool sized = size_hybrid_prefill_chunk();
    prefill_sizing_extra_free_ = 0;
    s.cap_without = hybrid_prefill_chunk_cap_;
    hybrid_prefill_chunk_cap_ = s.cap_with;
    if (!sized) return false;
    std::fprintf(stderr, "[deepseek4] draft swap: prefill chunk cap %d with the drafter, "
                 "%d with it swapped out (0 = uncapped)\n", s.cap_with, s.cap_without);
    return true;
}

bool DeepSeek4Backend::draft_swap_prepare() {
    DraftSwap & s = draft_swap_;
    if (s.host) return true;
    if (!spec_drafter_ || !spec_drafter_->core.buf || !spec_drafter_->core.ctx) return false;
    ggml_backend_buffer_t dev = spec_drafter_->core.buf;
    s.buft = ggml_backend_buffer_get_type(dev);
    s.usage = ggml_backend_buffer_get_usage(dev);
    s.size = ggml_backend_buffer_get_size(dev);
    s.host = ggml_backend_buft_alloc_buffer(ggml_backend_cuda_host_buffer_type(), s.size);
    if (!s.host) {
        std::fprintf(stderr, "[deepseek4] draft swap: pinned host mirror of %.2f GiB failed\n",
                     s.size / 1073741824.0);
        return false;
    }
    char * base = (char *) ggml_backend_buffer_get_base(dev);
    char * hbase = (char *) ggml_backend_buffer_get_base(s.host);
    for (ggml_tensor * t = ggml_get_first_tensor(spec_drafter_->core.ctx); t;
         t = ggml_get_next_tensor(spec_drafter_->core.ctx, t)) {
        if (t->buffer != dev || !t->data) continue;
        if (t->view_src) { s.views.push_back(t); continue; }
        const size_t off = (size_t) ((char *) t->data - base);
        ggml_backend_tensor_get(t, hbase + off, 0, ggml_nbytes(t));
        s.tensors.push_back({t, off});
    }
    std::fprintf(stderr, "[deepseek4] draft swap: %.2f GiB of DSpark weights mirrored in pinned "
                 "host memory (%zu tensors)\n", s.size / 1073741824.0, s.tensors.size());
    return true;
}

// Decoder SWA bounded replay (LUCE_DS41_DECODER_BOUNDED_REPLAY=1). The
// layers after the last kv source read the encoder only through that
// source's compressed rows plus a raw window of their own, so every prompt
// row runs the layers up to that source and only the final n_swa rows run
// the rest, their raw window floored at the first replay row. Not exact:
// V4.1 is trained to tolerate it (tech report, sec. 3.2.2).
int DeepSeek4Backend::bounded_replay_cut() const {
    static const bool requested = env_flag_enabled("LUCE_DS41_DECODER_BOUNDED_REPLAY");
    if (!requested) return -1;
    int cut = -1;
    for (int il = 0; il < w_.n_layer; ++il) {
        // The cut is the deepest layer any layer reads its compressed KV
        // from (V4.1: 20); the per-layer source flags may be unset.
        cut = std::max(cut, deepseek4_kv_source_layer(w_, il));
    }
    for (int il = cut + 1; cut >= 0 && il < w_.n_layer; ++il) {
        // Index sources after the cut (V4.1: 24-36) are fine: the cut layer
        // publishes every row; only an Engram layer past it disables replay.
        if (w_.layers[(size_t) il].engram_q) return -1;
    }
    return cut;
}

// Replay runs on the layer-range hybrid path's dense text prefill only, and
// only when the drafter captures layers past the cut: the replay tail runs
// the captured layers for the last rows alone.
bool DeepSeek4Backend::bounded_replay_runs(bool images) const {
    const int cut = bounded_replay_cut();
    if (cut < 0 || cut + 1 >= w_.n_layer || images || !moe_hybrid_ ||
        !(expert_runtime_.compute || expert_backend_) ||
        cache_.prefill_mode != PrefillAttentionMode::Dense) {
        return false;
    }
    if (spec_drafter_) {
        for (int il : spec_drafter_->capture_layer_ids) {
            if (il <= cut) return false;
        }
    }
    return true;
}

bool DeepSeek4Backend::draft_swap_out() {
    DraftSwap & s = draft_swap_;
    if (s.out || !s.host || !spec_drafter_ || !spec_drafter_->core.buf) return false;
    ggml_backend_synchronize(backend_);
    // Cached DSpark graphs point into the buffer: drop them, and bump the
    // drafter generation so none is reused after the swap-in.
    reset_deepseek4_dspark_runtime_cache();
    dspark_note_drafter_lifecycle();
    ggml_backend_buffer_free(spec_drafter_->core.buf);
    spec_drafter_->core.buf = nullptr;
    for (auto & e : s.tensors) { e.first->buffer = nullptr; e.first->data = nullptr; }
    for (ggml_tensor * v : s.views) { v->buffer = nullptr; v->data = nullptr; }
    s.out = true;
    return true;
}

bool DeepSeek4Backend::draft_swap_in() {
    DraftSwap & s = draft_swap_;
    if (!s.out) return true;
    const auto t0 = Clock::now();
    ggml_backend_buffer_t dev = ggml_backend_buft_alloc_buffer(s.buft, s.size);
    if (!dev) {
        std::fprintf(stderr, "[deepseek4] draft swap: device buffer of %.2f GiB unavailable\n",
                     s.size / 1073741824.0);
        return false;
    }
    ggml_backend_buffer_set_usage(dev, s.usage);
    char * base = (char *) ggml_backend_buffer_get_base(dev);
    const char * hbase = (const char *) ggml_backend_buffer_get_base(s.host);
    for (auto & e : s.tensors) {
        if (ggml_backend_tensor_alloc(dev, e.first, base + e.second) != GGML_STATUS_SUCCESS) {
            std::fprintf(stderr, "[deepseek4] draft swap: tensor placement failed\n");
            for (auto & placed : s.tensors) { placed.first->buffer = nullptr; placed.first->data = nullptr; }
            ggml_backend_buffer_free(dev);
            return false;
        }
        ggml_backend_tensor_set(e.first, hbase + e.second, 0, ggml_nbytes(e.first));
    }
    for (ggml_tensor * v : s.views) ggml_backend_view_init(v);
    spec_drafter_->core.buf = dev;
    s.out = false;
    reset_deepseek4_dspark_runtime_cache();
    dspark_note_drafter_lifecycle();
    std::fprintf(stderr, "[deepseek4] draft swap: DSpark weights restored in %.0f ms\n",
                 elapsed_s(t0) * 1000.0);
    return true;
}

// Forget the mirror before its drafter goes: its tensor pointers belong to
// that drafter's context.
void DeepSeek4Backend::draft_swap_release() {
    if (draft_swap_.host) ggml_backend_buffer_free(draft_swap_.host);
    draft_swap_ = DraftSwap{};
}

void DeepSeek4Backend::release_spec_drafter(bool mark_parked) {
    try {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if(w_.adaptive_runtime && (cluster_ || moe_hybrid_ ||
        (seq_engine_ && seq_engine_->has_active_requests())))
        throw std::runtime_error("adaptive MTP unload requires a quiescent local execution owner");
    if(backend_)ggml_backend_synchronize(backend_);
    if(expert_backend_)ggml_backend_synchronize(expert_backend_);
    if(spec_backend_)ggml_backend_synchronize(spec_backend_);
    AdaptiveMtpControl mtp_control(spec_drafter_?w_.adaptive_runtime:nullptr);
    if(!mtp_control.drain())throw std::runtime_error("MTP unload maintenance drain timed out; retaining draft weights");
    mtp_control.materialized(0); // Restore future8GiB BEFORE releasing actual storage.
#endif
    draft_swap_release();
    if (spec_drafter_) {
        free_deepseek4_dspark_drafter(*spec_drafter_);
    }
    spec_drafter_.reset();
    if (spec_backend_) {
        ggml_backend_free(spec_backend_);
        spec_backend_ = nullptr;
    }
    spec_enabled_ = false;
    spec_feat_window_.clear();
    spec_drafter_parked_ = mark_parked && !spec_draft_path_.empty();
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    mtp_control.finish(); // Fresh telemetry required after the physical free.
#endif
    } catch(const std::exception &error) {
        std::fprintf(stderr,"[ds41-mtp] unload failed closed; draft retained if still owned: %s\n",error.what());
    }
}

void DeepSeek4Backend::keep_spec_feature_tail(
        std::vector<float> & features, size_t max_rows) const {
    if (!spec_drafter_) return;
    const int feat_row = spec_drafter_->n_target_layers * w_.n_embd;
    if (feat_row <= 0 || features.size() % (size_t) feat_row != 0) {
        features.clear();
        return;
    }
    const size_t rows = features.size() / (size_t) feat_row;
    const size_t keep_rows = std::min(rows, max_rows);
    if (rows == keep_rows) return;
    const size_t keep_floats = keep_rows * (size_t) feat_row;
    const size_t drop_floats = features.size() - keep_floats;
    if (keep_floats > 0) {
        std::memmove(features.data(), features.data() + drop_floats,
                     keep_floats * sizeof(float));
    }
    features.resize(keep_floats);
}

int DeepSeek4Backend::capture_safe_prefill_tokens(
        int token_offset,
        int requested_tokens,
        int final_capture_from,
        bool batch_final_capture,
        bool snapshot_pending,
        int snapshot_capture_from,
        int snapshot_capture_to) {
    if (requested_tokens <= 0) return 0;

    int safe_tokens = requested_tokens;
    const auto split_at = [&](int boundary) {
        const int distance = boundary - token_offset;
        if (distance > 0 && distance < safe_tokens) {
            safe_tokens = distance;
        }
    };

    // A batched capture returns every requested row of its chunk, so only a
    // token-by-token capture splits at the capture windows.
    if (!batch_final_capture) {
        split_at(final_capture_from);
        if (snapshot_pending) {
            split_at(snapshot_capture_from);
            split_at(snapshot_capture_to);
        }
    }
    return safe_tokens;
}

bool DeepSeek4Backend::supports_batched_spec_feature_capture(
        bool hybrid,
        PrefillAttentionMode mode,
        int n_tokens) {
    if (mode == PrefillAttentionMode::Exact || n_tokens <= 4 ||
        n_tokens > DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS) {
        return false;
    }
    // The monolithic layer-major path reads only the requested token range.
    // Batched heterogeneous prefill returns every requested capture row; the
    // caller then retains the final/snapshot window. Hybrid prefill that runs
    // token by token never reaches here with more than one token.
    (void) hybrid;
    return true;
}

bool DeepSeek4Backend::init() {
    if (cfg_.ds41_hilo_policy == Ds41HiloPolicy::ExperimentalQ12Hilo &&
        (!cfg_.paged_attention || cfg_.max_concurrency != 4 || cfg_.draft_path.empty())) {
        std::fprintf(stderr,"[ds41-hilo] experimental_q12_hilo requires paged four-slot serving with an explicit draft\n");
        return false;
    }
    // Local paged DS41 uses per-slot target/draft state and bounded shared
    // execution scratch. Vision and distributed owners remain separate paths.
    const char * adaptive_mixed = std::getenv("LUCE_DS41_ADAPTIVE_MIXED_FFN");
    const bool adaptive_paged=cfg_.paged_attention && adaptive_mixed && std::strcmp(adaptive_mixed,"1")==0;
    lazy_vision_ = adaptive_paged && !cfg_.mmproj_path.empty();
    if(adaptive_paged && (cfg_.max_concurrency<1 || cfg_.max_concurrency>4 ||
        cfg_.cluster.enabled())) {
        std::fprintf(stderr,"[deepseek4] adaptive concurrent serving supports local AR/MTP, 1..4 slots; distributed execution is unsupported\n");
        return false;
    }
    if (cfg_.cluster.enabled() && !set_cluster(&cfg_.cluster, nullptr)) return false;
    // --draft selects DSpark directly; LUCE_DS4_SPEC + LUCE_DS4_DRAFT remain
    // the environment spelling of the same request.
    spec_requested_ = !cfg_.draft_path.empty() || env_flag_enabled("LUCE_DS4_SPEC");
    if (cfg_.paged_attention && spec_requested_ &&
        (cfg_.device.is_tensor_parallel() || !cfg_.expert_placement_path.empty() ||
         env_flag_enabled("LUCE_DS4_FULL_SNAP") || env_flag_enabled("LUCE_DS4_SPEC_REFERENCE_EXACT"))) {
        std::fprintf(stderr,"[deepseek4] paged MTP requires bounded local target rounds; full snapshots and distributed placement are unsupported\n");
        return false;
    }
    if (cfg_.paged_attention) {
        const PlacementBackend target_backend =
            cfg_.device.backend == PlacementBackend::Auto
                ? compiled_placement_backend() : cfg_.device.backend;
        const Ds4MoeTpConfig tp = ds4_moe_tp_config(cfg_.device.gpu);
        if (spec_requested_ && tp.requested) {
            std::fprintf(stderr,"[deepseek4] paged MTP does not support expert-parallel devices\n");
            return false;
        }
        if (target_backend != PlacementBackend::Hip) {
            std::fprintf(stderr,
                "[deepseek4] paged concurrency requires a local HIP target\n");
            return false;
        }
        if (!tp.requested) {
            if (!is_gfx_device(cfg_.device.gpu, "gfx1151")) {
                std::fprintf(stderr,
                    "[deepseek4] monolithic paged concurrency requires one "
                    "local Strix Halo (gfx1151) target\n");
                return false;
            }
        } else if (!tp.in_process || !tp.backend_valid ||
                   tp.secondary_backend != PlacementBackend::Hip) {
            std::fprintf(stderr,
                "[deepseek4] heterogeneous paged concurrency requires "
                "in-process HIP expert parallelism\n");
            return false;
        } else if (tp.secondary_gpu == cfg_.device.gpu ||
                   !is_gfx_device(cfg_.device.gpu, "gfx1201") ||
                   !is_gfx_device(tp.secondary_gpu, "gfx1151")) {
            std::fprintf(stderr,
                "[deepseek4] heterogeneous paged concurrency requires an "
                "R9700 (gfx1201) target and Strix Halo (gfx1151) secondary\n");
            return false;
        }
    }

    // Install the gfx1151 DSpark verifier profile first: the MMVQ crossover
    // below reads LUCE_DS4_Q5_VERIFY.
    if (!configure_gfx1151_dspark_verifier_defaults(cfg_.device.gpu, spec_requested_)) {
        return false;
    }
    // The shared MMVQ/MMQ crossover defaults to q=3 for NVIDIA. On gfx1151,
    // DSpark q=4 is faster through MMVQ. Keep AR and other devices unchanged,
    // and preserve LUCE_MMVQ_MAX_NCOLS as an explicit override.
    if (!configure_dspark_mmvq_defaults(cfg_.device.gpu, spec_requested_, cfg_.paged_attention)) {
        return false;
    }
    configure_gfx1151_paged_mmvq_default(cfg_.device.gpu, cfg_.paged_attention,
                                         spec_requested_);
    if (!configure_gfx1151_sparse_prefill_kernel_defaults(
            cfg_.device.gpu, cfg_.prefill_mode)) {
        return false;
    }
    configure_gfx1201_hybrid_sub_batch_default(cfg_.device.gpu);

    if (cfg_.paged_attention &&
        (cfg_.max_concurrency < 1 ||
         cfg_.max_concurrency > DEEPSEEK4_MAX_PAGED_SEQUENCES ||
         cfg_.device.is_layer_split() ||
         !ds41_paged_prefill_allowed(cfg_.prefill_mode,adaptive_paged) ||
         cfg_.fused_decode || cfg_.fused_verify_f16_kv ||
         env_flag_enabled("LUCE_DS4_FUSED_DECODE") ||
         (spec_requested_ && !adaptive_paged))) {
        std::fprintf(stderr,
            "[deepseek4] paged serving requires 1..%d local slots, exact/sparse "
            "or adaptive dense prefill, and local non-fused decode\n",
            DEEPSEEK4_MAX_PAGED_SEQUENCES);
        return false;
    }

    backend_ = ggml_backend_cuda_init(cfg_.device.gpu);
    if (!backend_) {
        std::fprintf(stderr, "[deepseek4] failed to create CUDA backend (gpu=%d)\n",
                     cfg_.device.gpu);
        return false;
    }

    snap_backend_ = ggml_backend_init_by_name("cpu", nullptr);

    if (!load_model() || !apply_routing_adjustments() || !init_engram()) {
        return false;
    }
    if (!validate_prefill_mode() || !validate_model_features()) {
        return false;
    }
    if (prefill_attention_mode_is_approximate(cfg_.prefill_mode)) {
        std::fprintf(stderr,
            "[deepseek4] warning: %s prefill is approximate and may change "
            "generated tokens; use --ds4-prefill exact for reference output\n",
            prefill_attention_mode_name(cfg_.prefill_mode));
    }

    if(!readmit_materialized_workspace() || !configure_mandatory_workspace())return false;
    const int max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
    if (cfg_.paged_attention) {
        const uint64_t requested = cfg_.kv_pool_tokens > 0
            ? (uint64_t)cfg_.kv_pool_tokens
            : (uint64_t)max_ctx * (uint64_t)cfg_.max_concurrency;
        uint32_t physical_blocks = 0;
        if (!plan_deepseek4_paged_pool_blocks(
                (uint32_t)max_ctx, (uint32_t)cfg_.max_concurrency,
                cfg_.kv_pool_tokens > 0 ? (uint64_t)cfg_.kv_pool_tokens : 0,
                physical_blocks)) return false;
        // The limit remains configured max_ctx, but physical KV begins at the
        // admitted operating history and grows under the serialized engine.
        if (adaptive_paged && w_.admitted_history_ceiling) {
            uint32_t initial_blocks = 0;
            if (!plan_deepseek4_paged_pool_blocks(
                    std::min<uint32_t>(max_ctx,w_.admitted_history_ceiling),
                    uint32_t(cfg_.max_concurrency),0,initial_blocks)) return false;
            physical_blocks = std::min(physical_blocks,initial_blocks);
        }
        if (!create_deepseek4_paged_cache(
                backend_, w_, (uint32_t)cfg_.max_concurrency,
                (uint32_t)max_ctx, physical_blocks, paged_cache_)) {
            std::fprintf(stderr,
                "[deepseek4] paged cache allocation failed (ctx=%d slots=%d "
                "requested_pool_tokens=%llu); reduce --max-ctx/--max-concurrency "
                "or set --kv-pool-tokens\n", max_ctx, cfg_.max_concurrency,
                (unsigned long long)requested);
            return false;
        }
        const bool stage_text = !adaptive_paged && cfg_.prefill_mode == PrefillAttentionMode::Sparse;
        if (vision_ || stage_text) {
            // Image admissions, and text prompts under --ds4-prefill sparse,
            // prefill on the single-request sparse path into their slot's
            // staging cache (slot 0 uses cache_), then copy it into the paged
            // slot. All of them are allocated now, so memory is committed at
            // startup rather than in the middle of a request.
            bool staged = create_deepseek4_cache(backend_, w_, max_ctx, cache_);
            image_staging_caches_.clear();
            for (int slot = 1; staged && slot < cfg_.max_concurrency; ++slot) {
                auto cache = std::make_unique<DeepSeek4Cache>();
                staged = create_deepseek4_cache(backend_, w_, max_ctx, *cache);
                if (staged) image_staging_caches_.push_back(std::move(cache));
            }
            if (!staged && vision_) {
                std::fprintf(stderr, "[deepseek4] image staging caches do not fit (%d x ctx=%d); "
                                     "reduce --max-ctx or --max-concurrency\n", cfg_.max_concurrency, max_ctx);
                return false;
            }
            if (!staged) {
                // Text staging is an optimization: keep serving without it.
                for (auto & cache : image_staging_caches_) free_deepseek4_cache(*cache);
                image_staging_caches_.clear();
                free_deepseek4_cache(cache_);  // paged text serving does not use it
                std::fprintf(stderr, "[deepseek4] staging caches do not fit (%d x ctx=%d): text prompts "
                                     "prefill in the batch\n", cfg_.max_concurrency, max_ctx);
            }
            text_staging_ = stage_text && staged;
            cache_.prefill_mode = PrefillAttentionMode::Sparse;
            if (staged) {
                std::fprintf(stderr, "[deepseek4] staged prefill (%s%s): %d slots, staging caches %.0f MB "
                                     "(ctx=%d each)\n", vision_ ? "images" : "",
                             text_staging_ ? (vision_ ? ", sparse text" : "sparse text") : "",
                             cfg_.max_concurrency,
                             double(estimate_ds4_cache_bytes(w_, max_ctx)) * cfg_.max_concurrency / (1024.0 * 1024.0),
                             max_ctx);
            }
        }
    } else {
        if (!create_deepseek4_cache(backend_, w_, max_ctx, cache_)) {
            std::fprintf(stderr, "[deepseek4] failed to allocate KV cache (ctx=%d)\n", max_ctx);
            return false;
        }
        cache_.prefill_mode = cfg_.prefill_mode;
    }

    if (env_flag_enabled("LUCE_DS4_MOE_TP") && !init_moe_tensor_parallel()) {
        return false;
    }
    if (cfg_.paged_attention && expert_runtime_.compute) {
        std::fprintf(stderr,
            "[deepseek4] paged serving cannot use the out-of-process expert "
            "compute callback; select in-process LUCE_DS4_MOE_TP or disable paged attention\n");
        return false;
    }

    if (const char * stats_path = std::getenv("LUCE_DS4_ROUTING_STATS_OUT")) {
        if (*stats_path) {
            routing_stats_ = std::make_shared<MoeHybridRoutingStats>();
            if (!routing_stats_->init(w_.n_layer, w_.n_expert, w_.n_expert_used)) {
                std::fprintf(stderr, "[deepseek4] failed to initialize routing stats\n");
                return false;
            }
            routing_stats_out_path_ = stats_path;
            // Keep learning across restarts: resume the counts saved there.
            MoeHybridRoutingStats saved;
            std::string load_err;
            const bool resumed = std::ifstream(stats_path).good() &&
                MoeHybridRoutingStats::load_csv(stats_path, saved, &load_err) &&
                saved.matches(w_.n_layer, w_.n_expert, w_.n_expert_used);
            if (resumed) *routing_stats_ = std::move(saved);
            std::fprintf(stderr, "[deepseek4] routing stats enabled output=%s%s\n",
                         routing_stats_out_path_.c_str(), resumed ? " (resumed)" : "");
        }
    }
    if (env_flag_enabled("LUCE_DS4_TP_ROUTE_STATS") && !routing_stats_) {
        routing_stats_ = std::make_shared<MoeHybridRoutingStats>();
        if (!routing_stats_->init(w_.n_layer, w_.n_expert,
                                  w_.n_expert_used)) {
            std::fprintf(stderr,
                         "[deepseek4] failed to initialize TP routing stats\n");
            return false;
        }
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] in-memory routing stats enabled\n");
    }
    if (cfg_.paged_attention) {
        seq_engine_ = std::make_unique<DeepSeek4SeqEngine>(
            *this, *paged_cache_.pool, max_ctx,
            paged_cache_.plan.max_blocks_per_sequence);
        std::fprintf(stderr,
            "[deepseek4-parallel] enabled %d slots mode=%s, %u x %d-token physical "
            "blocks; prefill is exact reference mode at %s\n",
            cfg_.max_concurrency, moe_hybrid_ ? "r9700+strix" : "strix",
            paged_cache_.plan.physical_blocks,
            DS4_PAGE_TOKENS,
            moe_hybrid_
                ? "one prompt token per slot per scheduler iteration"
                : "up to sixteen chronological rows for a lone prompt, "
                  "four per concurrent prompt, and sixteen total per iteration");
    }
    const int active_experts =
        w_.routed_expert_top_k > 0 ? w_.routed_expert_top_k : w_.n_expert_used;
    std::fprintf(stderr,
                 "[deepseek4] initialized: %d layers, ctx=%d, %d experts "
                 "(%d/%d routed), fused_decode=%s, prefill=%s%s\n",
                 w_.n_layer, max_ctx, w_.n_expert, active_experts, w_.n_expert_used,
                 w_.fused_decode ? "on" : "off",
                 prefill_attention_mode_name(cfg_.prefill_mode),
                 moe_hybrid_ ? " [hybrid]" : "");

    if (cfg_.paged_attention && spec_requested_ && w_.arch!="deepseek41") {
        std::fprintf(stderr,"[deepseek4] paged MTP supports DeepSeek V4.1 only\n");
        return false;
    }
    if (!cfg_.draft_path.empty()) {
        // An explicit --draft is part of the launch contract: fail rather
        // than silently serving without the requested drafter.
        spec_draft_path_ = cfg_.draft_path;
        if (!load_spec_drafter()) {
            std::fprintf(stderr, "[deepseek4] --draft %s could not be loaded as a "
                                 "DSpark drafter\n", cfg_.draft_path.c_str());
            return false;
        }
    } else if (spec_requested_) {
        const char * dp = std::getenv("LUCE_DS4_DRAFT");
        if (dp && *dp) {
            spec_draft_path_ = dp;
            if (!load_spec_drafter()) {
                std::fprintf(stderr,
                             "[deepseek4] DSpark drafter load failed; "
                             "continuing with autoregressive decode\n");
                if (cfg_.paged_attention) return false;
            }
        } else {
            std::fprintf(stderr, "[deepseek4] LUCE_DS4_SPEC set but LUCE_DS4_DRAFT gguf missing\n");
            if (cfg_.paged_attention) return false;
        }
    }
    if (!init_streamed_expert_tier() || !check_device_headroom()) return false;
    if (!size_hybrid_prefill_chunk()) return false;
    // A cluster rank's prefill chunks, the swapped-out one included, are
    // agreed with the other ranks once the communicator is up.
    if (!setup_draft_swap()) return false;
    if (cluster_) {
        if (!moe_hybrid_ || !expert_backend_) {
            std::fprintf(stderr, "[deepseek4-cluster] a cluster rank needs the hybrid expert "
                                 "tiers (--expert-device for the secondary owner)\n");
            return false;
        }
        cache_.cluster_rt = cluster_.get();
    }
    image_capable_ = lazy_vision_ || vision_ != nullptr;
    // These are payload-free allocation proofs, not GPU graph captures.
    // Prepare every geometric history class before accepting requests. A
    // previously unseen long prompt must not stop unrelated decoders while
    // the owner thread sizes allocation metadata for several seconds.
    if (w_.adaptive_runtime && w_.admitted_history_ceiling && !cfg_.draft_path.empty()) {
        try {
            const auto initial = w_.admitted_history_ceiling;
            std::vector<uint32_t> histories;
            for(uint32_t history=initial;;) {
                histories.push_back(history);
                if(history>=uint32_t(cfg_.max_ctx))break;
                history=uint32_t(std::min(uint64_t(cfg_.max_ctx),uint64_t(history)*2));
            }
            const int maximum_rows = cfg_.chunk > 0
                ? std::min(w_.admitted_prefill_max_rows, cfg_.chunk)
                : w_.admitted_prefill_max_rows;
            auto rows=ds41_workspace_row_candidates(maximum_rows);
            const char *catalog = std::getenv("LUCE_DS41_CHECKPOINT_CATALOG");
            if (!catalog || !*catalog) throw std::logic_error("missing workspace source catalog");
            auto draft = PreparedDSparkDescriptors::load(cfg_.draft_path, catalog, PlacementBackend::Hip);
            PreparedModelDescriptorRequest request;
            request.images = !cfg_.mmproj_path.empty();
            request.slots = cfg_.max_concurrency;
            request.max_context = uint32_t(cfg_.max_ctx);
            request.capture_layers = draft->drafter().capture_layer_ids;
            request.backend_capabilities = luce::deepseek4::graph_backend_capabilities(ggml_backend_name(backend_));
            if (!plan_deepseek4_paged_pool_blocks(request.max_context, request.slots,
                    cfg_.kv_pool_tokens > 0 ? uint64_t(cfg_.kv_pool_tokens) : 0, request.physical_blocks))
                throw std::logic_error("invalid operating workspace paged geometry");
            auto target = PreparedModelDescriptors::load(cfg_.model_path, catalog, request);
            StartupExecutionSizingCache sizing{*target, *draft, ggml_backend_get_default_buffer_type(backend_), {}, {}};
            for (auto history : histories) for (int row : rows) {
                const auto started = std::chrono::steady_clock::now();
                if (!ds41_prewarm_workspace_profile([&] {
                        (void)size_operating_workspace(history,row,&sizing);
                    })) {
                    workspace_failed_proofs_.emplace_back(history,row,false);
                    std::fprintf(stderr,"[ds41-workspace-profile] history=%u rows=%d unavailable=kernel_pool admitted_kernel_pool=%llu\n",
                        history,row,(unsigned long long)w_.admitted_kernel_pool_bytes);
                    continue;
                }
                std::fprintf(stderr,"[ds41-workspace-profile] history=%u rows=%d elapsed_ms=%.1f verifier_proofs=%zu\n",
                    history,row,std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count(),
                    sizing.verifiers.size());
            }
            std::fprintf(stderr,"[ds41-workspace-profile-cache] initial=%u maximum=%u histories=%zu profiles=%zu payload_free=1\n",
                initial,histories.back(),histories.size(),operating_profiles_.size());
        } catch (const std::exception &error) {
            std::fprintf(stderr,"[ds41-workspace-profile-cache] failed: %s\n",error.what());
            return false;
        }
    }
    publish_foreground_handle();
    try {
        configure_sequence_quality();
    } catch (const std::exception &error) {
        std::fprintf(stderr,"[deepseek4] quality configuration rejected: %s\n",error.what());
        return false;
    } catch (...) {
        std::fprintf(stderr,"[deepseek4] quality configuration rejected: unknown exception\n");
        return false;
    }
    return true;
}

// Free memory a device must keep after every persistent allocation: room for
// the graph compute buffers allocated at the first request, and on an APU for
// the driver, so no allocation spills past the carve into shared (SVM) memory.
static size_t ds4_device_headroom_bytes(int device) {
    cudaDeviceProp prop{};
    const bool integrated = cudaGetDeviceProperties(&prop, device) == cudaSuccess && prop.integrated;
    return integrated ? ((size_t) 4 << 30) : ((size_t) 3 << 29);
}

// Streamed expert cache, sized from what is left after
// the model, the owner stacks, the caches and the drafter are in place.
bool DeepSeek4Backend::init_streamed_expert_tier() {
    MoeHybridStorage * hybrid = moe_hybrid_.get();
    if (!hybrid || !hybrid->stream_engine || stream_cache_device_ < 0) return true;
    std::string err;
    // The cache takes what the device has left beyond its headroom.
    MoeExpertCacheOptions cache_opts;
    cache_opts.device = stream_cache_device_;
    cache_opts.reserve_bytes = ds4_device_headroom_bytes(cache_opts.device);
    cache_opts.direct_path = cfg_.model_path;
    // Once experts are locked in host memory the page cache is too small to
    // hold the streamed tier, so every load reads the drive directly.
    cache_opts.direct_all = ggml_backend_cuda_host_spill_bytes(cache_opts.device) > 0;
    {
        size_t free_b = 0, total_b = 0;
        ggml_backend_cuda_get_device_memory(cache_opts.device, &free_b, &total_b);
        cache_opts.pool_bytes = free_b > cache_opts.reserve_bytes ? free_b - cache_opts.reserve_bytes : 0;
        if (cache_opts.pool_bytes > 0 &&
            init_deepseek4_streamed_expert_cache(w_, *hybrid, cache_opts, expert_cache_, &err)) {
            hybrid->expert_cache = &expert_cache_;
            // Start with the most used streamed experts resident; the
            // loaders fill the pool while the server comes up.
            MoeHybridRoutingStats usage;
            const char * usage_path = ds4_usage_profile_path();
            std::string usage_err;
            if (usage_path && MoeHybridRoutingStats::load_csv(usage_path, usage, &usage_err)) {
                expert_cache_.warm(usage);
            }
        } else {
            std::fprintf(stderr, "[deepseek4] streamed expert cache disabled: %s\n",
                         cache_opts.pool_bytes ? err.c_str() : "no room left on the device");
        }
    }
    if (cfg_.paged_attention && hybrid->streams_cold_experts() && !hybrid->expert_cache) {
        std::fprintf(stderr,
            "[deepseek4] paged serving requires statically materialized "
            "expert ownership or the streamed expert cache\n");
        return false;
    }
    return true;
}

// Logs every device's used / total / free memory against its headroom.
// At load (`when` null) every device must keep the whole headroom free; while
// serving, the prefill chunk may spend half of it (size_hybrid_prefill_chunk)
// and the decode/verify graphs the rest, so a phase only warns below half.
// False when a device is below its limit.
bool DeepSeek4Backend::log_device_memory(const char * when) const {
    std::vector<int> devices = {cfg_.device.gpu};
    if (stream_cache_device_ >= 0 && stream_cache_device_ != cfg_.device.gpu) {
        devices.push_back(stream_cache_device_);
    }
    bool ok = true;
    for (int device : devices) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_cuda_get_device_memory(device, &free_b, &total_b);
        size_t headroom = ds4_device_headroom_bytes(device);
        // The typed adaptive provider permits explicitly pinned host mappings
        // for graph buffers. Its admitted kernel pool and opaque platform
        // owners still need device space; an additional legacy graph reserve
        // would count those same owners twice and can reject a fully resident
        // baseline on an integrated GPU. Keep the legacy rule elsewhere.
        if (device == cfg_.device.gpu && w_.adaptive_runtime && mandatory_workspace_provider_) {
            const auto bank = mandatory_workspace_bank();
            constexpr unsigned required = MandatoryWorkspaceBank::PoolPhysical |
                MandatoryWorkspaceBank::GraphPhysical | MandatoryWorkspaceBank::ReceiptLoans |
                MandatoryWorkspaceBank::OpaquePlatform;
            if (bank && !bank->snapshot().poisoned &&
                    (bank->snapshot().coverage & required) == required &&
                    w_.admitted_kernel_pool_bytes) {
                const auto admitted_device = luce::deepseek4::workspace_add(
                    w_.admitted_kernel_pool_bytes, mandatory_workspace_provider_->total_opaque_bytes());
                headroom = std::min<uint64_t>(headroom, admitted_device);
            }
        }
        const size_t need = when ? headroom / 2 : headroom;
        std::fprintf(stderr, "[deepseek4] device %d memory%s%s: %.2f of %.2f GiB used, %.2f GiB free "
                     "(headroom %.2f GiB)%s\n", device, when ? " " : "", when ? when : "",
                     (total_b - free_b) / 1073741824.0,
                     total_b / 1073741824.0, free_b / 1073741824.0, headroom / 1073741824.0,
                     free_b < need ? (when ? ": runtime allocations ate more than half the headroom"
                                           : ": does not fit") : "");
        ok = ok && free_b >= need;
    }
    return ok;
}

// Logs every device's memory once everything persistent is allocated and
// refuses a configuration that leaves less than the device's headroom, rather
// than let the driver overcommit it at the first request.
bool DeepSeek4Backend::check_device_headroom() const {
    bool ok = log_device_memory(nullptr);
    // Locked host memory cannot be reclaimed: the host keeps the OS reserve free.
    const size_t locked = stream_cache_device_ >= 0 ? ggml_backend_cuda_host_spill_bytes(stream_cache_device_) : 0;
    if (locked > 0) {
        const uint64_t avail = host_available_bytes();
        const uint64_t need = 4ULL << 30;
        std::fprintf(stderr, "[deepseek4] host memory: %.2f GiB available beside %.2f GiB of locked experts "
                     "(headroom %.2f GiB)%s\n", avail / 1073741824.0, locked / 1073741824.0,
                     need / 1073741824.0, avail < need ? ": does not fit" : "");
        ok = ok && avail >= need;
    }
    if (!ok) {
        std::fprintf(stderr, "[deepseek4] the configuration does not fit the devices with their "
                     "headroom; lower LUCE_EXPERT_BUDGET_MB, "
                     "--kv-pool-tokens or --max-ctx\n");
    }
    return ok;
}

// Scratch one token of a batched mixed-owner prefill chunk needs. The target
// holds the attention graph (queries, context and the causal mask over the raw
// window, the chunk and every compressed row `max_ctx` can reach) and the
// routing and hot-owner arenas; the GPU of the second owner and the streamed
// experts holds their arenas.
DeepSeek4Backend::HybridPrefillScratch DeepSeek4Backend::hybrid_prefill_scratch_per_token(
        const DeepSeek4Weights & w, int max_ctx, int chunk) {
    size_t comp_rows = 0;
    for (uint32_t ratio : w.compress_ratios) {
        if (ratio > 0) comp_rows = std::max(comp_rows, (size_t) std::max(0, max_ctx) / ratio);
    }
    const size_t f32 = sizeof(float);
    const size_t heads = (size_t) w.n_head * (size_t) w.head_dim * f32;
    const size_t mask_row = ((size_t) w.n_swa + (size_t) std::max(1, chunk) + comp_rows) *
                            (f32 + sizeof(uint16_t));
    size_t mask = mask_row;
    // Per routed token the expert-major MoE graph holds the gathered input and
    // the down output (n_embd each) besides gate, up and their product
    // (n_ff_exp each); measured about 270 KiB a token on the R9700 at a 4K
    // chunk, which the three ff rows alone undercounted.
    const size_t routes = (size_t) w.n_expert_used *
                          (2 * (size_t) w.n_embd + 3 * (size_t) w.n_ff_exp) * f32;
    const size_t token = (size_t) w.n_embd * f32;
    HybridPrefillScratch out;
    if (w.shared_index_topk) {
        // V4.1 selects on every compressed layer. A prefill band whose
        // queries have a selection attends without a mask, so the mask spans
        // at most top_k compressed rows (plus one short tail band of up to
        // n_swa tokens with a full one). The index sources score every
        // compressed row per token (scores, their ranked copy, top-k and
        // candidate-block scratch: 9 bytes), and each band gathers every
        // compressed row as F32 attention rows (cast and concat).
        mask = ((size_t) w.n_swa + (size_t) std::max(1, chunk) +
                std::min(comp_rows, (size_t) w.n_indexer_top_k)) * (f32 + sizeof(uint16_t)) +
               comp_rows * (2 * f32 + 1);
        out.target_fixed = (size_t) w.n_swa * mask_row + 2 * comp_rows * (size_t) w.head_dim * f32;
    }
    out.target = 4 * heads + mask + routes + 4 * token + 2 * (size_t) w.n_expert * f32;
    out.second = 2 * routes + 4 * token;
    return out;
}

// Chunk tokens whose scratch fits `free_bytes` while `keep_bytes` stay free:
// a multiple of 64, and at least 64.
int DeepSeek4Backend::hybrid_prefill_fit_tokens(size_t free_bytes, size_t keep_bytes,
                                                size_t per_token_bytes) {
    constexpr size_t granule = 64;
    const size_t room = free_bytes > keep_bytes ? free_bytes - keep_bytes : 0;
    const size_t tokens = per_token_bytes > 0 ? room / per_token_bytes : 0;
    return (int) std::min<size_t>(DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS,
                                  std::max(granule, tokens / granule * granule));
}

// Bounds a batched mixed-owner prefill chunk by the memory left after load;
// each device keeps half its headroom for the decode and verify graphs. The
// cap is fixed for the life of the target, so a prompt is always cut into the
// same chunks and a restored prefix reproduces a cold prefill
// (GenerateRequest::restore_points).
bool DeepSeek4Backend::size_hybrid_prefill_chunk() {
    if (!moe_hybrid_ || cfg_.prefill_mode == PrefillAttentionMode::Exact) return true;
    const int chunk = std::max(1, cfg_.chunk > 0 ? cfg_.chunk : w_.n_swa);
    const int max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
    const HybridPrefillScratch per_token = hybrid_prefill_scratch_per_token(w_, max_ctx, chunk);
    const auto fit = [this](int device, size_t bytes, size_t fixed) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_cuda_get_device_memory(device, &free_b, &total_b);
        if (device == cfg_.device.gpu) free_b += prefill_sizing_extra_free_;
        return hybrid_prefill_fit_tokens(free_b, ds4_device_headroom_bytes(device) / 2 + fixed, bytes);
    };
    {
        // A context the smallest chunk cannot prefill at its end is refused
        // at load rather than failing an allocation in the middle of a prompt.
        size_t free_b = 0, total_b = 0;
        ggml_backend_cuda_get_device_memory(cfg_.device.gpu, &free_b, &total_b);
        const size_t keep = ds4_device_headroom_bytes(cfg_.device.gpu) / 2 + per_token.target_fixed;
        const size_t smallest = 64 * per_token.target;
        if (free_b < keep + smallest) {
            std::fprintf(stderr,
                         "[deepseek4] --max-ctx %d needs %.2f GiB free on device %d to prefill 64 tokens "
                         "at the end of the context, %.2f GiB are; lower --max-ctx or the expert budgets\n",
                         max_ctx, (keep + smallest) / 1073741824.0, cfg_.device.gpu, free_b / 1073741824.0);
            return false;
        }
    }
    int tokens = fit(cfg_.device.gpu, per_token.target, per_token.target_fixed);
    if (stream_cache_device_ >= 0 && stream_cache_device_ != cfg_.device.gpu) {
        size_t free_b = 0, total_b = 0;
        ggml_backend_cuda_get_device_memory(stream_cache_device_, &free_b, &total_b);
        const size_t keep = ds4_device_headroom_bytes(stream_cache_device_) / 2;
        if (free_b < keep + 64 * per_token.second) {
            std::fprintf(stderr,
                         "[deepseek4] device %d needs %.2f GiB free to prefill 64 tokens, %.2f GiB are; "
                         "lower the expert budgets\n",
                         stream_cache_device_, (keep + 64 * per_token.second) / 1073741824.0,
                         free_b / 1073741824.0);
            return false;
        }
        tokens = std::min(tokens, fit(stream_cache_device_, per_token.second, 0));
    }
    if (tokens < chunk) {
        hybrid_prefill_chunk_cap_ = hybrid_prefill_chunk_cap_ > 0
            ? std::min(hybrid_prefill_chunk_cap_, tokens) : tokens;
        std::fprintf(stderr, "[deepseek4] batched prefill chunk %d -> %d tokens to fit the "
                     "devices' free memory\n", chunk, tokens);
    }
    return true;
}

// Tokens of a batched prefill chunk at absolute `pos` that stop at the next
// restore point, so every restore point starts a chunk.
int DeepSeek4Backend::restore_safe_prefill_tokens(int pos, int requested_tokens,
                                                  const std::vector<int> & restore_points) {
    const auto next = std::upper_bound(restore_points.begin(), restore_points.end(), pos);
    return next != restore_points.end() && *next < pos + requested_tokens
        ? *next - pos : requested_tokens;
}

bool DeepSeek4Backend::init_moe_tensor_parallel() {
    if (!moe_hybrid_) {
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] requires a partial local expert placement\n");
        return false;
    }

    const Ds4MoeTpConfig tp = ds4_moe_tp_config(cfg_.device.gpu);
    if (tp.in_process) {
        if (!expert_backend_ || !moe_hybrid_->materialized_cold_experts ||
            moe_hybrid_->cold_backend != expert_backend_) {
            std::fprintf(stderr,
                         "[deepseek4-moe-tp] in-process expert backend is not ready\n");
            return false;
        }
        expert_runtime_.reset();
        const PlacementBackend local_kind =
            cfg_.device.backend == PlacementBackend::Auto
                ? compiled_placement_backend() : cfg_.device.backend;
        int secondary_experts = 0;
        for (const MoeHybridLayerStorage & layer : moe_hybrid_->layers) {
            secondary_experts += (int) layer.cold_expert_ids.size();
        }
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] enabled mode=in-process local=%s:%d "
                     "secondary=%s:%d primary_experts=%d "
                     "secondary_experts=%d\n",
                     placement_backend_name(local_kind), cfg_.device.gpu,
                     placement_backend_name(tp.secondary_backend),
                     tp.secondary_gpu,
                     moe_placement_.total_hot,
                     secondary_experts);
        return true;
    }

    std::vector<MoeLayerDesc> layer_descs((size_t)w_.n_layer);
    for (int il = 0; il < w_.n_layer; ++il) {
        layer_descs[(size_t)il] = make_ds4_expert_layer_desc(w_.layers[(size_t)il]);
    }

    MoeExpertComputeRuntimeConfig runtime_cfg;
    runtime_cfg.target_path = cfg_.model_path;
    runtime_cfg.n_layer = w_.n_layer;
    runtime_cfg.n_expert = w_.n_expert;
    runtime_cfg.n_expert_used = w_.n_expert_used;
    runtime_cfg.n_embd = w_.n_embd;
    runtime_cfg.n_ff_exp = w_.n_ff_exp;
    runtime_cfg.enabled = true;
    runtime_cfg.require_remote = true;
    runtime_cfg.log_prefix = "[deepseek4-moe-tp]";

    std::string err;
    if (!ensure_moe_expert_compute_runtime(expert_runtime_, runtime_cfg,
                                           *moe_hybrid_, layer_descs, &err)) {
        std::fprintf(stderr, "[deepseek4-moe-tp] initialization failed: %s\n",
                     err.c_str());
        return false;
    }

    std::fprintf(stderr,
                 "[deepseek4-moe-tp] enabled local_experts=%d remote_experts=%d\n",
                 moe_placement_.total_hot,
                 w_.n_layer * w_.n_expert - moe_placement_.total_hot);
    return true;
}

bool DeepSeek4Backend::compute_uniform_hybrid_placement(const DeepSeek4Weights & w,
                                                       int max_ctx,
                                                       MoeHybridPlacement & out,
                                                       MoeHybridPlacement * decode_out,
                                                       std::string * err) const {
    if (decode_out) *decode_out = {};
    uint64_t kv_bytes = cfg_.paged_attention
        ? 0 : estimate_ds4_cache_bytes(w, max_ctx);
    if (cfg_.paged_attention) {
        uint32_t physical_blocks = 0;
        DeepSeek4PagedCachePlan paged_plan;
        if (!plan_deepseek4_paged_pool_blocks(
                (uint32_t)max_ctx, (uint32_t)cfg_.max_concurrency,
                cfg_.kv_pool_tokens > 0 ? (uint64_t)cfg_.kv_pool_tokens : 0,
                physical_blocks) ||
            !plan_deepseek4_paged_cache(
                (uint32_t)w.head_dim, (uint32_t)w.n_indexer_head_dim,
                (uint32_t)cfg_.max_concurrency, (uint32_t)max_ctx,
                physical_blocks, deepseek4_layer_geometries(w), paged_plan) ||
            kv_bytes > UINT64_MAX - paged_plan.total_persistent_bytes) {
            if (err) *err = "failed to plan paged KV memory for hybrid placement";
            return false;
        }
        kv_bytes += paged_plan.total_persistent_bytes;
    }
    Ds4HybridBudgetInfo budget;
    const Ds4MoeTpConfig tp = ds4_moe_tp_config(cfg_.device.gpu);
    if (!compute_ds4_hybrid_budget_info(
            w, backend_, cfg_.device.gpu, kv_bytes, tp.all_on_secondary,
            vision_ != nullptr, budget, err)) {
        return false;
    }

    int hot_per_layer = tp.all_on_secondary ? 0 : budget.max_hot_per_layer;
    if (tp.all_on_secondary) {
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] all routed experts assigned to the "
                     "secondary backend\n");
    }
    const bool concentrate_requested = tp.concentrate_secondary;
    bool concentrated = false;
    int retained_local = 0;
    const char * profile_path = ds4_usage_profile_path();
    const char * decode_profile_path =
        std::getenv("LUCE_DS4_DECODE_HOTNESS_CSV");
    const bool phase_aware_placement = decode_profile_path &&
        *decode_profile_path;
    const bool critical_path_placement =
        !tp.all_on_secondary && !concentrate_requested &&
        env_flag_enabled("LUCE_DS4_TP_CRITICAL_PATH_PLACEMENT");
    if (critical_path_placement && tp.profile_hot_on_secondary) {
        if (err) {
            *err = "critical-path placement is incompatible with "
                   "LUCE_DS4_MOE_TP_PEER_HOT";
        }
        return false;
    }
    const int requested_cold =
        w.n_layer * std::max(0, w.n_expert - hot_per_layer);
    if (concentrate_requested && requested_cold >= w.n_expert) {
        retained_local =
            fill_concentrated_cold_placement(w, hot_per_layer, out);
        concentrated = true;
    } else if (concentrate_requested) {
        std::fprintf(stderr,
                     "[deepseek4] concentrated secondary placement needs at least "
                     "one complete layer; using uniform placement\n");
        fill_prefix_hot_placement(w, hot_per_layer, out);
    } else if (critical_path_placement) {
        if (!profile_path || !*profile_path) {
            if (err) {
                *err = "critical-path placement requires LUCE_DS4_HOTNESS_CSV";
            }
            return false;
        }
        const char * balance_profile_path = phase_aware_placement
            ? decode_profile_path : profile_path;
        MoeHybridRoutingStats stats;
        if (!MoeHybridRoutingStats::load_csv(
                balance_profile_path, stats, err)) {
            return false;
        }
        if (stats.n_layer != w.n_layer || stats.n_expert != w.n_expert) {
            if (err) {
                *err = "routing profile shape does not match DeepSeek V4 target";
            }
            return false;
        }

        int active_experts = cfg_.expert_top_k > 0
            ? cfg_.expert_top_k : w.n_expert_used;
        if (!env_int_in_range(
                "LUCE_DS4_TOPK", active_experts,
                1, w.n_expert_used, active_experts, err)) {
            return false;
        }

        double main_to_peer_rate = 3.4;
        if (!positive_env_double(
                "LUCE_DS4_TP_MAIN_TO_PEER_RATE", 3.4,
                main_to_peer_rate, err)) {
            return false;
        }
        MoeHybridCriticalPathConfig balance_cfg;
        balance_cfg.active_experts = active_experts;
        balance_cfg.main_to_peer_rate = main_to_peer_rate;
        if (!env_int_in_range(
                "LUCE_DS4_TP_BALANCE_MIN_HOT", 0,
                0, w.n_expert, balance_cfg.min_hot_per_layer, err)) {
            return false;
        }
        if (!env_int_in_range(
                "LUCE_DS4_TP_BALANCE_MAX_HOT", 0,
                0, w.n_expert, balance_cfg.max_hot_per_layer, err)) {
            return false;
        }

        std::vector<uint64_t> main_fixed_bytes((size_t) w.n_layer, 0);
        for (int il = 0; il < w.n_layer; ++il) {
            main_fixed_bytes[(size_t) il] =
                layer_shared_expert_bytes(w.layers[(size_t) il]);
        }
        if (!MoeHybridPlacement::build_critical_path_balanced_from_stats(
                stats, budget.mem.layer_expert_bytes, main_fixed_bytes,
                budget.expert_budget, balance_cfg, out, err)) {
            return false;
        }

        if (phase_aware_placement) {
            if (!decode_out) {
                if (err) *err = "phase-aware placement requires decode output";
                return false;
            }
            *decode_out = out;
            MoeHybridRoutingStats residency_stats;
            if (!MoeHybridRoutingStats::load_csv(
                    profile_path, residency_stats, err)) {
                return false;
            }
            if (residency_stats.n_layer != w.n_layer ||
                residency_stats.n_expert != w.n_expert ||
                residency_stats.n_expert_used != w.n_expert_used) {
                if (err) {
                    *err = "residency routing profile shape does not match "
                           "DeepSeek V4 target";
                }
                return false;
            }
            if (!MoeHybridPlacement::expand_from_stats_with_layer_bytes(
                    residency_stats, budget.mem.layer_expert_bytes,
                    budget.expert_budget, out, err)) {
                return false;
            }
            std::fprintf(stderr,
                         "[deepseek4] hybrid phase-aware placement: "
                         "decode_profile=%s resident_profile=%s "
                         "decode=%d resident=%d\n",
                         decode_profile_path, profile_path,
                         decode_out->total_hot, out.total_hot);
        }

        const auto [min_hot, max_hot] = std::minmax_element(
            out.hot_counts.begin(), out.hot_counts.end());
        const double mean_hot = out.hot_counts.empty() ? 0.0
            : (double) out.total_hot / (double) out.hot_counts.size();
        std::fprintf(stderr,
                     "[deepseek4] hybrid critical-path placement: "
                     "profile=%s active=%d main/peer=%.3f cap=%d "
                     "hot/layer=%.1f [%d,%d]\n",
                     balance_profile_path, active_experts, main_to_peer_rate,
                     balance_cfg.max_hot_per_layer,
                     mean_hot,
                     min_hot != out.hot_counts.end() ? *min_hot : 0,
                     max_hot != out.hot_counts.end() ? *max_hot : 0);
        std::fprintf(stderr,
                     "[deepseek4] hybrid critical-path hot counts:");
        for (int count : out.hot_counts) {
            std::fprintf(stderr, " %d", count);
        }
        std::fprintf(stderr, "\n");
    } else if (profile_path) {
        if (*profile_path) {
            const bool profile_hot_on_secondary =
                tp.in_process && tp.profile_hot_on_secondary;
            if (!fill_profiled_hot_placement(
                    w, hot_per_layer, profile_path,
                    profile_hot_on_secondary,
                    out, err)) {
                return false;
            }
            std::fprintf(stderr,
                         "[deepseek4] hybrid placement profile=%s%s\n",
                         profile_path,
                         profile_hot_on_secondary
                             ? " profile-hot-owner=secondary" : "");
        } else {
            fill_prefix_hot_placement(w, hot_per_layer, out);
        }
    } else {
        fill_prefix_hot_placement(w, hot_per_layer, out);
    }

    Ds4ExpertMemoryInfo placed_mem;
    if (!compute_ds4_expert_memory_info(w, &out, placed_mem, err)) {
        return false;
    }
    if (concentrated && placed_mem.hot_bytes > budget.expert_budget) {
        std::fprintf(stderr,
                     "[deepseek4] concentrated secondary placement exceeds the "
                     "primary expert budget; using uniform placement\n");
        fill_prefix_hot_placement(w, hot_per_layer, out);
        if (!compute_ds4_expert_memory_info(w, &out, placed_mem, err)) {
            return false;
        }
        concentrated = false;
    }
    if (concentrated) {
        const int cold_layers =
            w.n_expert > 0
                ? (w.n_layer * w.n_expert - out.total_hot) / w.n_expert : 0;
        std::fprintf(stderr,
                     "[deepseek4] concentrated secondary placement: "
                     "cross-owner layers=%d primary_experts=%d "
                     "secondary_experts=%d retained_primary=%d\n",
                     cold_layers, out.total_hot,
                     w.n_layer * w.n_expert - out.total_hot,
                     retained_local);
    }

    const std::string hot_label = critical_path_placement
        ? "balanced" : std::to_string(hot_per_layer);
    std::fprintf(stderr,
                 "[deepseek4] hybrid placement: gpu_total=%.2f GiB gpu_free=%.2f GiB core=%.2f GiB kv=%.2f GiB warm=%.2f GiB safety=%.2f GiB expert_budget=%.2f GiB hot/layer=%s\n",
                 gib((uint64_t) budget.gpu_total),
                 gib((uint64_t) budget.gpu_free),
                 gib(budget.core_bytes),
                 gib(budget.kv_bytes),
                 gib(budget.warm_bytes),
                 gib(budget.safety_bytes),
                 gib(budget.expert_budget),
                 hot_label.c_str());
    log_ds4_expert_memory_info("placement", placed_mem, w.n_layer);
    return true;
}

bool DeepSeek4Backend::init_hybrid_model() {
    TargetLoadPlan plan;
    plan.skip_expert_tensors = true;
    plan.load_ds4_image_bias = !cfg_.mmproj_path.empty();
    // A cluster rank loads only the dense slices its head split and
    // shared-expert shard read, which leaves room for more hot experts.
    if (cluster_ && cluster_->cfg && cluster_->cfg->size > 1) {
        plan.slice_rank = cluster_->cfg->rank;
        plan.slice_ranks = cluster_->cfg->size;
        plan.slice_attention = ds4_cluster_attention_parallel_enabled();
        plan.slice_shared_expert =
            cluster_->cfg->shared_expert == cluster::SharedExpertMode::Shard;
    }
    if (!load_deepseek4_gguf_partial(cfg_.model_path, backend_, plan, w_)) {
        std::fprintf(stderr, "[deepseek4] failed to partially load model for hybrid mode: %s (%s)\n",
                     cfg_.model_path.c_str(), luce_last_error());
        return false;
    }

    if (!init_single_gpu_vision()) return false;

    std::string err;
    const int max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
    if (!compute_uniform_hybrid_placement(
            w_, max_ctx, moe_placement_, &moe_decode_placement_, &err)) {
        std::fprintf(stderr, "[deepseek4] failed to compute hybrid placement: %s\n", err.c_str());
        return false;
    }

    if (moe_placement_.total_hot >= w_.n_layer * w_.n_expert) {
        if (vision_) {
            std::fprintf(stderr, "[deepseek4] image prefill requires resident cold experts on the secondary HIP device\n");
            return false;
        }
        release_vision();
        clear_foreground_handle();
        free_deepseek4_weights(w_);
        if (!load_deepseek4_gguf(cfg_.model_path, backend_, w_)) {
            std::fprintf(stderr, "[deepseek4] failed to reload full model after placement: %s\n",
                         cfg_.model_path.c_str());
            return false;
        }
        return true;
    }

    const Ds4MoeTpConfig tp = ds4_moe_tp_config(cfg_.device.gpu);
    const bool inprocess_tp = tp.requested && tp.in_process;
    const PlacementBackend local_kind =
        cfg_.device.backend == PlacementBackend::Auto
            ? compiled_placement_backend() : cfg_.device.backend;
    if (inprocess_tp && !tp.backend_valid) {
        std::fprintf(stderr,
                     "[deepseek4-moe-tp] invalid LUCE_DS4_MOE_TP_BACKEND; "
                     "expected cuda or hip\n");
        return false;
    }
    const bool same_runtime_tp = inprocess_tp && tp.backend_valid &&
        tp.secondary_backend == local_kind;

    // Mix qtypes need a learned decode table for every resident tensor. The
    // same-runtime GPU path registers the matching expert subset after it
    // creates both owner tensors. CPU offload and cross-runtime peers keep the
    // existing monolithic fallback.
    bool has_mix_experts = false;
    for (const auto & L : w_.layers) {
        const struct { ggml_tensor * t; int qtype; const char * what; } mix_experts[] = {
            { L.ffn_gate_exps, GGML_TYPE_Q3_1_ROCMFP3_MIX, "qtype-105 (mixed ROCmFP3) gate" },
            { L.ffn_up_exps,   GGML_TYPE_Q3_1_ROCMFP3_MIX, "qtype-105 (mixed ROCmFP3) up"   },
            { L.ffn_down_exps, GGML_TYPE_Q3_1_ROCMFP3_MIX, "qtype-105 (mixed ROCmFP3) down" },
            { L.ffn_gate_exps, GGML_TYPE_Q2_1_ROCMFP2_MIX, "qtype-106 (mixed ROCmFP2) gate" },
            { L.ffn_up_exps,   GGML_TYPE_Q2_1_ROCMFP2_MIX, "qtype-106 (mixed ROCmFP2) up"   },
            { L.ffn_down_exps, GGML_TYPE_Q2_1_ROCMFP2_MIX, "qtype-106 (mixed ROCmFP2) down" },
        };
        for (const auto & m : mix_experts) {
            if (!m.t || m.t->type != m.qtype) {
                continue;
            }
            has_mix_experts = true;
            if (same_runtime_tp) continue;

            std::fprintf(stderr,
                "[deepseek4] %s experts cannot decode from hybrid/cold "
                "placement; falling back to monolithic full load\n", m.what);
            release_vision();
            clear_foreground_handle();
            free_deepseek4_weights(w_);
            if (!load_deepseek4_gguf(cfg_.model_path, backend_, w_)) {
                std::fprintf(stderr,
                    "[deepseek4] monolithic fallback failed (model does not "
                    "fit resident): %s\n", cfg_.model_path.c_str());
                return false;
            }
            return true;
        }
    }

#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (same_runtime_tp && has_mix_experts) {
        const char * mix_mmq = std::getenv("LUCE_DS4_MIX_MMQ_PREFILL");
        if (mix_mmq && std::strcmp(mix_mmq, "0") == 0) {
            std::fprintf(stderr,
                         "[deepseek4] heterogeneous mixed experts require "
                         "LUCE_DS4_MIX_MMQ_PREFILL=1\n");
            return false;
        }
    }
#endif

    auto hybrid = std::make_shared<MoeHybridStorage>();
    const auto fail_hybrid_init = [&]() {
        expert_cache_.destroy();
        stream_engine_.destroy();
        hybrid.reset();
        if (expert_backend_) {
            ggml_backend_free(expert_backend_);
            expert_backend_ = nullptr;
        }
        return false;
    };
    MoeHybridConfig hybrid_cfg = make_ds4_parent_worker_cfg(w_);
    hybrid_cfg.mixed_mmq_policy = same_runtime_tp && has_mix_experts
        ? GGML_MIXED_MMQ_ENABLED
        : gfx1151_mix_mmq_prefill_policy(cfg_.device.gpu, cfg_.prefill_mode);
    w_.mixed_mmq_policy = hybrid_cfg.mixed_mmq_policy;
    if (inprocess_tp) {
        const int expert_gpu = tp.secondary_gpu;
        const PlacementBackend expert_kind = tp.secondary_backend;
        if (expert_kind == local_kind && expert_gpu == cfg_.device.gpu) {
            std::fprintf(stderr,
                         "[deepseek4-moe-tp] in-process secondary device must "
                         "differ from the primary device\n");
            return false;
        }
        if (expert_kind == local_kind && g_peer_access_opt_in) {
            const bool peer_ok = enable_peer_access_pair(cfg_.device.gpu, expert_gpu);
            std::fprintf(stderr,
                         "[deepseek4-moe-tp] peer access %s:%d <-> %s:%d: %s\n",
                         placement_backend_name(local_kind), cfg_.device.gpu,
                         placement_backend_name(expert_kind), expert_gpu,
                         peer_ok ? "enabled" : "unavailable");
        } else if (expert_kind != local_kind) {
            std::fprintf(stderr,
                         "[deepseek4-moe-tp] cross-vendor owner join %s:%d <-> %s:%d "
                         "uses in-process host staging\n",
                         placement_backend_name(local_kind), cfg_.device.gpu,
                         placement_backend_name(expert_kind), expert_gpu);
        }
        expert_backend_ = init_placement_backend(expert_kind, expert_gpu, &err);
        if (!expert_backend_) {
            std::fprintf(stderr,
                         "[deepseek4-moe-tp] failed to initialize in-process "
                         "secondary backend %s:%d: %s\n",
                         placement_backend_name(expert_kind), expert_gpu,
                         err.c_str());
            return false;
        }
        hybrid_cfg.materialize_cold_experts = true;
        hybrid_cfg.cold_expert_backend = MoeHybridColdBackend::Gpu;
    }
    const int host_spill_gpu = same_runtime_tp ? tp.secondary_gpu : -1;
    if (cluster_) {
        if (!inprocess_tp) {
            std::fprintf(stderr, "[deepseek4-cluster] a cluster rank needs the secondary "
                                 "expert owner (--expert-device)\n");
            return fail_hybrid_init();
        }
        const char * hotness_env = std::getenv("LUCE_DS4_HOTNESS_CSV");
        const std::string hotness_csv = hotness_env ? hotness_env : "";
        if (!ds4_cluster_build_placement(*cluster_->cfg, w_,
                                         hotness_csv.empty() ? nullptr : &hotness_csv,
                                         *cluster_, &err)) {
            std::fprintf(stderr, "[deepseek4-cluster] placement failed: %s\n", err.c_str());
            return fail_hybrid_init();
        }
    }
    if (!apply_expert_ownership(inprocess_tp, host_spill_gpu, hybrid_cfg)) {
        if (host_spill_gpu >= 0) ggml_backend_cuda_set_host_spill(host_spill_gpu, 0, 0);
        return fail_hybrid_init();
    }
    if (vision_) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        hipDeviceProp_t primary_properties{}, cold_properties{};
        if (hipGetDeviceProperties(&primary_properties, cfg_.device.gpu) != hipSuccess ||
            hipGetDeviceProperties(&cold_properties, tp.secondary_gpu) != hipSuccess) {
            std::fprintf(stderr, "[deepseek4] cannot classify image owner memory domains\n");
            return fail_hybrid_init();
        }
        const bool unified = std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
        const uint64_t resident_workspace =
            (vision::detail::hip_bias_launches(backend_) || vision::detail::hip_av_launches(backend_))
            ? vision::detail::hip_bias_workspace(backend_) : 0;
        if (resident_workspace > vision::SCRATCH_RESERVATION) return fail_hybrid_init();
        constexpr uint64_t mib = 1024ULL * 1024;
        vision::ImageAdmissionReserves reserves;
        reserves.primary_domain = primary_properties.integrated || unified
            ? vision::ImageMemoryDomain::HostShared : vision::ImageMemoryDomain::Dedicated;
        reserves.cold_domain = cold_properties.integrated || unified
            ? vision::ImageMemoryDomain::HostShared : vision::ImageMemoryDomain::Dedicated;
        reserves.duplicate_hot_on_cold = env_flag_enabled("LUCE_MOE_DUPLICATE_HOT_ON_COLD");
        reserves.primary_future_bytes = estimate_ds4_cache_bytes(w_, max_ctx) +
            vision::SCRATCH_RESERVATION - resident_workspace + (256 + 512) * mib;
        reserves.cold_future_bytes = 512 * mib;
        reserves.cold_runtime_reservation_bytes = 2048 * mib;
        reserves.max_chunk_tokens = 1024;
        // The image gate retains one request through preprocessing and serving.
        // These are named headroom reservations; admission also accounts for
        // exact selected storage, copy growth, and shared physical host RAM.
        reserves.host_request_bytes = 4096 * mib;
        reserves.host_loader_overhead_bytes = 1024 * mib;
        reserves.host_runtime_bytes = 512 * mib;
        vision::ImageAdmissionReport report;
        const bool admitted = vision::check_deepseek4_image_admission(
            w_, moe_placement_, hybrid_cfg, backend_, expert_backend_, reserves, report, err);
        std::fprintf(stderr,
            "[deepseek4] image memory admission: primary required/free=%.3f/%.3f GiB "
            "cold required/free=%.3f/%.3f GiB host+UMA required/available=%.3f/%.3f GiB "
            "cold activation estimate/reservation=%.3f/%.3f GiB result=%s\n",
            gib(report.primary_required_bytes), gib(report.primary_free_bytes),
            gib(report.cold_required_bytes), gib(report.cold_free_bytes),
            gib(report.host_required_bytes), gib(report.host_available_bytes),
            gib(report.cold_activation_estimate_bytes), gib(report.cold_runtime_reservation_bytes),
            admitted ? "admitted" : err.c_str());
        if (!admitted) return fail_hybrid_init();
        image_reserves_ = reserves;
#else
        return fail_hybrid_init();
#endif
    }
    if (!build_deepseek4_moe_hybrid_storage_from_file_with_mmap(
            cfg_.model_path, backend_, w_, moe_placement_, &hybrid_cfg,
            *hybrid, &err, expert_backend_)) {
        std::fprintf(stderr, "[deepseek4] failed to build hybrid expert storage: %s\n", err.c_str());
        ggml_backend_cuda_set_host_spill(host_spill_gpu, 0, 0);
        return fail_hybrid_init();
    }
    // Only the expert stacks go to host memory; everything allocated later
    // stays in the carve.
    ggml_backend_cuda_set_host_spill(host_spill_gpu, 0, 0);
    if (const size_t spilled = ggml_backend_cuda_host_spill_bytes(host_spill_gpu)) {
        std::fprintf(stderr, "[deepseek4] device %d: %.2f GiB of secondary experts in locked host memory\n",
                     host_spill_gpu, spilled / 1073741824.0);
    }
    if (same_runtime_tp && has_mix_experts &&
        !register_deepseek4_moe_hybrid_mix_tables(
            cfg_.model_path, w_, *hybrid, &err)) {
        std::fprintf(stderr,
                     "[deepseek4] failed to register hybrid mixed experts: %s\n",
                     err.c_str());
        return fail_hybrid_init();
    }

    // The physical placement is shared by both phases. Decode may own only a
    // subset so its fast main branch does not outrun and then wait on the peer;
    // prefill continues to consume every resident expert.
    if (!moe_decode_placement_.empty()) {
        if (!moe_decode_placement_.matches(
                w_.n_layer, w_.n_expert, w_.n_expert_used)) {
            std::fprintf(stderr,
                         "[deepseek4] decode placement dimensions are invalid\n");
            return fail_hybrid_init();
        }
        for (int il = 0; il < w_.n_layer; ++il) {
            MoeHybridLayerStorage & layer = hybrid->layers[(size_t) il];
            layer.decode_hot_local_by_global.assign(
                (size_t) w_.n_expert, -1);
            layer.decode_cold_local_by_global.assign(
                (size_t) w_.n_expert, -1);
            std::vector<uint8_t> decode_hot((size_t) w_.n_expert, 0);
            for (int32_t expert :
                    moe_decode_placement_.hot_expert_ids[(size_t) il]) {
                if (expert < 0 || expert >= w_.n_expert ||
                    layer.hot_local_by_global[(size_t) expert] < 0) {
                    std::fprintf(stderr,
                                 "[deepseek4] decode owner expert %d in layer "
                                 "%d is not resident\n",
                                 (int) expert, il);
                    return fail_hybrid_init();
                }
                decode_hot[(size_t) expert] = 1;
            }
            for (int expert = 0; expert < w_.n_expert; ++expert) {
                const int32_t hot =
                    layer.hot_local_by_global[(size_t) expert];
                const int32_t cold =
                    layer.cold_local_by_global[(size_t) expert];
                if (decode_hot[(size_t) expert]) {
                    layer.decode_hot_local_by_global[(size_t) expert] = hot;
                } else if (cold >= 0) {
                    layer.decode_cold_local_by_global[(size_t) expert] = cold;
                } else if (hot >= 0) {
                    // A resident-only expert cannot move to the secondary
                    // owner, so retain it on the primary during decode.
                    layer.decode_hot_local_by_global[(size_t) expert] = hot;
                } else {
                    std::fprintf(stderr,
                                 "[deepseek4] decode expert %d in layer %d "
                                 "has no resident owner\n",
                                 expert, il);
                    return fail_hybrid_init();
                }
            }
        }
    }

    if (env_flag_enabled("LUCE_DS4_DECODE_ALL_COLD")) {
        for (int il = 0; il < w_.n_layer; ++il) {
            MoeHybridLayerStorage & layer = hybrid->layers[(size_t) il];
            if (layer.cold_local_by_global.size() !=
                (size_t) w_.n_expert ||
                std::any_of(layer.cold_local_by_global.begin(),
                            layer.cold_local_by_global.end(),
                            [](int32_t local) { return local < 0; })) {
                std::fprintf(stderr,
                             "[deepseek4] decode-all-cold requires a full "
                             "secondary expert stack (layer=%d)\n", il);
                return fail_hybrid_init();
            }
            layer.decode_hot_local_by_global.assign(
                (size_t) w_.n_expert, -1);
            layer.decode_cold_local_by_global =
                layer.cold_local_by_global;
        }
        std::fprintf(stderr,
                     "[deepseek4] speculative verifier routes all experts "
                     "to the duplicated secondary stack\n");
    }
    if (hybrid->has_mmap() && hybrid->streams_cold_experts()) {
        size_t max_expert_bytes = 0;
        for (const auto & layer : hybrid->layers) {
            const size_t per_expert_bytes = layer.fused_gate_up
                ? layer.gate_up_expert_bytes + layer.down_expert_bytes
                : layer.gate_expert_bytes + layer.up_expert_bytes + layer.down_expert_bytes;
            max_expert_bytes = std::max(max_expert_bytes, per_expert_bytes);
        }
        if (max_expert_bytes == 0) {
            std::fprintf(stderr, "[deepseek4] failed to compute streaming expert size\n");
            return fail_hybrid_init();
        }
        if (!stream_engine_.init(backend_, max_expert_bytes, &err)) {
            std::fprintf(stderr, "[deepseek4] failed to init cold-expert stream engine: %s\n",
                         err.c_str());
            return fail_hybrid_init();
        }
        std::fprintf(stderr,
                     "[deepseek4] cold-expert stream engine ready: pinned=%.1f MiB scratch=%.1f MiB\n",
                     stream_engine_.pinned_bytes() / 1024.0 / 1024.0,
                     stream_engine_.scratch_bytes() / 1024.0 / 1024.0);
        hybrid->stream_engine = &stream_engine_;

        // The device cache for streamed experts is sized last, after every
        // other allocation (init_streamed_expert_tier).
        stream_cache_device_ = inprocess_tp && tp.secondary_backend == local_kind
            ? tp.secondary_gpu : cfg_.device.gpu;
    }

    moe_hybrid_ = std::move(hybrid);
    w_.moe_hybrid = true;
    // 2K long-context prefill chunks are qualified on the R9700 (gfx1201)
    // target with Strix Halo (gfx1151) cold experts; other placements keep
    // the 1K guard against a fragmented attention-arena replacement.
    hybrid_long_context_chunk_ =
        tp.secondary_gpu != cfg_.device.gpu &&
                is_gfx_device(cfg_.device.gpu, "gfx1201") &&
                is_gfx_device(tp.secondary_gpu, "gfx1151")
            ? kDs4QualifiedLongContextChunk
            : kDs4DefaultLongContextChunk;
    int total_cold = 0, total_streamed = 0;
    for (const MoeHybridLayerStorage & layer : moe_hybrid_->layers) {
        total_streamed += layer.n_streamed;
        if (layer.down_cold || layer.gate_up_cold) total_cold += (int) layer.cold_expert_ids.size();
    }
    const char * cold_backend =
        moe_hybrid_->cold_backend_kind == MoeHybridColdBackend::Gpu  ? "gpu"
        : moe_hybrid_->cold_backend_kind == MoeHybridColdBackend::None ? "none"
                                                                       : "cpu";
    std::fprintf(stderr, "[deepseek4] hybrid experts ready: hot=%d cold=%d streamed=%d cold_backend=%s\n",
                 moe_placement_.total_hot, total_cold, total_streamed, cold_backend);
    return true;
}

bool DeepSeek4Backend::supports_serving_profile(ServingProfile profile) const {
    if(profile==ServingProfile::full)return true;
    if((profile!=ServingProfile::fast_1bit && profile!=ServingProfile::fast_2bit) ||
       !w_.admitted_serving_profiles || !w_.adaptive_runtime || w_.layers.empty())return false;
    for(const auto &layer:w_.layers)
        if(!layer.adaptive_profile_pointers || !layer.adaptive_profile_formats ||
           !layer.adaptive_profile_pointers->data || !layer.adaptive_profile_formats->data)return false;
    return true;
}

void DeepSeek4Backend::print_ready_banner() const {
    std::printf("[deepseek4-daemon] ready layers=%d ctx=%d experts=%d/%d\n",
                w_.n_layer,
                cfg_.paged_attention ? (int)paged_cache_.plan.max_ctx
                                     : cache_.max_ctx,
                w_.n_expert_used, w_.n_expert);
    if (image_capable_) std::printf("[deepseek4] image input ready mmproj=%s\n", cfg_.mmproj_path.c_str());
    std::fflush(stdout);
}

bool DeepSeek4Backend::park(ParkTarget target) {
    auto foreground_activity = acquire_foreground_activity();
    invalidate_live_session();
    const bool want_draft = park_target_includes_draft_model(target);
    const bool want_target_model = park_target_includes_target_model(target);

    if (want_draft && spec_drafter_) {
        release_spec_drafter(/*mark_parked=*/true);
        if(spec_drafter_)return false; // Failed control drain must not claim a park.
        std::printf("[deepseek4] DSpark drafter parked (VRAM released)\n");
        std::fflush(stdout);
    }
    if (want_draft && pflash_drafter_loaded_) {
        release_pflash_drafter();
        std::printf("[deepseek4] PFlash drafter parked (VRAM released)\n");
        std::fflush(stdout);
    }
    if (!want_target_model || parked_) return true;
    if (cfg_.paged_attention) {
        std::fprintf(stderr,
            "[deepseek4] target park is unavailable while paged serving owns "
            "live graph and slot state\n");
        return false;
    }

    cancel_sequence_quality();
    sequence_quality_.reset();
    maybe_save_routing_stats();
    for (int i = 0; i < PREFIX_SLOTS; ++i) {
        snapshot_free(i);
    }
    session_snapshot_quota_.reset();
    session_snapshot_admitted_bytes_ = 0;
    last_logits_.clear();
    last_logits_pos_ = -1;
    free_deepseek4_cache(cache_);
    expert_runtime_.reset();
    expert_cache_.destroy();
    stream_engine_.destroy();
    moe_hybrid_.reset();
    if (expert_backend_) {
        ggml_backend_free(expert_backend_);
        expert_backend_ = nullptr;
    }
    moe_placement_ = {};
    moe_decode_placement_ = {};
    release_vision();
    clear_foreground_handle();
    free_deepseek4_weights(w_);
    parked_ = true;
    if(!detach_mandatory_workspace())return false;
    if (spec_drafter_) {
        std::printf("[deepseek4] target parked (target VRAM released; "
                    "DSpark drafter retained)\n");
    } else {
        std::printf("[deepseek4] target parked (target VRAM released)\n");
    }
    std::fflush(stdout);
    return true;
}

bool DeepSeek4Backend::unpark(ParkTarget target) {
    auto foreground_activity = acquire_foreground_activity();
    invalidate_live_session();
    const bool want_draft = park_target_includes_draft_model(target);
    const bool want_target_model = park_target_includes_target_model(target);

    if (want_target_model && parked_) {
        if (!load_model() || !apply_routing_adjustments() || !init_engram()) {
            std::fprintf(stderr, "[deepseek4] unpark: failed to restore target model\n");
            release_vision();
            clear_foreground_handle();
            free_deepseek4_weights(w_);
            expert_cache_.destroy();
            stream_engine_.destroy();
            moe_hybrid_.reset();
            if (expert_backend_) {
                ggml_backend_free(expert_backend_);
                expert_backend_ = nullptr;
            }
            moe_placement_ = {};
            moe_decode_placement_ = {};
            (void)detach_mandatory_workspace();
            return false;
        }

        if(!configure_mandatory_workspace()){
            free_deepseek4_weights(w_);
            (void)detach_mandatory_workspace();
            return false;
        }
        const int max_ctx = cfg_.max_ctx > 0 ? cfg_.max_ctx : 8192;
        if (!create_deepseek4_cache(backend_, w_, max_ctx, cache_)) {
            std::fprintf(stderr,
                         "[deepseek4] unpark: failed to recreate KV cache (ctx=%d)\n",
                         max_ctx);
            free_deepseek4_cache(cache_);
            release_vision();
            clear_foreground_handle();
            free_deepseek4_weights(w_);
            expert_cache_.destroy();
            stream_engine_.destroy();
            moe_hybrid_.reset();
            if (expert_backend_) {
                ggml_backend_free(expert_backend_);
                expert_backend_ = nullptr;
            }
            moe_placement_ = {};
            moe_decode_placement_ = {};
            (void)detach_mandatory_workspace();
            return false;
        }

        if (env_flag_enabled("LUCE_DS4_MOE_TP") &&
            !init_moe_tensor_parallel()) {
            free_deepseek4_cache(cache_);
            release_vision();
            clear_foreground_handle();
            free_deepseek4_weights(w_);
            expert_runtime_.reset();
            expert_cache_.destroy();
            stream_engine_.destroy();
            moe_hybrid_.reset();
            if (expert_backend_) {
                ggml_backend_free(expert_backend_);
                expert_backend_ = nullptr;
            }
            moe_placement_ = {};
            moe_decode_placement_ = {};
            (void)detach_mandatory_workspace();
            return false;
        }

        parked_ = false;
        std::printf("[deepseek4] target unparked (VRAM restored)\n");
        std::fflush(stdout);
    }
    if (!validate_prefill_mode()) {
        release_vision();
        clear_foreground_handle();
        free_deepseek4_weights(w_);
        expert_cache_.destroy();
        stream_engine_.destroy();
        moe_hybrid_.reset();
        moe_placement_ = {};
        moe_decode_placement_ = {};
        return false;
    }

    if (want_draft && spec_drafter_parked_) {
        if (parked_) {
            std::fprintf(stderr,
                         "[deepseek4] unpark: restore target before DSpark drafter\n");
            return false;
        }
        if (!load_spec_drafter()) {
            std::fprintf(stderr, "[deepseek4] unpark: failed to restore DSpark drafter\n");
            return false;
        }
    }
    // Target-only parking can retain MTP while replacing the main registry.
    // Adopt its already resident bytes instead of retaining a second promise.
    if(spec_drafter_ && !load_spec_drafter())return false;
    // A restored target sizes its streamed expert tier last again.
    if (moe_hybrid_ && !expert_cache_.ready() && !init_streamed_expert_tier()) return false;
    // The same post-load checks as init(): a restore that no longer fits fails.
    if (moe_hybrid_ && (!check_device_headroom() || !size_hybrid_prefill_chunk())) return false;
    if (!draft_swap_.host && !setup_draft_swap()) return false;
    cache_.prefill_mode = cfg_.prefill_mode;
    if (!parked_) {
        publish_foreground_handle();
        if (!sequence_quality_) {
            try { configure_sequence_quality(); }
            catch (const std::exception &error) {
                std::fprintf(stderr,"[deepseek4] restored quality configuration rejected: %s\n",error.what());
                return false;
            } catch (...) {
                std::fprintf(stderr,"[deepseek4] restored quality configuration rejected: unknown exception\n");
                return false;
            }
        }
    }
    return true;
}

int deepseek4_hybrid_prefill_chunk_tokens(
        int requested_chunk,
        int context_end,
        int current_cap,
        int long_context_default) {
    constexpr int long_context_begin = 4096;
    // LUCE_DS4_LONG_CONTEXT_CHUNK overrides the placement's default.
    static const int long_context_override = [] {
        const char * raw = std::getenv("LUCE_DS4_LONG_CONTEXT_CHUNK");
        if (!raw || !*raw) return 0;
        char * end = nullptr;
        const long parsed = std::strtol(raw, &end, 10);
        return end && end != raw && *end == '\0' && parsed > 0 &&
                       parsed <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS
            ? (int) parsed
            : 0;
    }();
    const int long_context_chunk = long_context_override > 0
        ? long_context_override
        : std::max(1, long_context_default);
    int bounded = std::max(1, requested_chunk);
    if (current_cap > 0) {
        bounded = std::min(bounded, current_cap);
    }
    return context_end > long_context_begin
        ? std::min(bounded, long_context_chunk)
        : bounded;
}

int deepseek4_hybrid_prefill_step_tokens(
        int configured_chunk,
        int position,
        int remaining_tokens) {
    // Late-context pressure bound: below this position full-width chunks
    // are used; at/above it chunks shrink to late_context_chunk. 32768 is
    // the conservative default (the 2K attention arena needs ~1.19 GiB at
    // ~80K and hits a fragmentation cliff on a 10.2 GB budget); operators
    // with more headroom may raise it (LUCE_DS4_LATE_CONTEXT_BEGIN).
    static const int late_context_begin = [] {
        const char * raw = std::getenv("LUCE_DS4_LATE_CONTEXT_BEGIN");
        if (!raw || !*raw) return 32768;
        char * end = nullptr;
        const long parsed = std::strtol(raw, &end, 10);
        return end && end != raw && *end == '\0' && parsed > 0 &&
                       parsed <= 262144
            ? (int) parsed
            : 32768;
    }();
    constexpr int late_context_chunk = 1024;
    if (remaining_tokens <= 0) return 0;

    int bounded = std::min(std::max(1, configured_chunk), remaining_tokens);
    // Lower-residency expert placements have enough primary VRAM to retain a
    // full 2K attention arena even at the context limit. Allow qualification
    // runs for those placements to bypass the conservative pressure bound.
    if (env_flag_enabled("LUCE_DS4_DISABLE_ADAPTIVE_PREFILL")) {
        return bounded;
    }
    // Stop exactly on the boundary so a non-aligned prefix or restored
    // snapshot cannot carry one oversized attention arena into the late
    // context region.
    if (position < late_context_begin &&
        position + bounded > late_context_begin) {
        return late_context_begin - position;
    }
    return position >= late_context_begin
        ? std::min(bounded, late_context_chunk)
        : bounded;
}
int DeepSeek4Backend::do_prefill(const std::vector<int32_t> & tokens,
                                  const DaemonIO & io,
                                  int kv_offset,
                                  int snap_slot,
                                  int snap_pos,
                                  const DeepSeek4ImagePrompt * images,
                                  int prefix_tokens,
                                  const std::vector<int> & restore_points) {
    // A cancelled or failed request returns before logging its counts: start
    // this one's from zero.
    reset_route_counts();
    // Image prompts capture DSpark features from their text chunks only: the
    // image graph takes no capture hooks (see the chunking below).
    const bool capture_spec = spec_enabled_ && spec_drafter_;
    const InferencePhase phase = deepseek4_roctx_prefill_phase(
        prefill_attention_mode_name(cache_.prefill_mode));
    const DeepSeek4RoctxPhaseScope roctx_phase(phase);
    const DeepSeek4RoctxRange roctx_range(
        "ds4.prefill",
        {phase, static_cast<int>(tokens.size()), 0, w_.n_layer, cfg_.device.gpu});
    // The native affine MMQ loader is a large-prefill optimization. DSpark's
    // fused verifier contains wider HC-expanded FP2 matmuls whose MMQ variant
    // is not yet qualified. Keep the opt-in active throughout prefill, then
    // disable it on every exit before speculative decode begins.
    AffineMmqPrefillScope affine_mmq_scope(
        spec_enabled_ && spec_drafter_ != nullptr);
    PackedFp3DecodeScope packed_fp3_decode_scope(
        spec_enabled_ && spec_drafter_ != nullptr);
    // The all-hot layer-range path supports causal chunked prefill. The
    // optimized graph snapshots the previous raw SWA window, attends over
    // that snapshot plus the current ubatch, and commits only the final SWA
    // tail. Learned compressor boundaries are emitted inside the same graph.
    //
    // Mixed hot/cold hybrid execution still has single-token HC semantics, so
    // retain the reference path there.  --chunk 1 is the explicit fallback.
    const int requested_chunk = cfg_.chunk > 0 ? cfg_.chunk : w_.n_swa;
    const int n_total = prefix_tokens > 0
        ? std::min(prefix_tokens, (int)tokens.size()) : (int)tokens.size();
    // A long prompt routes to most streamed experts: load them in bulk mode
    // (direct reads, recycled within half the slot pool) so the decode that
    // follows keeps its slots and the page cache.
    constexpr int kBulkPrefillTokens = 256;
    struct BulkLoads {
        MoeStreamedExpertCache * cache = nullptr;
        ~BulkLoads() { if (cache) cache->set_bulk(false); }
    } bulk_loads;
    if (expert_cache_.ready() && n_total >= kBulkPrefillTokens) {
        expert_cache_.set_bulk(true);
        bulk_loads.cache = &expert_cache_;
    }
    // Bound the layer-major graph to the topology validated by the prefill
    // kernels. Smaller tail chunks use the same scheduler or its reference
    // fallback.
    const int layer_major_cap = vision_
        ? std::min(1024, DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS)
        : DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS;
    // Mixed-owner prefill batches on the layer-range path, which mixes the
    // hyper-connections per token: sparse, or dense attention there. Dense
    // prefill through the host hybrid step stays token by token; batching it
    // would skip per-token HC post-mixing and corrupt the hidden state.
    const bool layer_range_hybrid =
        moe_hybrid_ && (expert_runtime_.compute || expert_backend_);
    const bool hybrid_batch_supported =
        !moe_hybrid_ || cache_.prefill_mode == PrefillAttentionMode::Sparse ||
        (cache_.prefill_mode == PrefillAttentionMode::Dense && layer_range_hybrid);
    const int base_chunk =
        !hybrid_batch_supported ||
        (cache_.prefill_mode == PrefillAttentionMode::Exact &&
         spec_drafter_ != nullptr)
        ? 1
        : std::max(1, std::min(requested_chunk,
                               layer_major_cap));
    const bool bound_hybrid_scratch =
        moe_hybrid_ && hybrid_batch_supported &&
        cache_.prefill_mode != PrefillAttentionMode::Exact;
    const int chunk = bound_hybrid_scratch
        ? deepseek4_hybrid_prefill_chunk_tokens(
              base_chunk, kv_offset + n_total,
              hybrid_prefill_chunk_cap_, hybrid_long_context_chunk_)
        : base_chunk;
    if (chunk < base_chunk) {
        hybrid_prefill_chunk_cap_ = hybrid_prefill_chunk_cap_ > 0
            ? std::min(hybrid_prefill_chunk_cap_, chunk)
            : chunk;
    }
    if (chunk < base_chunk) {
        std::fprintf(stderr,
                     "[deepseek4] hybrid prefill scratch bound: "
                     "chunk %d->%d for context_end=%d (sticky)\n",
                     base_chunk, chunk, kv_offset + n_total);
    }
    int pos = kv_offset;
    const int image_capacity = std::min(1024,
        deepseek4_hybrid_prefill_chunk_tokens(layer_major_cap, kv_offset + n_total, 0,
                                              hybrid_long_context_chunk_));
    const bool save_snapshot =
        !images && snap_slot >= 0 && snap_slot < PREFIX_SLOTS &&
        snap_pos > kv_offset && snap_pos <= kv_offset + n_total;
    if (images) {
        if (kv_offset != 0 || !images->matches(tokens)) return -1;
        for (int offset = 0; offset < n_total;) {
            const int proposed = deepseek4_hybrid_prefill_step_tokens(chunk, offset, n_total - offset);
            const int count = vision::atomic_image_chunk(images->spans(), uint64_t(offset),
                proposed, uint64_t(n_total - offset), image_capacity);
            bool has_images = false;
            std::string error;
            if (!count || !deepseek4_validate_image_batch(w_, cache_, moe_hybrid_.get(),
                    tokens.data() + offset, count, offset, images->spans(), has_images, error)) {
                std::fprintf(stderr, "[deepseek4] image chunk admission failed: %s\n",
                             error.empty() ? "complete image exceeds configured chunk capacity" : error.c_str());
                return -1;
            }
            offset += count;
        }
    }
    // New sequence: clear the cache buffer so compressor state double-buffers
    // and compressed-KV rows start from zeros, exactly like a fresh server.
    // Without this, the first flush windows of a request pool over the
    // previous request's leftover state rows and outputs from the 2nd/3rd
    // request on can drift by a token or two.
    if (kv_offset == 0) {
        cache_has_images_ = images != nullptr;
        reset_deepseek4_cache(cache_);
    }
    last_logits_.clear();
    last_logits_pos_ = -1;
    int spec_final_from = n_total;
    int spec_snap_from = n_total;
    int spec_snap_to = 0;
    int spec_old_rows_for_final = 0;
    if (capture_spec) {
        const int feat_row = spec_drafter_->n_target_layers * w_.n_embd;
        const int snap_tokens = save_snapshot ? snap_pos - kv_offset : n_total;
        spec_final_from = std::max(0, n_total - w_.n_swa);
        if (save_snapshot) {
            spec_snap_from = std::max(0, snap_tokens - w_.n_swa);
            spec_snap_to = snap_tokens;
        }
        if (kv_offset == 0 || feat_row <= 0 ||
            spec_feat_window_.size() % (size_t) feat_row != 0) {
            spec_feat_window_.clear();
        } else {
            // Preserve enough restored rows for both the requested checkpoint
            // and the final prompt tail. The live vector is trimmed after
            // prefill; the snapshot copy is independently trimmed at save.
            const size_t old_rows = spec_feat_window_.size() / (size_t) feat_row;
            spec_old_rows_for_final = std::max(0, w_.n_swa - n_total);
            const int old_rows_for_snap = save_snapshot
                ? std::max(0, w_.n_swa - snap_tokens) : 0;
            const size_t keep_rows = std::min(
                old_rows,
                (size_t) std::max(spec_old_rows_for_final,
                                  old_rows_for_snap));
            if (old_rows > keep_rows) {
                const size_t drop_floats = (old_rows - keep_rows) * (size_t) feat_row;
                const size_t keep_floats = keep_rows * (size_t) feat_row;
                std::memmove(spec_feat_window_.data(),
                             spec_feat_window_.data() + drop_floats,
                             keep_floats * sizeof(float));
                spec_feat_window_.resize(keep_floats);
            }
        }
    }
    const bool timing = env_flag_enabled("LUCE_DS4_TIMING");
    const auto phase_t0 = Clock::now();
    DeepSeek4StepTelemetry tel_acc;
    int steps = 0;
    bool capture_band_scratch_released = false;

    bool snapshot_saved = false;
    bool late_context_chunk_logged = false;
    // Decoder SWA bounded replay (bounded_replay_cut). Prompts that save a
    // snapshot before their end keep the exact path.
    const int replay_cut = bounded_replay_cut();  // the last layer every prompt row runs
    const int replay_from = n_total - w_.n_swa;  // prompt index of the first replay row
    if (env_flag_enabled("LUCE_DS41_DECODER_BOUNDED_REPLAY")) {
        static bool logged = false;
        if (!logged) {
            logged = true;
            std::fprintf(stderr, "[deepseek4] decoder bounded replay requested: cut=%d n_swa=%d n_layer=%d\n",
                         replay_cut, w_.n_swa, w_.n_layer);
        }
    }
    const bool replay = bounded_replay_runs(images != nullptr) &&
        replay_from >= DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS &&
        !(save_snapshot && snap_pos < kv_offset + n_total);
    DeepSeek4LayerMajorTail replay_tail;
    struct ReplayFloorReset {
        DeepSeek4Cache * cache = nullptr;
        ~ReplayFloorReset() {
            if (cache) for (DeepSeek4LayerCache & lc : cache->layers) lc.swa_floor = 0;
        }
    } replay_floor_reset;
    if (replay) {
        replay_floor_reset.cache = &cache_;
        std::fprintf(stderr,
                     "[deepseek4] decoder bounded replay: %d rows through layers 0-%d, "
                     "last %d through all %d (floor=%d)\n",
                     replay_from, replay_cut, n_total - replay_from, w_.n_layer,
                     kv_offset + replay_from);
    }
    // The size of the chunk at prompt offset i (position pos): the scratch
    // bound, then every boundary a snapshot, a restore or a DSpark capture
    // needs.
    const auto plan_chunk = [&](int i, int pos, bool snapshot_saved) {
        int n_tok = bound_hybrid_scratch
            ? deepseek4_hybrid_prefill_step_tokens(chunk, pos, n_total - i)
            : std::min(chunk, n_total - i);
        // Keep the final heterogeneous band large enough for expert-major
        // execution. A tiny (<512) remainder falls back to grouped
        // mul_mat_id; the qualified affine MMQ path is deliberately disabled
        // there and a full 256-expert duplicate stack makes that tail far more
        // expensive than slightly rebalancing the preceding chunk.
        const int tail_tokens = n_total - (i + n_tok);
        if (moe_hybrid_ && capture_spec && !replay &&
            tail_tokens > 0 && tail_tokens < 512 &&
            n_tok >= 1024 - tail_tokens) {
            n_tok -= 512 - tail_tokens;
        }
        // A snapshot must represent an exact token boundary. Split a batched
        // prefill chunk when the requested boundary falls inside it.
        if (save_snapshot && !snapshot_saved &&
            snap_pos > pos && snap_pos < pos + n_tok) {
            n_tok = snap_pos - pos;
        }
        // A batched chunk's numerics depend on where it starts. Start one at
        // every position a later request may restore from, so the chunks after
        // a restore are exactly the ones a cold prefill of the prompt runs.
        n_tok = restore_safe_prefill_tokens(pos, n_tok, restore_points);
        // The replay rows start a chunk of their own.
        if (replay && i < replay_from && i + n_tok > replay_from) {
            n_tok = replay_from - i;
        }
        if (capture_spec) {
            const bool batch_final_capture =
                supports_batched_spec_feature_capture(
                    w_.moe_hybrid, cache_.prefill_mode, n_tok);
            n_tok = capture_safe_prefill_tokens(
                i, n_tok, spec_final_from, batch_final_capture,
                save_snapshot && !snapshot_saved,
                spec_snap_from, spec_snap_to);
        }
        // The replay rows run as one batch: a split could leave a piece too
        // small for the batched attention that models the floor.
        if (replay && i >= replay_from) n_tok = n_total - i;

        return n_tok;
    };
    // A chunk that needs no logits and no DSpark capture only moves the
    // prompt forward: consecutive ones run as one whole-prompt layer-major
    // pass (deepseek4_prefill_layer_major), which reads each streamed expert
    // once instead of once per chunk.
    const bool layer_major_prompt =
        layer_range_hybrid && !images && cache_.prefill_mode == PrefillAttentionMode::Dense;
    const auto plain_chunk = [&](int i, int n_tok, bool snapshot_saved) {
        const bool at_snap = save_snapshot && !snapshot_saved && kv_offset + i + n_tok >= snap_pos;
        const bool capture = capture_spec &&
            (i + n_tok > spec_final_from ||
             (!snapshot_saved && i < spec_snap_to && i + n_tok > spec_snap_from));
        return n_tok >= DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS && i + n_tok < n_total && !at_snap && !capture;
    };
    int whole_prompt_rows = 0;
    // Opt-in whole-prompt scheduling: each numerical band stays bounded, but
    // encoder layers finish all bands before dependency-pruned decoder layers.
    if (env_flag_enabled("LUCE_DS41_MONOLITHIC_MULTI_BAND") &&
        env_flag_enabled("LUCE_DS41_MONOLITHIC_LAYER_MAJOR") &&
        !moe_hybrid_ && !images && !capture_spec && !save_snapshot && !replay &&
        cache_.prefill_mode == PrefillAttentionMode::Dense && pos == 0 && kv_offset == 0 &&
        n_total > base_chunk) {
        const auto bands = ds4_plan_prompt_bands(n_total, base_chunk,
            DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS, DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS,
            env_flag_enabled("LUCE_DS41_MERGE_SMALL_TAIL") ? 512 : 0);
        if (bands.empty()) return -1;
        if (io.is_cancelled()) return pos;
        const auto whole_embed_t0 = Clock::now();
        std::vector<float> embed;
        std::unique_ptr<AdmittedHostPayload> pinned_embed;
        float *embedding = nullptr;
        if (w_.adaptive_runtime) {
            const size_t bytes = size_t(w_.n_embd) * size_t(n_total) * sizeof(float);
            auto ticket = ggml_backend_cuda_reserve_workspace(
                backend_, AdmittedHostPayload::page_charge(bytes),
                ggml_cuda_workspace_kind::HostPhysical);
            if (!ticket)
                throw std::runtime_error("prompt embeddings lack mandatory physical admission");
            pinned_embed = std::make_unique<AdmittedHostPayload>(
                w_.adaptive_runtime->owner_metadata_pool(), bytes, std::move(ticket),
                [this] { ggml_backend_synchronize(backend_); });
            embedding = static_cast<float *>(pinned_embed->data());
        } else {
            embed.resize(size_t(w_.n_embd) * size_t(n_total));
            embedding = embed.data();
        }
        if (!w_.embedder.embed(tokens.data(), n_total, embedding))
            return -1;
        const auto whole_embed_us = elapsed_us(whole_embed_t0, Clock::now());
        DeepSeek4StepTelemetry step_tel;
        std::vector<float> logits;
        if (!deepseek4_prefill_layer_major(
                backend_, cfg_.device.gpu, w_, cache_, embedding, tokens.data(), 0, bands,
                timing ? &step_tel : nullptr, nullptr, nullptr, nullptr, -1, nullptr, &logits,
                pinned_embed ? nullptr : &embed,
                pinned_embed ? std::function<void()>([&] { pinned_embed->release(); })
                             : std::function<void()>{}))
            return -1;
        last_logits_ = std::move(logits);
        last_logits_pos_ = cache_.cur_pos;
        if (timing) {
            step_tel.embed_us += whole_embed_us;
            add_deepseek4_step_telemetry(tel_acc, step_tel);
            steps += (int)bands.size();
        }
        pos += n_total;
        whole_prompt_rows = n_total;
        std::fprintf(stderr, "[deepseek4] monolithic whole prompt: %d rows in %zu bands\n", n_total,
                     bands.size());
    }
    for (int i = whole_prompt_rows; i < n_total;) {
        if (io.is_cancelled())
            return pos;

        if (layer_major_prompt) {
            std::vector<int> bands;
            int span = 0;
            while (i + span < n_total) {
                const int n = plan_chunk(i + span, pos + span, snapshot_saved);
                if (!plain_chunk(i + span, n, snapshot_saved)) break;
                if (!bands.empty() && span + n > DS4_LAYER_MAJOR_PROMPT_SPAN) break;
                bands.push_back(n);
                span += n;
            }
            // The replay rows ride along as the pass's last band for layers
            // [0, cut]; the chunk below then runs only the layers past it.
            const bool with_tail = replay && !bands.empty() &&
                i + span == replay_from && n_total - replay_from >= DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS;
            const int tail_rows = with_tail ? n_total - replay_from : 0;
            // The tail joins the last band when it fits (one weight read per
            // layer for both), else it is a band of its own.
            const bool tail_merged = with_tail &&
                bands.back() + tail_rows <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS;
            if (tail_merged) bands.back() += tail_rows;
            else if (with_tail) bands.push_back(tail_rows);
            if (bands.size() >= 2 || (replay && !bands.empty())) {
                const int pass_rows = span + tail_rows;
                std::vector<float> embed((size_t) w_.n_embd * (size_t) pass_rows);
                if (!w_.embedder.embed(tokens.data() + i, pass_rows, embed.data())) return -1;
                DeepSeek4StepTelemetry step_tel;
                replay_tail = DeepSeek4LayerMajorTail{};
                replay_tail.rows = tail_rows;
                if (!deepseek4_prefill_layer_major(
                        backend_, cfg_.device.gpu, w_, cache_, embed.data(), tokens.data() + i, pos,
                        bands, timing ? &step_tel : nullptr, moe_hybrid_.get(),
                        expert_runtime_.compute ? &expert_runtime_ : nullptr, routing_stats_.get(),
                        replay ? replay_cut + 1 : -1, with_tail ? &replay_tail : nullptr)) {
                    std::fprintf(stderr, "[deepseek4] prefill step failed at pos=%d\n", pos);
                    return -1;
                }
                if (with_tail) {
                    // The tail's rows have run layers [0, cut]; the chunk
                    // below runs the rest from their residual.
                    if (tail_merged) bands.back() -= tail_rows;
                    else bands.pop_back();
                    cache_.cur_pos = pos + span;
                    std::fprintf(stderr, "[deepseek4] replay single pass: %d tail rows %s the last band\n",
                                 tail_rows, tail_merged ? "merged into" : "after");
                }
                std::fprintf(stderr, "[deepseek4] layer-major prefill: %d tokens in %zu bands at pos=%d\n",
                             span, bands.size(), pos);
                if (timing) {
                    add_deepseek4_step_telemetry(tel_acc, step_tel);
                    steps += (int) bands.size();
                }
                pos += span;
                i += span;
                continue;
            }
        }

        int n_tok = plan_chunk(i, pos, snapshot_saved);
        if (!late_context_chunk_logged && n_tok < chunk &&
            pos >= 32768 && n_total - i >= chunk) {
            late_context_chunk_logged = true;
            std::fprintf(stderr,
                         "[deepseek4] late-context prefill pressure bound: "
                         "chunk %d->%d at pos=%d\n",
                         chunk, n_tok, pos);
        }
        bool chunk_has_image = false;
        if (images) {
            n_tok = vision::atomic_image_chunk(images->spans(), uint64_t(pos), n_tok,
                                               uint64_t(n_total - i), image_capacity);
            if (!n_tok) return -1;
            // An image batch cannot capture DSpark features, so end it at its
            // last image: the text after the image then prefills (and
            // captures) as ordinary chunks.
            const uint64_t last_image_end =
                vision::last_image_end_in(images->spans(), uint64_t(pos), uint64_t(pos + n_tok));
            chunk_has_image = last_image_end != 0;
            if (chunk_has_image && capture_spec && last_image_end < uint64_t(pos + n_tok)) {
                n_tok = int(last_image_end - uint64_t(pos));
            }
            // The drafter reads the newest rows as one contiguous window, so
            // rows from before an image cannot sit next to rows after it.
            if (chunk_has_image) spec_feat_window_.clear();
        }

        // Bulk prompt graphs and the final DSpark feature-capture graph have
        // different HC/owner arena shapes. Once all earlier chunks are
        // complete, retire their reusable prefill arenas before entering the
        // final capture band. Keeping both generations resident can cost more
        // than 300 MiB and needlessly makes the highest-throughput expert
        // placement fail only on the last chunk.
        const bool entering_final_capture_band =
            capture_spec && i > 0 &&
            i + n_tok > spec_final_from;
        if (entering_final_capture_band &&
            !capture_band_scratch_released) {
            deepseek4_release_prefill_scratch(cache_, moe_hybrid_.get());
            capture_band_scratch_released = true;
            std::fprintf(stderr,
                         "[deepseek4] released bulk prefill scratch before "
                         "final DSpark capture band\n");
        }

        // Embed tokens
        std::vector<float> embed(w_.n_embd * n_tok);
        const auto embed_t0 = Clock::now();
        const bool embedded = images
            ? images->embed_chunk(w_.embedder, size_t(i), n_tok, embed.data(),
                                  [&] { return io.is_cancelled(); })
            : w_.embedder.embed(tokens.data() + i, n_tok, embed.data());
        if (!embedded) return -1;
        DeepSeek4StepTelemetry step_tel;
        if (timing) step_tel.embed_us = elapsed_us(embed_t0, Clock::now());

        // Only the terminal chunk (or an exact snapshot boundary) feeds a
        // sampler.  Avoid streaming the 129K-vocabulary output projection
        // through every earlier long-prefill chunk.
        const bool at_snap_boundary =
            save_snapshot && !snapshot_saved && pos + n_tok >= snap_pos;
        const bool need_logits = i + n_tok >= n_total || at_snap_boundary;
        std::vector<float> logits;
        bool ok = false;
        std::vector<float> hc_state;
        Ds4VerifyHooks spec_hooks;
        std::vector<float> spec_cap;
        Ds4VerifyHooks * hp = nullptr;
        const bool capture_final = i + n_tok > spec_final_from;
        const bool capture_snapshot =
            !snapshot_saved && i < spec_snap_to &&
            i + n_tok > spec_snap_from;
        if (capture_spec && !chunk_has_image &&
            (capture_final || capture_snapshot)) {
            spec_hooks.capture_layer_ids = &spec_drafter_->capture_layer_ids;
            spec_hooks.capture_out = &spec_cap;
            int capture_begin = n_tok;
            int capture_end = 0;
            if (capture_final) {
                capture_begin = std::min(
                    capture_begin, std::max(0, spec_final_from - i));
                capture_end = n_tok;
            }
            if (capture_snapshot) {
                capture_begin = std::min(
                    capture_begin, std::max(0, spec_snap_from - i));
                capture_end = std::max(
                    capture_end, std::min(n_tok, spec_snap_to - i));
            }
            spec_hooks.capture_token_begin = capture_begin;
            spec_hooks.capture_token_end = capture_end;
            hp = &spec_hooks;
        }
        // DSpark consumes the final SWA-width target features directly. Keep
        // the high-throughput native affine MMQ on bulk chunks, but evaluate
        // any feature-capture band through the established affine fallback so
        // an experimental expert kernel cannot poison the speculative handoff.
        static const bool affine_capture_enabled =
            env_flag_enabled("LUCE_CUDA_MMQ_FP2_AFFINE_CAPTURE");
        affine_mmq_scope.set_enabled(hp == nullptr || affine_capture_enabled);
        const bool replay_chunk = replay && i >= replay_from;
        for (int il = replay_cut + 1; replay_chunk && il < w_.n_layer; ++il) {
            cache_.layers[(size_t) il].swa_floor = kv_offset + replay_from;
        }
        const bool tail_chunk = replay_chunk && replay_tail.rows == n_tok && i == replay_from;
        DeepSeek4LayerMajorBand tail_band;
        if (tail_chunk) {
            tail_band.staggered_pre = &replay_tail.pre;
            tail_band.selection_first = replay_tail.selection_first;
            tail_band.selection_columns = replay_tail.selection_columns;
            cache_.layer_major_band = &tail_band;
        }
        if (layer_range_hybrid) {
            ok = deepseek4_step_layer_range(
                backend_, cfg_.device.gpu, w_, cache_, hc_state,
                tail_chunk ? replay_tail.residual.data() : embed.data(), n_tok, pos,
                tail_chunk ? replay_cut + 1 : 0, w_.n_layer, need_logits ? &logits : nullptr,
                tokens.data() + i,
                timing ? &step_tel : nullptr,
                /*allow_decode_graph_reuse=*/true, hp,
                moe_hybrid_.get(),
                expert_runtime_.compute ? &expert_runtime_ : nullptr,
                routing_stats_.get(), images ? images->spans() : vision::ImageSpanView{});
        } else if (moe_hybrid_) {
            ok = deepseek4_step(backend_, cfg_.device.gpu, w_, cache_, embed.data(), n_tok, pos, logits,
                                moe_hybrid_.get(), tokens.data() + i,
                                &stream_engine_,
                                timing ? &step_tel : nullptr,
                                routing_stats_.get(),
                                hp,
                                expert_runtime_.compute ? &expert_runtime_ : nullptr,
                                need_logits);
        } else if (env_flag_enabled("LUCE_DS41_MONOLITHIC_LAYER_MAJOR") &&
                   !images && !hp && !save_snapshot && pos == 0 && i == 0 &&
                   n_tok == n_total && n_tok >= DS4_MIN_LAYER_MAJOR_PREFILL_TOKENS &&
                   n_tok <= DS4_MAX_LAYER_MAJOR_PREFILL_TOKENS && need_logits) {
            ok = deepseek4_prefill_layer_major(
                backend_, cfg_.device.gpu, w_, cache_, embed.data(), tokens.data(), pos,
                {n_tok}, timing ? &step_tel : nullptr, nullptr, nullptr, nullptr,
                -1, nullptr, &logits, &embed);
        } else {
            ok = deepseek4_step_layer_range(backend_, cfg_.device.gpu, w_, cache_, hc_state,
                                            embed.data(), n_tok, pos,
                                            0, w_.n_layer,
                                            need_logits ? &logits : nullptr,
                                            tokens.data() + i,
                                            timing ? &step_tel : nullptr,
                                            cache_.prefill_mode != PrefillAttentionMode::Sparse, hp,
                                            /*moe_hybrid=*/nullptr, /*expert_runtime=*/nullptr,
                                            /*routing_stats=*/nullptr,
                                            images ? images->spans() : vision::ImageSpanView{});
        }
        cache_.layer_major_band = nullptr;
        if (tail_chunk) replay_tail = DeepSeek4LayerMajorTail{};
        for (int il = replay_cut + 1; replay_chunk && il < w_.n_layer; ++il) {
            cache_.layers[(size_t) il].swa_floor = 0;
        }
        if (ok && hp && !spec_cap.empty()) {
            const int feat_row = spec_drafter_->n_target_layers * w_.n_embd;
            for (int t = 0; t < n_tok; ++t) {
                const int token_index = i + t;
                const bool keep_for_final = token_index >= spec_final_from;
                const bool keep_for_snapshot =
                    !snapshot_saved && token_index >= spec_snap_from &&
                    token_index < spec_snap_to;
                if (!keep_for_final && !keep_for_snapshot) continue;
                spec_feat_window_.insert(spec_feat_window_.end(),
                    spec_cap.begin() + (size_t) t * feat_row,
                    spec_cap.begin() + (size_t) (t + 1) * feat_row);
            }
        }
        if (!ok) {
            std::fprintf(stderr, "[deepseek4] prefill step failed at pos=%d\n", pos);
            return -1;
        }
        if (timing) {
            add_deepseek4_step_telemetry(tel_acc, step_tel);
            steps++;
        }
        if (need_logits) {
            last_logits_ = std::move(logits);
        }
        pos += n_tok;
        last_logits_pos_ = cache_.cur_pos;
        i += n_tok;
        if (save_snapshot && !snapshot_saved && pos == snap_pos) {
            snapshot_saved = snapshot_save(snap_slot);
            if (!snapshot_saved) {
                std::fprintf(stderr,
                             "[deepseek4] failed to save snapshot slot=%d pos=%d\n",
                             snap_slot, snap_pos);
            } else if (capture_spec) {
                // Discard checkpoint-only rows once their snapshot is saved.
                // Retain just the already-captured prefix of the final SWA
                // window, so distant checkpoints do not bridge a huge gap in
                // host feature memory.
                const int processed = i;
                const int final_new_rows =
                    std::max(0, processed - spec_final_from);
                keep_spec_feature_tail(
                    spec_feat_window_,
                    (size_t) spec_old_rows_for_final +
                    (size_t) final_new_rows);
            }
        }
        // Completed chunks retain model/KV/HC state in backend buffers, not
        // in the CUDA operator pool. Growing context-dependent temporaries
        // can strand smaller legacy-pool blocks across successive chunks.
        // Retire captured executables/memos and only returned pool blocks at
        // this synchronized boundary; leave reusable gallocr arenas intact.
        if (vision_ && bound_hybrid_scratch && n_tok >= 512 &&
            kv_offset + n_total > 4096 &&
            moe_hybrid_->cold_backend &&
            moe_hybrid_->cold_backend != backend_) {
            ggml_backend_synchronize(backend_);
            ggml_backend_synchronize(moe_hybrid_->cold_backend);
            ggml_backend_cuda_trim_pool(backend_);
            ggml_backend_cuda_trim_pool(moe_hybrid_->cold_backend);
        }
    }
    if (const char * prefix = std::getenv("LUCE_DS41_PREFILL_LOGITS_PREFIX")) {
        static unsigned diagnostic_index = 0;
        char path[4096];
        const int length = std::snprintf(path, sizeof(path), "%s-%u.bin", prefix, diagnostic_index++);
        if (!*prefix || length < 0 || (size_t)length >= sizeof(path) || last_logits_.empty()) return -1;
        FILE * file = std::fopen(path, "wbx");
        if (!file) return -1;
        const bool written = std::fwrite(last_logits_.data(), sizeof(float), last_logits_.size(), file) == last_logits_.size();
        const bool closed = std::fclose(file) == 0;
        if (!written || !closed) return -1;
        std::fprintf(stderr, "[ds41-logits] prefill pos=%d values=%zu file=%s\n", pos, last_logits_.size(), path);
    }
    keep_spec_feature_tail(spec_feat_window_,
                           (size_t) std::max(0, w_.n_swa));
    if (timing && capture_spec &&
        !spec_feat_window_.empty()) {
        size_t nonfinite = 0;
        double square_sum = 0.0;
        float min_value = std::numeric_limits<float>::infinity();
        float max_value = -std::numeric_limits<float>::infinity();
        for (float value : spec_feat_window_) {
            if (!std::isfinite(value)) {
                ++nonfinite;
                continue;
            }
            square_sum += (double) value * (double) value;
            min_value = std::min(min_value, value);
            max_value = std::max(max_value, value);
        }
        const size_t finite = spec_feat_window_.size() - nonfinite;
        std::fprintf(stderr,
                     "[deepseek4] prefill DSpark feature tail: values=%zu "
                     "nonfinite=%zu rms=%.4f min=%.4f max=%.4f\n",
                     spec_feat_window_.size(), nonfinite,
                     finite ? std::sqrt(square_sum / (double) finite) : 0.0,
                     finite ? min_value : 0.0f,
                     finite ? max_value : 0.0f);
    }
    if (timing) {
        log_deepseek4_step_telemetry("prefill", n_total, steps, elapsed_s(phase_t0), tel_acc);
    }
    // Prompts wider than one verify step (DS4_CONSERVATIVE_VERIFY_MAX_TOKENS)
    // ran a layer-major prefill; its arenas are not reused by decode or
    // verify graphs, so retire them here regardless of the decode mode.
    if (n_total > DS4_CONSERVATIVE_VERIFY_MAX_TOKENS) {
        deepseek4_release_prefill_scratch(cache_, moe_hybrid_.get());
    }
    log_route_counts("prefill");
    return pos;
}

bool DeepSeek4Backend::do_decode(int committed, int n_gen,
                                  const std::vector<int32_t> & history_prefix,
                                  std::vector<int32_t> & out_tokens,
                                  const DaemonIO & io,
                                  ThinkingBudget & budget) {
    const DeepSeek4RoctxPhaseScope roctx_phase(InferencePhase::Decode);
    const bool timing = env_flag_enabled("LUCE_DS4_TIMING");
    const auto phase_t0 = Clock::now();
    DeepSeek4StepTelemetry tel_acc;
    int steps = 0;
    const bool process_logits = sampler_.needs_logit_processing();
    std::vector<int32_t> history;
    if (process_logits) {
        history = history_prefix;
        if (n_gen > 0) {
            history.reserve(history.size() + (size_t)n_gen);
        }
    }

    // Cluster lockstep: rank 0 samples and
    // broadcasts every token with its stop flags; workers adopt them, so all
    // ranks leave the loop on the same step for the same reason.
    const bool cluster = cluster_active();
    const bool worker = cluster_worker();
    const uint64_t cluster_req = hooks_ ? hooks_->current_request() : 0;

    const luce::deepseek4::quality::ForcedDecode quality(n_gen, w_.n_vocab);
    if (quality.active() && cluster)
        throw std::runtime_error("quality forced decode does not support cluster execution");
    if (quality.active() && last_logits_.size() != size_t(w_.n_vocab))
        throw std::runtime_error("quality forced decode requires full prefill seed logits");
    for (int generated = 0; generated < n_gen; generated++) {
        if (!cluster && io.is_cancelled()) break;

        // Get last logits and sample
        std::vector<float> logits;
        if (generated == 0 && !last_logits_.empty()) {
            logits = last_logits_;
        } else {
            std::vector<float> embed(w_.n_embd);
            int32_t tok_to_eval = out_tokens.empty() ? 0 : out_tokens.back();
            const auto embed_t0 = Clock::now();
            w_.embedder.embed(&tok_to_eval, 1, embed.data());
            DeepSeek4StepTelemetry step_tel;
            if (timing) step_tel.embed_us = elapsed_us(embed_t0, Clock::now());

            const int pos = std::max(0, committed + generated - 1);
            bool ok = false;
            if (moe_hybrid_ && (expert_runtime_.compute || expert_backend_)) {
                std::vector<float> hc_state;
                ok = deepseek4_step_layer_range(
                    backend_, cfg_.device.gpu, w_, cache_, hc_state,
                    embed.data(), 1, pos,
                    0, w_.n_layer, &logits,
                    &tok_to_eval,
                    timing ? &step_tel : nullptr,
                    /*allow_decode_graph_reuse=*/true, nullptr,
                    moe_hybrid_.get(),
                    expert_runtime_.compute ? &expert_runtime_ : nullptr,
                    routing_stats_.get());
            } else if (moe_hybrid_) {
                ok = deepseek4_step(backend_, cfg_.device.gpu, w_, cache_, embed.data(), 1,
                                    pos, logits,
                                    moe_hybrid_.get(), &tok_to_eval,
                                    &stream_engine_,
                                    timing ? &step_tel : nullptr,
                                    routing_stats_.get(),
                                    nullptr,
                                    expert_runtime_.compute ? &expert_runtime_ : nullptr);
            } else {
                std::vector<float> hc_state;
                ok = deepseek4_step_layer_range(backend_, cfg_.device.gpu, w_, cache_, hc_state,
                                                embed.data(), 1, pos,
                                                0, w_.n_layer, &logits,
                                                &tok_to_eval,
                                                timing ? &step_tel : nullptr);
            }
            if (!ok) {
                std::fprintf(stderr, "[deepseek4] decode step failed\n");
                return false;
            }
            if (timing) {
                add_deepseek4_step_telemetry(tel_acc, step_tel);
                steps++;
            }
        }

        if (quality.active()) {
            if (logits.size() != size_t(w_.n_vocab))
                throw std::runtime_error("quality decode vocabulary size mismatch");
            if (cache_.cur_pos != committed + generated)
                throw std::runtime_error("quality decode KV position mismatch");
            quality.dump(generated, cache_.cur_pos, logits);
        }
        int32_t next_token = 0;
        uint8_t decision_flags = 0;
        const auto sample_t0 = Clock::now();
        if (worker) {
            // Workers never sample: the head's token arrives in DecisionMsg.
            std::string err;
            if (!hooks_->decide_next_token(cluster_req, (uint32_t) generated,
                                           logits.data(), w_.n_vocab, sampler_,
                                           /*is_eos_candidate_unused=*/false,
                                           next_token, decision_flags, &err)) {
                std::fprintf(stderr, "[deepseek4] cluster decision missing at step %d: %s\n",
                             generated, err.c_str());
                return false;
            }
            if (next_token < 0 || next_token >= w_.n_vocab) {
                std::fprintf(stderr, "[deepseek4] cluster decision token %d out of range at step %d\n",
                             next_token, generated);
                return false;
            }
        } else if (process_logits) {
            next_token = sample_logits(logits.data(), w_.n_vocab, sampler_,
                                       history, sampler_rng_);
        } else {
            float max_val = logits[0];
            for (int i = 1; i < w_.n_vocab; i++) {
                if (logits[i] > max_val) {
                    max_val = logits[i];
                    next_token = i;
                }
            }
        }
        if (timing) tel_acc.sample_us += elapsed_us(sample_t0, Clock::now());

        // Account only output tokens, before recording their emitted values
        // in penalty history. The controller also covers the first seed. In a
        // cluster the head alone checks cancel (it travels in the decision
        // flags) and applies the budget: a worker's token already carries both.
        if (!cluster && io.is_cancelled()) break;
        if (!worker) next_token = budget.apply(next_token).token;
        if (quality.active()) next_token = quality.tokens[size_t(generated)];

        if (process_logits) {
            history.push_back(next_token);
        }
        if (generated > 0) {
            // The forward above advanced cache_ through the previously
            // emitted token. Retain its logits so a later manual/continued
            // snapshot can resume at exactly cache_.cur_pos.
            last_logits_ = std::move(logits);
            last_logits_pos_ = cache_.cur_pos;
        }
        out_tokens.push_back(next_token);
        const auto emit_t0 = Clock::now();
        io.emit(next_token);
        if (timing) tel_acc.emit_us += elapsed_us(emit_t0, Clock::now());

        const bool eos = !quality.active() && deepseek4_is_eos_tok(next_token, w_);
        if (cluster && !worker) {
            // Head: publish the decision. Cancel is only ever evaluated here
            // (workers have no client) and travels in the flags.
            const bool cancel = io.is_cancelled();
            const bool is_final = eos || cancel || generated + 1 >= n_gen;
            decision_flags = cluster::make_decision_flags(
                eos, /*stop=*/false, cancel, budget.forced_close(), is_final);
            std::string err;
            if (!hooks_->decide_next_token(cluster_req, (uint32_t) generated,
                                           logits.data(), w_.n_vocab, sampler_,
                                           /*is_eos_candidate_unused=*/eos,
                                           next_token, decision_flags, &err)) {
                std::fprintf(stderr, "[deepseek4] cluster decision broadcast failed at step %d: %s\n",
                             generated, err.c_str());
                return false;
            }
        }
        if (cluster) {
            // Every rank leaves the loop on the same step for the same reason.
            if (decision_flags & (cluster::kDecisionEos | cluster::kDecisionStop |
                                  cluster::kDecisionCancel)) {
                break;
            }
            continue;
        }
        if (eos) {
            break;
        }
    }
    if (timing) {
        log_deepseek4_step_telemetry("decode", (int)out_tokens.size(), steps, elapsed_s(phase_t0), tel_acc);
    }
    log_route_counts("decode");
    return true;
}

struct DeepSeek4Backend::ForegroundHandle {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    std::shared_ptr<luce::deepseek4::maintenance::IdleState> state;
    std::weak_ptr<luce::deepseek4::AdaptiveMixedRegistry> registry;
    std::shared_ptr<MandatoryWorkspaceCudaProvider> workspace;
    bool adaptive = false;
#endif
};

void DeepSeek4Backend::publish_foreground_handle() {
    auto handle = std::make_shared<ForegroundHandle>();
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (w_.adaptive_runtime) {
        handle->state = w_.adaptive_runtime->maintenance_state();
        handle->registry = w_.adaptive_runtime;
        handle->workspace = mandatory_workspace_provider_;
        handle->adaptive = true;
    }
#endif
    std::atomic_store_explicit(&foreground_handle_, std::move(handle), std::memory_order_release);
}

void DeepSeek4Backend::clear_foreground_handle() {
    std::atomic_store_explicit(&foreground_handle_, std::shared_ptr<ForegroundHandle>{}, std::memory_order_release);
}

bool DeepSeek4Backend::idle_cache_under_memory_pressure() const {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    auto handle=std::atomic_load_explicit(&foreground_handle_,std::memory_order_acquire);
    auto registry=handle?handle->registry.lock():nullptr;
    if(!registry)return false;
    const auto snapshot=registry->maintenance_snapshot();
    return pressure_requires_idle_cache_spill(snapshot.memory_decision,
        snapshot.memory_sample_valid,snapshot.memory_sample_age_ms,
        workspace_growth_active_);
#else
    return false;
#endif
}

ModelBackend::ServingReadiness DeepSeek4Backend::serving_readiness() const {
    auto handle = std::atomic_load_explicit(&foreground_handle_, std::memory_order_acquire);
    if (!handle) return {false, "loading_or_parked"};
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (handle->adaptive) {
        auto registry = handle->registry.lock();
        if (!registry) return {false, "stopping"};
        if(handle->workspace&&handle->workspace->bank()->snapshot().poisoned)
            return {false,"mandatory_workspace_failed"};
        if (registry->inference_poisoned()) return {false, "expert_execution_failed"};
        // Recoverable expert holes are demand-loaded by the execution owner.
        // Pressure drain is queued admission, not an HTTP rejection.
    }
#endif
    return {true, "ready"};
}

luce::deepseek4::RollbackStatus DeepSeek4Backend::request_expert_rollback(int layer, int expert, uint64_t version) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    auto handle = std::atomic_load_explicit(&foreground_handle_, std::memory_order_acquire);
    auto registry = handle ? handle->registry.lock() : nullptr;
    if (!registry) throw std::logic_error("adaptive expert registry is unavailable");
    return registry->request_expert_rollback(layer, expert, version);
#else
    throw ExpertRollbackUnsupported();
#endif
}

std::optional<luce::deepseek4::RollbackStatus> DeepSeek4Backend::expert_rollback_status(uint64_t operation) const {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    auto handle = std::atomic_load_explicit(&foreground_handle_, std::memory_order_acquire);
    auto registry = handle ? handle->registry.lock() : nullptr;
    if (!registry) throw std::logic_error("adaptive expert registry is unavailable");
    return registry->expert_rollback_status(operation);
#else
    throw ExpertRollbackUnsupported();
#endif
}

luce::common::ExpertUsageSnapshot DeepSeek4Backend::expert_usage_snapshot() const {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    auto handle = std::atomic_load_explicit(&foreground_handle_, std::memory_order_acquire);
    auto registry = handle ? handle->registry.lock() : nullptr;
    if (!registry) throw std::logic_error("adaptive expert registry is unavailable");
    return registry->expert_usage_snapshot();
#else
    throw ExpertRollbackUnsupported();
#endif
}

luce::deepseek4::ExpertRollbackInfo DeepSeek4Backend::expert_rollback_info(int layer, int expert) const {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    auto handle = std::atomic_load_explicit(&foreground_handle_, std::memory_order_acquire);
    auto registry = handle ? handle->registry.lock() : nullptr;
    if (!registry) throw std::logic_error("adaptive expert registry is unavailable");
    return registry->expert_rollback_info(layer, expert);
#else
    throw ExpertRollbackUnsupported();
#endif
}

std::string DeepSeek4Backend::serving_metrics_json() const {
    nlohmann::json out = nlohmann::json::object();
    out["vision"] = {{"enabled", image_capable_}, {"on_demand", lazy_vision_},
        {"workspace_reserved_bytes", w_.admitted_vision_workspace_bytes},
        {"resident_weight_bytes", vision_resident_bytes_.load()},
        {"retained_backend_workspace_bytes", vision_backend_workspace_bytes_.load()},
        {"loads", vision_loads_.load()}, {"unloads", vision_unloads_.load()},
        {"idle_timeout_seconds", 60}};
    out["cohort_mxfp8_hilo"] = {
        {"policy", ds41_hilo_policy_name(w_.ds41_hilo_policy)},
        {"effective_admission", w_.admitted_cohort_mxfp8_hilo},
        {"allocation_union_complete", w_.admitted_cohort_mxfp8_hilo_allocation},
        {"payload_receipts", w_.mxfp8_hilo_receipts.size()},
        {"rows", 12}, {"roles", "q_b,output_b,shared_down,whole_engram"},
        {"model_quality", w_.admitted_cohort_mxfp8_hilo ? "experimental_unvalidated" : "native_baseline"}};
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    // Process totals include admission/startup fixtures. Qualification compares
    // ready/final samples to establish actual request-path usage.
    out["indexer"] = {{"process_direct_paged_launches",
        ggml_backend_cuda_get_indexer_direct_paged_launch_count()}};
    auto handle = std::atomic_load_explicit(&foreground_handle_, std::memory_order_acquire);
    if (!handle || !handle->adaptive) return out.dump();
    auto registry = handle->registry.lock();
    if (!registry) return out.dump();
    const auto snapshot = registry->maintenance_snapshot();
    out["maintenance"] = {
        {"sampler_present", snapshot.sampler_present},
        {"samples_offered", snapshot.samples_offered},
        {"samples_dropped", snapshot.samples_dropped},
        {"idle_evaluated", snapshot.idle_evaluated},
        {"idle_cancelled", snapshot.idle_cancelled},
        {"idle_errors", snapshot.idle_errors},
        {"idle_dwell_resets", snapshot.idle_dwell_resets},
        {"sample_records_processed", snapshot.sample_records_processed},
        {"sample_request_transitions", snapshot.sample_request_transitions},
        {"sample_train_request_transitions", snapshot.sample_train_request_transitions},
        {"sample_validation_request_transitions", snapshot.sample_validation_request_transitions},
        {"sample_focus_dropped", snapshot.sample_focus_dropped},
        {"sample_focus_replaced", snapshot.sample_focus_replaced},
        {"sample_duplicate_dropped", snapshot.sample_duplicate_dropped},
        {"sample_request_cap_dropped", snapshot.sample_request_cap_dropped},
        {"sampler_failed", snapshot.sampler_failed},
        {"stopping", snapshot.stopping}, {"poisoned", snapshot.poisoned},
        {"severe_cancel", snapshot.severe_cancel},
        {"foreground", handle->state->foreground.load(std::memory_order_acquire)}};
    const auto &memory = snapshot.memory_sample;
    const auto &pressure = snapshot.memory_decision;
    out["memory"] = {
        {"sample_valid", snapshot.memory_sample_valid},
        {"sample_age_ms", snapshot.memory_sample_age_ms},
        {"available_bytes", memory.available},
        {"cgroup_headroom_bytes", memory.cgroup_headroom},
        {"effective_headroom_bytes", std::min(memory.available, memory.cgroup_headroom)},
        {"workspace_bound", snapshot.workspace_bound},
        {"workspace_capacity_bytes", snapshot.workspace_capacity},
        {"workspace_physical_bytes", snapshot.workspace_physical},
        {"workspace_unallocated_bytes", snapshot.workspace_unallocated},
        {"future_mtp_reserved_bytes", snapshot.future_mtp_reserved},
        {"future_workspace_reserved_bytes", snapshot.future_workspace_reserved},
        {"future_resource_reserved_bytes", snapshot.future_resource_reserved},
        {"host_reserved_bytes", snapshot.host_reserved},
        {"required_unallocated_bytes",
         snapshot.host_reserved + snapshot.future_resource_reserved + snapshot.workspace_unallocated},
        {"sample_additional_reserve_bytes", memory.additional_reserve},
        {"maintenance_paused", snapshot.maintenance_paused},
        {"pause_promotions", pressure.pause_promotions},
        {"reserve_only", pressure.reserve_only},
        {"blocks_admitted_maintenance", luce::common::blocks_admitted_maintenance(pressure)},
        {"severe", pressure.severe},
        {"reason", luce::common::pressure_reason_name(pressure.reason)},
        {"optional_headroom_bytes", pressure.optional_headroom},
        {"reclaim_bytes", pressure.reclaim_bytes},
        {"some_avg10", memory.some_avg10},
        {"full_avg10", memory.full_avg10},
        {"process_swap_bytes", memory.process_swap}};
    const auto &quality = snapshot.quality;
    out["sequence_quality"] = {
        {"enabled", snapshot.sequence_quality_enabled},
        {"reference_baseline_ready", snapshot.sequence_baseline_ready},
        {"pending_update_id", snapshot.sequence_pending_id},
        {"confirmed_updates", snapshot.sequence_confirmed},
        {"rolled_back_updates", snapshot.sequence_rolled_back},
        {"retained_previous_bytes", snapshot.sequence_retained_bytes},
        {"scope", "recorded_short_sequence_sentinel"}};
    out["expert_quality"] = {{"scope", "local_weighted_ffn_only"}, {"sequence", quality.sequence}, {"layer", quality.layer},
        {"expert", quality.expert}, {"outcome", quality.outcome},
        {"current_incumbent_nmse", quality.current_incumbent},
        {"current_candidate_nmse", quality.current_candidate},
        {"older_incumbent_nmse", quality.older_incumbent},
        {"older_candidate_nmse", quality.older_candidate}};
    const auto &coverage = snapshot.baseline;
    out["baseline"] = {{"ready", coverage.ready},
        {"reason_code", static_cast<int>(coverage.reason)},
        {"missing_groups", coverage.missing_groups},
        {"total_groups", coverage.total_groups},
        {"resident_bytes", coverage.resident_bytes},
        {"covered_groups", coverage.covered_groups},
        {"replacement_pending_bytes", coverage.replacement_pending_bytes},
        {"pending_replacement_tokens", coverage.pending_replacement_tokens},
        {"replacement_reclaimed_bytes", coverage.replacement_reclaimed_bytes},
        {"retired_replacement_tokens", coverage.retired_replacement_tokens},
        {"reclaimed_bytes", coverage.reclaimed_bytes},
        {"reloaded_bytes", coverage.reloaded_bytes},
        {"demand_wait_count", coverage.demand_wait_count},
        {"demand_wait_ns", coverage.demand_wait_ns},
        {"demand_loaded_groups", coverage.demand_loaded_groups},
        {"demand_loaded_bytes", coverage.demand_loaded_bytes}};
    out["owner_snapshot_valid"] = snapshot.owner_valid;
    if (snapshot.owner_valid) {
        const auto &churn = snapshot.owner.test_churn;
        out["expert_churn"] = {{"enabled", churn.enabled}, {"seed", churn.seed},
            {"attempts", churn.attempts}, {"demotions", churn.demotions},
            {"upgrade_requests", churn.upgrade_requests},
            {"retirement_enqueued_bytes", churn.retired_bytes}};
        const auto &owner = snapshot.owner;
        const auto &fast=owner.fast;
        out["fast_experts"]={{"scope","sampled_fast1_demand"},{"hints",fast.hints},
            {"queued",fast.queued},{"ready",fast.ready},{"prepared",fast.prepared},
            {"published",fast.published},{"cached",fast.cached},{"cached_bytes",fast.cached_bytes},
            {"evicted",fast.evicted},{"deferrals",fast.deferrals},{"failures",fast.failures},{"dropped",fast.dropped}};
        out["owner"] = {{"steps", owner.steps}, {"published", owner.published},
            {"compact_published", owner.compact_published},
            {"hot_bytes", owner.hot_bytes}, {"hot_versions", owner.hot_versions},
            {"native_resident_bytes", owner.native_resident_bytes},
            {"resident_owned_bytes", owner.resident_owned_bytes},
            {"resident_owned_bytes_scope", "logical_resident_tier_payloads"},
            {"transition_pool", {
                {"physical_bytes", owner.transition_pool.physical_bytes},
                {"free_outputs", owner.transition_pool.free_outputs},
                {"leased_outputs", owner.transition_pool.leased_outputs},
                {"leased_output_bytes", owner.transition_pool.leased_output_bytes},
                {"leased_bytes", owner.transition_pool.leased_bytes},
                {"source_leased", owner.transition_pool.source_leased},
                {"scratch_leased", owner.transition_pool.scratch_leased},
                {"reclaimed_bytes", owner.transition_pool.reclaimed_bytes},
                {"ordinary_reclaimed_bytes", owner.transition_pool.ordinary_reclaimed_bytes},
                {"discarded_credit_bytes", owner.transition_pool.discarded_credit_bytes},
                {"credit_bytes", owner.transition_pool.credit_bytes},
                {"spent_credit_bytes", owner.transition_pool.spent_credit_bytes},
                {"healthy", owner.transition_pool.healthy}}},
            // These are committed journal observations, not all speculative
            // verifier routes. Version counts alone cannot measure traffic.
            {"route_observations", {
                {"scope", "committed_journal_snapshot"},
                {"total", owner.routed_total}, {"native", owner.hot_total},
                {"window_total", owner.window_routes},
                {"window_native", owner.window_hot}}},
            {"optional_physical_bytes", owner.optional_physical_bytes},
            {"native_replacement", {
                {"intents", owner.native_replacement.intents},
                {"demotions", owner.native_replacement.demotions},
                {"refunds", owner.native_replacement.refunds},
                {"loads", owner.native_replacement.loads},
                {"publications", owner.native_replacement.publications},
                {"cancellations", owner.native_replacement.cancellations}}},
            {"baseline_reclaim_grant", {
                {"sequence", owner.baseline_reclaim.sequence},
                {"optional_booked", owner.baseline_reclaim.optional_booked},
                {"optional_physical", owner.baseline_reclaim.optional_physical},
                {"reclaimed_before", owner.baseline_reclaim.reclaimed_before},
                {"requested_bytes", owner.baseline_reclaim.requested_bytes}}},
            {"loaded_bytes", owner.loaded_bytes},
            {"reclaimed_bytes", owner.reclaimed_bytes},
            {"load_failures", owner.load_failures},
            {"pressure_demotions", owner.pressure_demotions},
            {"capacity_deferrals", owner.capacity_deferrals}};
    }
#endif
    return out.dump();
}

bool DeepSeek4Backend::adaptive_admission_ready() const noexcept {
    return serving_readiness().ready;
}

std::shared_ptr<void> DeepSeek4Backend::acquire_foreground_activity() {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    auto handle = std::atomic_load_explicit(&foreground_handle_, std::memory_order_acquire);
    if (handle && handle->state) {
        auto weak = handle->registry;
        return std::make_shared<luce::deepseek4::maintenance::ForegroundActivity>(
            handle->state, [weak] {
                if (auto live = weak.lock()) live->wake_maintenance();
            });
    }
#endif
    return {};
}

std::shared_ptr<void> DeepSeek4Backend::acquire_execution_activity(
        const std::function<bool()> &cancelled) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    auto handle = std::atomic_load_explicit(&foreground_handle_, std::memory_order_acquire);
    if (handle && handle->state) {
        auto weak = handle->registry;
        auto registry = weak.lock();
        if (!registry) return {};
        return execution_admission_.acquire(
            [&] { registry->wait_for_execution_ready(cancelled); },
            [&] { return acquire_foreground_activity(); },
            [&] { return registry->execution_ready(); });
    }
#endif
    return {};
}

GenerateResult DeepSeek4Backend::execution_failure(
        const DaemonIO &io, const char *message, bool capacity) {
    if (backend_) ggml_backend_synchronize(backend_);
    invalidate_live_session();
    last_logits_pos_ = -1;
    prefill_retry_slot_ = -1;
    GenerateResult result;
    const bool cancelled = io.should_cancel && io.should_cancel();
    result.fail(cancelled ? GenerateErrorCode::Cancelled :
                capacity ? GenerateErrorCode::ResourceExhausted : GenerateErrorCode::BackendSpecific,
                message);
    return result;
}

GenerateResult DeepSeek4Backend::generate_impl(const GenerateRequest & req,
                                                const DaemonIO & io) {
    return generate_from_state(req, io, 0);
}

GenerateResult DeepSeek4Backend::generate_from_state(
        const GenerateRequest & req, const DaemonIO & io, int kv_offset) try {
    auto foreground_activity = acquire_execution_activity(io.should_cancel);
    // Increment foreground BEFORE checking readiness: reclaim closes admission
    // first and drains all admitted users before unmapping baseline storage.
    if (!adaptive_admission_ready()) {
        GenerateResult denied;
        denied.fail(GenerateErrorCode::ResourceExhausted,
                    "resident expert coverage unavailable under host memory pressure; recovery is asynchronous");
        return denied;
    }
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (w_.adaptive_runtime) {
        try {
            // Apply only ready candidates at the owner boundary. The explicit
            // backend stream drain completes descriptors before its prefill/decode
            // graphs can consume preferred weights. Registry ownership must
            // use the same non-null stream as subsequent q1 graph publication.
            w_.adaptive_runtime->prepare_model_admission(
                reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend_)));
        } catch (const std::exception &error) {
            GenerateResult denied;
            denied.fail(GenerateErrorCode::ResourceExhausted, error.what());
            return denied;
        }
    }
#endif
    // Immediate continuation consumed its alias during restore. Otherwise
    // invalidate the old alias before this request overwrites live KV.
    snapshot_flush_deferred();
    invalidate_live_session();
    struct GenerationScope {
        bool &flag;
        explicit GenerationScope(bool &value) : flag(value) { flag = true; }
        ~GenerationScope() { flag = false; }
    } generation_scope(generating_);
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    struct SampleRequestCompletion {
        luce::deepseek4::AdaptiveMixedRegistry *registry;
        hipStream_t stream;
        ~SampleRequestCompletion() { if (registry) registry->finish_sample_request(stream); }
    } sample_completion{w_.adaptive_runtime.get(),
        reinterpret_cast<hipStream_t>(ggml_backend_cuda_get_stream(backend_))};
    if (w_.adaptive_runtime) {
        static std::atomic<uint64_t> request_nonce{0};
        uint64_t hash = 14695981039346656037ull;
        for (int32_t token : req.prompt) {
            const uint32_t value = static_cast<uint32_t>(token);
            for (unsigned shift = 0; shift < 32; shift += 8) {
                hash ^= (value >> shift) & 255u;
                hash *= 1099511628211ull;
            }
        }
        // Cohorts identify requests without retaining prompt text. Activation
        // content deduplication remains the sample bank's independent task.
        hash ^= request_nonce.fetch_add(1, std::memory_order_relaxed);
        hash *= 1099511628211ull;
        w_.adaptive_runtime->begin_sample_request(hash, uint64_t(std::max(0, kv_offset)));
    }
#endif
    GenerateResult result;
    if (cluster_) cache_.cluster_rt = cluster_.get();
    const bool cluster = cluster_active();
    DaemonIO out_io = io.with_token_callback(req.on_token);
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if (auto registry = w_.adaptive_runtime) {
        auto client_cancel = out_io.should_cancel;
        out_io.should_cancel = [registry, client_cancel] {
            return registry->inference_poisoned() ||
                   (client_cancel && client_cancel());
        };
    }
#endif
    auto t0 = Clock::now();
    sampler_ = req.sampler;
    if (req.do_sample && sampler_.seed != 0) {
        sampler_rng_.seed(sampler_.seed);
    }

    if (kv_offset < 0 || kv_offset > (int) req.prompt.size()) {
        result.fail(GenerateErrorCode::PrefillFailed,
                    "restored prefix exceeds prompt length");
        return result;
    }

    const auto image_handle = std::dynamic_pointer_cast<const DeepSeek4ImagePrompt>(req.images);
    const DeepSeek4ImagePrompt * images = image_handle.get();
    // A streaming encode may still be running when generation ends early:
    // stop it, so the encoder moves on to the next request.
    struct ImageStreamStop {
        const DeepSeek4ImagePrompt * images;
        ~ImageStreamStop() { if (images) images->cancel_stream(); }
    } image_stream_stop{images};
    if (req.images) {
        if (!images || images->owner_ != this || !images->matches(req.prompt) ||
            kv_offset != 0 || req.snap_slot >= 0 || req.snap_pos >= 0 ||
            req.prompt.size() + uint64_t(std::max(0, req.n_gen)) > uint64_t(cache_.max_ctx) ||
            // Two-GPU serving needs its in-process second owner; one GPU has neither.
            (moe_hybrid_ && !expert_backend_) || expert_runtime_.compute) {
            result.fail(GenerateErrorCode::PrefillFailed, "image request binding, context, or execution mode is invalid");
            return result;
        }
        std::string error;
        const auto encode_t0 = Clock::now();
        const bool encoded = materialize_images(image_handle, out_io, error);
        if (encoded && !vision_backend_) {
            std::fprintf(stderr, "[deepseek4] images encoded in %.0f ms on the target GPU\n",
                         elapsed_s(encode_t0) * 1000.0);
        }
        if (!encoded) {
            if (out_io.is_cancelled()) { result.succeed(); return result; }
            result.fail(GenerateErrorCode::PrefillFailed, error.empty() ? "image materialization failed" : error);
            return result;
        }
    } else if (image_capable_ &&
               std::any_of(req.prompt.begin(), req.prompt.end(), [&](int32_t token) {
                   return token < 0 || token >= w_.n_vocab ||
                          token == vision::ImageTokenizerContract{}.marker;
               })) {
        result.fail(GenerateErrorCode::PrefillFailed, "unbound image marker or invalid prompt token");
        return result;
    }

    // Prefill only the suffix that is not already represented by a restored
    // snapshot. An exact full-prompt hit can decode immediately from the
    // logits and speculative feature window saved with the cache state.
    int committed = kv_offset;
    // With decoder SWA bounded replay, a snapshot inside the prompt splits
    // the prefill at it: the part before ends at the snapshot (where replay
    // completes the state the snapshot keeps) and the rest continues from
    // there, both with replay, exactly as a later request that restores the
    // snapshot would run. A prompt that saves no such snapshot runs whole.
    const int prompt_end = (int) req.prompt.size();
    const bool split_at_snapshot = bounded_replay_runs(images != nullptr) && req.snap_slot >= 0 &&
        req.snap_pos > kv_offset && req.snap_pos < prompt_end;
    const auto run_prefill = [&]() {
        if (split_at_snapshot) {
            const std::vector<int32_t> head(req.prompt.begin() + kv_offset,
                                            req.prompt.begin() + req.snap_pos);
            const int at = do_prefill(head, out_io, kv_offset, req.snap_slot, req.snap_pos,
                                      nullptr, /*prefix_tokens=*/0, req.restore_points);
            if (at != req.snap_pos) return at;
            const std::vector<int32_t> rest(req.prompt.begin() + req.snap_pos, req.prompt.end());
            return do_prefill(rest, out_io, req.snap_pos, /*snap_slot=*/-1, /*snap_pos=*/0,
                              nullptr, /*prefix_tokens=*/0, req.restore_points);
        }
        if (kv_offset == 0) {
            return do_prefill(req.prompt, out_io, 0,
                              req.snap_slot, req.snap_pos, images,
                              /*prefix_tokens=*/0, req.restore_points);
        }
        if (kv_offset < prompt_end) {
            std::vector<int32_t> suffix(req.prompt.begin() + kv_offset,
                                        req.prompt.end());
            return do_prefill(suffix, out_io, kv_offset,
                              req.snap_slot, req.snap_pos, nullptr,
                              /*prefix_tokens=*/0, req.restore_points);
        }
        return kv_offset;
    };
    // The longest single prefill of this request (a split runs two).
    const int prefill_tokens = split_at_snapshot
        ? std::max(req.snap_pos - kv_offset, prompt_end - req.snap_pos)
        : prompt_end - kv_offset;
    // Prefills this long gain more from the drafter's memory than the ~1.4 s
    // its weights take to come back (R9700 + Gorgon Halo: even at ~10K
    // tokens, a win from 15K).
    constexpr int kDraftSwapMinPrompt = 10240;
    if (draft_swap_.host && !draft_swap_.out && prefill_tokens > kDraftSwapMinPrompt &&
        draft_swap_out()) {
        hybrid_prefill_chunk_cap_ = draft_swap_.cap_without;
    }
    committed = run_prefill();
    // A pipelined hybrid prefill that ran out of device memory is retried
    // once from the request's starting state with every disposable arena
    // retired and the pipeline off (one band in flight, the same bands, so
    // the same numerics), instead of failing the request. Other prefills
    // fail as before. A cluster rank does not retry on its own: the ranks
    // run every prefill chunk together.
    if (committed < 0 && moe_hybrid_ && deepseek4_prefill_pipeline_bands() > 0 &&
        !cache_.pipeline_off && !out_io.is_cancelled() && !images && !cluster_ &&
        (kv_offset == 0 || prefill_retry_slot_ >= 0)) {
        deepseek4_release_retry_scratch(cache_, moe_hybrid_.get());
        cache_.pipeline_off = true;
        const bool restored = kv_offset == 0 || snapshot_restore(prefill_retry_slot_);
        std::fprintf(stderr, "[deepseek4] prefill failed; retrying once from pos %d with the pipeline off%s\n",
                     kv_offset, restored ? "" : " (snapshot restore failed)");
        if (restored) committed = run_prefill();
        // The first recovery is the expected one (the one-time allocations
        // of the first long request): turn the pipeline back on once. A
        // later failure keeps it off.
        if (committed >= 0 && !pipeline_retry_recovered_) {
            cache_.pipeline_off = false;
            pipeline_retry_recovered_ = true;
        }
    }
    if (draft_swap_.out) {
        // Keep any sticky reduction of the swapped-out chunk, then bring the
        // drafter back before decode. A failed swap-in decodes this request
        // without the drafter and the next request tries again; a cluster rank
        // fails the request instead, since every rank must draft alike.
        draft_swap_.cap_without = hybrid_prefill_chunk_cap_;
        hybrid_prefill_chunk_cap_ = draft_swap_.cap_with;
        deepseek4_release_prefill_scratch(cache_, moe_hybrid_.get());
        if (!draft_swap_in()) {
            if (cluster_) {
                result.fail(GenerateErrorCode::PrefillFailed, "DSpark drafter swap-in failed");
                return result;
            }
            std::fprintf(stderr, "[deepseek4] draft swap: this request decodes without DSpark\n");
        }
    }
    if (committed < 0) {
        result.fail(GenerateErrorCode::PrefillFailed);
        return result;
    }
    result.prefill_s = elapsed_s(t0);

    if (out_io.is_cancelled()) {
        result.succeed();
        maybe_save_routing_stats();
        return result;
    }

    if (req.n_gen <= 0) {
        result.succeed();
        maybe_save_routing_stats();
        return result;
    }

    // Decode
    auto t1 = Clock::now();
    if (std::getenv("LUCE_DS41_QUALITY_FORCE_TOKENS") && spec_enabled_)
        throw std::runtime_error("quality forced decode requires speculation disabled");
    ThinkingBudget budget(req.budget_hook, req.n_gen);
    // DSpark shares the seed's controller, including a close forced on the
    // seed itself. LUCE_DS4_SPEC_HOOK=0 remains an explicit AR override.
    const bool budget_requires_ar = !req.budget_hook.close_token_ids.empty() &&
        env_flag_disabled("LUCE_DS4_SPEC_HOOK");
    // Sampling and penalties run through DSpark as speculative sampling
    // (deepseek4_spec_sampling.h): drafts stay greedy and each is kept with
    // the target sampler's probability, so tokens follow the request's sampler.
    // LUCE_DS4_SPEC_SAMPLING=0 routes these requests through AR instead.
    const bool spec_sampling = sampler_.needs_logit_processing();
    const bool sampling_requires_ar = spec_sampling &&
        env_flag_disabled("LUCE_DS4_SPEC_SAMPLING");
    // A drafter was loaded and the operator asked for spec decode, but this
    // request routes to AR anyway: a forced AR retry, a thinking budget, or
    // sampling with LUCE_DS4_SPEC_SAMPLING=0. Say why, once, since the startup
    // log still says "spec-decode ENABLED" and a silent AR fallback reads as a
    // spec-engagement regression.
    if (spec_enabled_ && spec_drafter_ && req.n_gen > 0 &&
        (req.force_ar_decode || budget_requires_ar || sampling_requires_ar)) {
        static bool warned = false;
        if (!warned) {
            warned = true;
            std::fprintf(stderr,
                "[deepseek4] DSpark spec loaded but this request decodes AR: "
                "force_ar=%d stop_tokens=%d sampling=%d (temp=%.2f rep_pen=%.2f "
                "freq_pen=%.2f pres_pen=%.2f; LUCE_DS4_SPEC_SAMPLING=0 sends sampled requests to AR)\n",
                req.force_ar_decode ? 1 : 0, budget_requires_ar ? 1 : 0,
                sampling_requires_ar ? 1 : 0, sampler_.temp,
                sampler_.rep_pen, sampler_.freq_pen, sampler_.pres_pen);
        }
    }
    // An image prompt whose last image leaves no captured text rows gives the
    // drafter no context to start from; decode that request plainly.
    const bool image_without_draft_context = req.images && spec_feat_window_.empty();
    if (spec_enabled_ && spec_drafter_ && !draft_swap_.out && req.n_gen > 0 &&
        !image_without_draft_context &&
        !req.force_ar_decode && !budget_requires_ar && !sampling_requires_ar) {
        if (last_logits_.empty()) {
            result.fail(GenerateErrorCode::DecodeFailed, "spec: no prefill logits");
            return result;
        }
        int seed = 0;
        std::optional<DSparkSpecSampling> spec_sampler;
        if (spec_sampling) {
            // The seed is the first sampled token, drawn like the AR loop draws it.
            spec_sampler.emplace();
            spec_sampler->cfg = sampler_;
            spec_sampler->history = req.prompt;
            spec_sampler->rng = &sampler_rng_;
            seed = sample_logits(last_logits_.data(), w_.n_vocab, sampler_,
                                 spec_sampler->history, sampler_rng_);
        } else {
            float mv = last_logits_[0];
            for (int i = 1; i < w_.n_vocab; i++) if (last_logits_[i] > mv) { mv = last_logits_[i]; seed = i; }
        }
        if (!cluster && out_io.is_cancelled()) {
            result.succeed();
            maybe_save_routing_stats();
            return result;
        }
        if (!cluster_worker()) seed = budget.apply(seed).token;
        uint8_t seed_flags = 0;
        if (cluster) {
            // The seed is this request's first generated token, and every rank
            // must emit the same one: rank 0 decides and the workers adopt its
            // token. The flags also carry the head's cancel state, because a
            // worker has no client to ask.
            const bool seed_eos = deepseek4_is_eos_tok(seed, w_);
            int32_t seed_tok = seed;
            if (!cluster_worker()) {
                seed_flags = cluster::make_decision_flags(
                    seed_eos, /*stop=*/false, out_io.is_cancelled(), budget.forced_close(),
                    /*is_final=*/seed_eos || req.n_gen <= 1);
            }
            std::string err;
            if (!hooks_->decide_next_token(hooks_->current_request(), /*step=*/0,
                                           last_logits_.data(), w_.n_vocab, sampler_,
                                           seed_eos, seed_tok, seed_flags, &err)) {
                result.fail(GenerateErrorCode::DecodeFailed,
                            "cluster: DSpark seed exchange failed: " + err);
                return result;
            }
            if (seed_tok < 0 || seed_tok >= w_.n_vocab) {
                result.fail(GenerateErrorCode::DecodeFailed,
                            "cluster: DSpark seed token out of range");
                return result;
            }
            seed = seed_tok;
        }
        if (spec_sampler) spec_sampler->history.push_back(seed);
        if (env_flag_enabled("LUCE_DS4_TIMING")) {
            size_t nonfinite_logits = 0;
            for (float value : last_logits_) {
                nonfinite_logits += !std::isfinite(value);
            }
            std::fprintf(stderr,
                         "[deepseek4] speculative handoff: seed=%d "
                         "seed_logit=%.6f nonfinite_logits=%zu\n",
                         seed, last_logits_[(size_t) seed],
                         nonfinite_logits);
        }
        std::vector<int32_t> gen;
        gen.push_back(seed);
        out_io.emit(seed);
        float accept_rate = 0.0f;
        bool spec_ran = false;
        // Cluster: the head's seed decision says whether the request already
        // ends here; a worker must not consult its own (never cancelled) IO.
        const bool seed_ends_request = cluster
            ? cluster::decision_terminates(seed_flags)
            : (out_io.is_cancelled() || deepseek4_is_eos_tok(seed, w_));
        if (!seed_ends_request && req.n_gen > 1) {
            const int feat_row = spec_drafter_->n_target_layers * w_.n_embd;
            const int win_len = feat_row > 0 ? (int) (spec_feat_window_.size() / feat_row) : 0;
            std::vector<int32_t> spec_toks;
            spec_ran = true;
            // Keep snapshots invalid until DSpark hands back a coherent
            // consumed-token boundary, full logits and updated feature tail.
            DSparkEndState end_state;
            last_logits_pos_ = -1;
            if (!run_deepseek4_dspark_spec_decode(
                    backend_, cfg_.device.gpu, w_, cache_, *spec_drafter_, committed, seed,
                    req.n_gen - 1, budget,
                    win_len > 0 ? spec_feat_window_.data() : nullptr, win_len,
                    spec_toks, &accept_rate,
                    [&out_io](int32_t tok) {
                        out_io.emit(tok);
                        return !out_io.is_cancelled();
                    },
                    (expert_runtime_.compute || expert_backend_)
                        ? moe_hybrid_.get() : nullptr,
                    expert_runtime_.compute ? &expert_runtime_ : nullptr,
                    routing_stats_.get(),
                    spec_sampler ? &*spec_sampler : nullptr,
                    // A cluster head stops through its draft broadcast, never
                    // on a local check the workers cannot see.
                    cluster ? std::function<bool()>{}
                            : std::function<bool()>([&out_io]() { return out_io.is_cancelled(); }),
                    cluster ? hooks_ : nullptr, cluster ? nullptr : &end_state)) {
                result.fail(GenerateErrorCode::DecodeFailed,
                            "DSpark speculative decode failed");
                return result;
            }
            gen.insert(gen.end(), spec_toks.begin(), spec_toks.end());
            if (!out_io.is_cancelled() && end_state.ready() &&
                end_state.position == cache_.cur_pos &&
                end_state.logits.size() == size_t(w_.n_vocab)) {
                last_logits_ = std::move(end_state.logits);
                spec_feat_window_ = std::move(end_state.feature_tail);
                last_logits_pos_ = end_state.position;
            }
        }
        result.succeed();
        result.tokens = std::move(gen);
        result.decode_s = elapsed_s(t1);
        result.accept_rate = accept_rate;
        result.spec_decode_ran = spec_ran;
        result.budget_forced_close = budget.forced_close();
        std::fprintf(stderr, "[deepseek4] DSpark decode: %zu tok in %.3fs (%.1f tok/s) accept_rate=%.2f\n",
                     result.tokens.size(), result.decode_s,
                     result.decode_s > 0 ? result.tokens.size() / result.decode_s : 0.0, accept_rate);
        log_route_counts("decode");
        maybe_save_routing_stats();
        return result;
    }
    std::vector<int32_t> gen_tokens;
    gen_tokens.reserve(req.n_gen);

    if (!do_decode(committed, req.n_gen, req.prompt, gen_tokens, out_io,
                   budget)) {
        result.fail(GenerateErrorCode::DecodeFailed);
        return result;
    }

    result.succeed();
    result.tokens = std::move(gen_tokens);
    result.decode_s = elapsed_s(t1);
    result.budget_forced_close = budget.forced_close();
    maybe_save_routing_stats();
    return result;
} catch (const std::bad_alloc &error) {
    return execution_failure(io, error.what(), true);
} catch (const std::exception &error) {
    return execution_failure(io, error.what(), false);
} catch (...) {
    return execution_failure(io, "unexpected inference failure", false);
}

// ── Snapshots ───────────────────────────────────────────────────────────

bool DeepSeek4Backend::ensure_session_snapshot_quota() {
    const size_t bytes = w_.admitted_session_snapshot_bytes;
    if (session_snapshot_quota_ && bytes && bytes == session_snapshot_admitted_bytes_) return true;
    session_snapshot_quota_.reset();
    session_snapshot_admitted_bytes_ = 0;
    if (!bytes) return false;
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    // This independent startup promise is not borrowed inference workspace.
    if (!w_.adaptive_runtime) return false;
    try {
        session_snapshot_quota_ = std::make_shared<OptionalWorkspaceLoans>(
            w_.adaptive_runtime->owner_metadata_pool(), bytes, 16ull << 30, bytes,
            OptionalWorkspaceLoans::Category::AdmittedPersistentSessions);
        w_.adaptive_runtime->set_optional_workspace_loans(session_snapshot_quota_);
        session_snapshot_admitted_bytes_ = bytes;
        // Refuse until the next background physical/cgroup sample; never read
        // proc or wait for telemetry on the inference owner.
    } catch (const std::exception & error) {
        std::fprintf(stderr, "[deepseek4] session quota unavailable: %s\n", error.what());
        return false;
    }
    return true;
#else
    return false;
#endif
}

void DeepSeek4Backend::invalidate_live_session() {
    live_session_slot_ = -1;
    live_session_pos_ = 0;
}

bool DeepSeek4Backend::snapshot_save_deferred(int slot) {
    if (generating_ ||
        cfg_.paged_attention || cache_has_images_ || slot < 0 ||
        slot >= PREFIX_SLOTS || cache_.cur_pos <= 0 ||
        last_logits_pos_ != cache_.cur_pos ||
        last_logits_.size() != size_t(w_.n_vocab)) return false;
    auto foreground_activity = acquire_foreground_activity();
    if (!adaptive_admission_ready()) return false;
    invalidate_live_session();
    snapshot_free(slot);
    live_session_slot_ = slot;
    live_session_pos_ = cache_.cur_pos;
    std::fprintf(stderr, "[deepseek4] live session saved slot=%d pos=%d extra_kv_bytes=0\n",
                 slot, live_session_pos_);
    return true;
}

void DeepSeek4Backend::snapshot_flush_deferred() {
    // The serial session cache borrows the sole live KV allocation. A new
    // unrelated request replaces it; preserving the old entry would copy an
    // entire long-context cache and defeat the bounded-memory reuse policy.
    // Immediate continuation consumes the alias in snapshot_restore first.
    invalidate_live_session();
}

bool DeepSeek4Backend::snapshot_save(int slot) {
    auto foreground_activity = acquire_foreground_activity();
    if (!adaptive_admission_ready()) return false;
    if (slot == live_session_slot_) invalidate_live_session();
    if (cache_has_images_) return false;
    if (slot < 0 || slot >= PREFIX_SLOTS || !snap_backend_ ||
        cache_.cur_pos <= 0 || last_logits_pos_ != cache_.cur_pos ||
        w_.n_vocab <= 0 ||
        last_logits_.size() != (size_t) w_.n_vocab) {
        return false;
    }

    snapshot_free(slot);

    // Host-side decode state travels inside the snapshot context as well, so
    // the ondisk prefix cache can persist and rebind it (see snapshot_adopt).
    size_t feature_count = spec_feat_window_.size();
    if (spec_drafter_) {
        const int row = spec_drafter_->n_target_layers * w_.n_embd;
        if (row <= 0 || feature_count % size_t(row)) feature_count = 0;
        else feature_count = std::min(feature_count / size_t(row),
                                      size_t(std::max(0, w_.n_swa))) * size_t(row);
    }
    DeepSeek4SnapshotAux aux_in;
    aux_in.logits = last_logits_.data();
    aux_in.n_logits = last_logits_.size();
    aux_in.spec_feat = feature_count ? spec_feat_window_.data() +
        spec_feat_window_.size() - feature_count : nullptr;
    aux_in.n_spec_feat = feature_count;
    if (!ensure_session_snapshot_quota()) return false;
    if (!deepseek4_snapshot_save(cache_, snap_backend_, snapshots_[slot], &aux_in,
            [this](ggml_context * ctx) {
                return allocate_budgeted_pinned_snapshot_context(ctx, *session_snapshot_quota_);
            })) {
        return false;
    }

    try {
        auto & aux = snapshot_aux_[slot];
        aux.used = true;
    } catch (const std::bad_alloc &) {
        snapshot_free(slot);
        return false;
    }

    const size_t core_bytes = snapshots_[slot].buf
        ? ggml_backend_buffer_get_size(snapshots_[slot].buf) : 0;
    const size_t aux_bytes =
        (snapshot_aux_[slot].last_logits.size() +
         snapshot_aux_[slot].spec_feat_window.size()) * sizeof(float);
    std::fprintf(stderr,
                 "[deepseek4] snapshot saved slot=%d pos=%d size=%.1f MiB\n",
                 slot, snapshots_[slot].cur_pos,
                 (double) (core_bytes + aux_bytes) / (1024.0 * 1024.0));
    return true;
}

void DeepSeek4Backend::snapshot_free(int slot) {
    if(cfg_.paged_attention&&seq_engine_) {
        const auto ref=seq_engine_->prefix_snapshot_ref(slot);
        if(ref.valid())seq_engine_->discard_prefix_store(ref);
        return;
    }
    if (slot == live_session_slot_) invalidate_live_session();
    if (slot < 0 || slot >= PREFIX_SLOTS) return;
    free_deepseek4_snapshot(snapshots_[slot]);
    snapshot_aux_[slot] = SnapshotAux{};
}

bool DeepSeek4Backend::snapshot_used(int slot) const {
    if(cfg_.paged_attention)return seq_engine_&&seq_engine_->prefix_snapshot_ref(slot).valid();
    if (slot < 0 || slot >= PREFIX_SLOTS) return false;
    if (slot == live_session_slot_) return live_session_pos_ == cache_.cur_pos &&
        last_logits_pos_ == cache_.cur_pos && !last_logits_.empty();
    const auto & snap = snapshots_[slot];
    const auto & aux = snapshot_aux_[slot];
    return snap.ctx != nullptr && snap.buf != nullptr && snap.cur_pos > 0 &&
           aux.used && w_.n_vocab > 0 &&
           snap.last_logits_snap && ggml_nelements(snap.last_logits_snap) == w_.n_vocab;
}

int DeepSeek4Backend::snapshot_cur_pos(int slot) const {
    if(cfg_.paged_attention)return seq_engine_?seq_engine_->prefix_snapshot_ref(slot).tokens:0;
    if (slot < 0 || slot >= PREFIX_SLOTS) return 0;
    if (slot == live_session_slot_) return snapshot_used(slot) ? live_session_pos_ : 0;
    return snapshots_[slot].cur_pos;
}

size_t DeepSeek4Backend::snapshot_bytes_estimate(int tokens) const {
    // Paged serving keeps no single-sequence snapshots.
    if (cfg_.paged_attention || !cache_.ctx || !snap_backend_ || tokens <= 0) {
        return 0;
    }
    // snapshot_save() stores the last logits and at most n_swa rows of DSpark
    // features directly in the pinned snapshot buffer (no duplicate Aux payload).
    const size_t n_logits = (size_t) std::max(0, w_.n_vocab);
    const size_t n_features = spec_drafter_
        ? (size_t) std::min(tokens, std::max(0, w_.n_swa)) *
              (size_t) spec_drafter_->n_target_layers * (size_t) w_.n_embd
        : 0;
    static const float kDeclared = 0.0f;  // declare reads sizes, never data
    DeepSeek4SnapshotAux aux;
    aux.logits = n_logits ? &kDeclared : nullptr;
    aux.n_logits = n_logits;
    aux.spec_feat = n_features ? &kDeclared : nullptr;
    aux.n_spec_feat = n_features;

    ggml_init_params ip{};
    ip.mem_size = ggml_tensor_overhead() *
                  (deepseek4_snapshot_tensor_count(cache_.n_layer, true) + 4) + 4096;
    ip.no_alloc = true;
    ggml_context * ctx = ggml_init(ip);
    if (!ctx) return 0;
    DeepSeek4Snapshot layout;
    size_t bytes = 0;
    if (deepseek4_snapshot_declare_at(ctx, cache_, tokens, w_.compress_ratios,
                                      0, cache_.n_layer, nullptr, &aux, layout)) {
        bytes = ggml_backend_alloc_ctx_tensors_from_buft_size(
            ctx, ggml_backend_get_default_buffer_type(snap_backend_));
    }
    ggml_free(ctx);
    return bytes ? (bytes + 4095) / 4096 * 4096 : 0;
}

namespace {

// Adds one cache buffer to `out`: K/V rows, compressor and HC state, and the
// rest of the allocation.
template <typename Layers>
void add_deepseek4_cache_memory(ModelBackend::MemoryReport::Cache & out,
                                const Layers & layers,
                                const ggml_tensor * hc_state,
                                ggml_backend_buffer_t buf) {
    const auto bytes = [](const ggml_tensor * t) {
        return t ? (uint64_t) ggml_nbytes(t) : (uint64_t) 0;
    };
    uint64_t kv = 0;
    uint64_t recurrent = bytes(hc_state);
    for (const auto & layer : layers) {
        kv += bytes(layer.raw_kv) + bytes(layer.comp_kv) + bytes(layer.index_comp_kv);
        recurrent += bytes(layer.attn_compressor.state_kv) +
                     bytes(layer.attn_compressor.state_score) +
                     bytes(layer.indexer_compressor.state_kv) +
                     bytes(layer.indexer_compressor.state_score);
    }
    const uint64_t allocated = ggml_backend_buffer_get_size(buf);
    out.kv_bytes += kv;
    out.recurrent_bytes += recurrent;
    out.other_bytes += allocated > kv + recurrent ? allocated - kv - recurrent : 0;
}

}  // namespace

ModelBackend::MemoryReport DeepSeek4Backend::memory_report() const {
    MemoryReport report;
    const bool paged = paged_cache_.buf != nullptr;
    if (!paged && !cache_.buf) return report;
    report.available = true;
    report.cache.host = ggml_backend_buffer_is_host(paged ? paged_cache_.buf : cache_.buf);
    if (paged) {
        report.cache.capacity_tokens = paged_cache_.plan.max_ctx;
        add_deepseek4_cache_memory(report.cache, paged_cache_.layers, nullptr,
                                   paged_cache_.buf);
    } else {
        report.cache.capacity_tokens = cache_.max_ctx;
        report.cache.live_tokens = cache_.cur_pos;
    }
    // The single-request cache: the whole cache in classic serving, image
    // slot 0's staging cache in paged serving, beside the other slots' ones.
    if (cache_.buf) {
        add_deepseek4_cache_memory(report.cache, cache_.layers, cache_.hc_state,
                                   cache_.buf);
    }
    for (const auto & staging : image_staging_caches_) {
        if (!staging || !staging->buf) continue;
        add_deepseek4_cache_memory(report.cache, staging->layers,
                                   staging->hc_state, staging->buf);
    }
    // DSpark reads its feature window and the last logits from host vectors.
    // Trimming a vector keeps its allocation, so count capacity, not size.
    report.cache.host_state_bytes =
        (last_logits_.capacity() + spec_feat_window_.capacity()) * sizeof(float);
    for (int slot = 0; slot < PREFIX_SLOTS; ++slot) {
        const auto & snap = snapshots_[slot];
        if (!snap.ctx || !snap.buf) continue;
        const auto & aux = snapshot_aux_[slot];
        const uint64_t host_copies =
            (aux.last_logits.capacity() + aux.spec_feat_window.capacity()) *
            sizeof(float);
        report.snapshots.push_back({slot, snap.cur_pos,
                                    ggml_backend_buffer_get_size(snap.buf),
                                    ggml_backend_buffer_is_host(snap.buf),
                                    host_copies});
    }
    return report;
}

ggml_backend_buffer_t DeepSeek4Backend::allocate_snapshot_host_buffer(ggml_context *ctx) {
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    // Reader threads use the published ownership handle, never mutable model
    // weights or a backend stream that could be parked by the execution owner.
    auto handle=std::atomic_load_explicit(&foreground_handle_,std::memory_order_acquire);
    if(!handle)return nullptr;
    if(handle->adaptive) {
        if(!ctx||!handle->workspace)return nullptr;
        const long page_query=::sysconf(_SC_PAGESIZE);
        if(page_query<=0)return nullptr;
        const size_t page=size_t(page_query);
        size_t bytes=ggml_backend_alloc_ctx_tensors_from_buft_size(ctx,ggml_backend_cpu_buffer_type());
        if(!bytes||bytes>SIZE_MAX-(page-1))return nullptr;
        bytes=(bytes+page-1)/page*page;
        auto ticket=handle->workspace->reserve(bytes,ggml_cuda_workspace_kind::HostGraphBuffer);
        return allocate_admitted_pinned_snapshot_context(ctx,bytes,std::move(ticket));
    }
#endif
    return ModelBackend::allocate_snapshot_host_buffer(ctx);
}

bool DeepSeek4Backend::snapshot_host_export_supported() const {
    return !cfg_.paged_attention || (seq_engine_&&seq_engine_->supports_prefix_store());
}
ggml_context *DeepSeek4Backend::snapshot_layout_context(int slot) {
    if(cfg_.paged_attention)return seq_engine_?seq_engine_->prefix_snapshot_layout(slot):nullptr;
    return ModelBackend::snapshot_layout_context(slot);
}
OwnedSnapshot DeepSeek4Backend::snapshot_copy_to_host(int slot) {
    if(cfg_.paged_attention)return seq_engine_?seq_engine_->copy_prefix_snapshot(slot):OwnedSnapshot{};
    return ModelBackend::snapshot_copy_to_host(slot);
}
OwnedSnapshot DeepSeek4Backend::snapshot_take_displaced(int slot) {
    return cfg_.paged_attention&&seq_engine_?seq_engine_->take_displaced_prefix_snapshot(slot):OwnedSnapshot{};
}
void DeepSeek4Backend::snapshot_discard_displaced(int slot) {
    if(cfg_.paged_attention&&seq_engine_)seq_engine_->discard_displaced_prefix_snapshot(slot);
}
OwnedSnapshot DeepSeek4Backend::snapshot_detach(int slot) {
    auto out=snapshot_copy_to_host(slot);
    snapshot_free(slot);
    return out;
}

ModelBackend::SnapshotRef DeepSeek4Backend::snapshot_ref(int slot) const {
    SnapshotRef ref;
    // Paged concurrent serving has no monolithic cache to restore into.
    if (cfg_.paged_attention || !snapshot_used(slot)) return ref;
    const auto & snap = snapshots_[slot];
    // Only snapshots that carry the serialization sidecar are exportable.
    if (!snap.meta_snap || !snap.last_logits_snap || !snap.spec_feat_snap) {
        return ref;
    }
    ref.ctx = snap.ctx;
    ref.buf = snap.buf;
    ref.cur_pos = snap.cur_pos;
    ref.last_tok = -1;  // DeepSeek resumes from stored logits, not a seed token
    return ref;
}

bool DeepSeek4Backend::snapshot_adopt(int slot, ggml_context * ctx,
                                      ggml_backend_buffer_t buf, int cur_pos,
                                      int32_t last_tok) {
    (void) last_tok;
    if(cfg_.paged_attention)return seq_engine_&&seq_engine_->adopt_prefix_snapshot(slot,ctx,buf,cur_pos,last_tok);
    if (slot < 0 || slot >= PREFIX_SLOTS || !ctx || !buf || cur_pos <= 0) {
        return false;
    }
    auto reject = [&](const std::string & why) {
        std::fprintf(stderr,
                     "[deepseek4] snapshot adopt slot=%d pos=%d rejected: %s\n",
                     slot, cur_pos, why.c_str());
        return false;
    };

    // Structural rebind, then a full type/shape check against the geometry
    // the loaded weights imply. The live cache may be absent while the
    // target is parked; its capacity is checked when it exists and again by
    // deepseek4_snapshot_restore().
    DeepSeek4Snapshot snap;
    DeepSeek4SnapshotBindInfo info;
    if (!deepseek4_snapshot_bind(ctx, buf, nullptr, /*take_ownership=*/false, snap, &info)) {
        return reject("bind failed");
    }
    if (info.cur_pos != cur_pos) return reject("position mismatch");
    if (info.n_vocab != w_.n_vocab) return reject("vocab mismatch");
    const bool have_cache = cache_.ctx && cache_.layers.size() == (size_t) w_.n_layer;
    std::string why;
    if (!deepseek4_snapshot_validate(w_, have_cache ? cache_.max_ctx : 0, snap, &why)) {
        return reject(why);
    }

    // Imported buffers may be pageable or contain unrelated allocator pages.
    // Clone declared tensor contents into an isolated charged locked mapping;
    // leave caller ownership untouched on every rejection.
    if (!ensure_session_snapshot_quota()) return reject("no admitted pinned session quota");
    size_t count = 0;
    std::set<std::string> tensor_names;
    for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
        const char * name = ggml_get_name(t);
        if (!name || !*name || !tensor_names.insert(name).second)
            return reject("snapshot tensor names must be nonempty and unique");
        if (++count > 65536) return reject("too many snapshot tensors");
    }
    ggml_init_params params{};
    params.mem_size = ggml_tensor_overhead() * (count + 4) + 4096;
    params.no_alloc = true;
    ggml_context * pinned_ctx = ggml_init(params);
    if (!pinned_ctx) return reject("snapshot metadata allocation failed");
    ggml_backend_buffer_t pinned_buf = nullptr;
    DeepSeek4Snapshot pinned_snap;
    try {
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t)) {
            // Serialized snapshots are contiguous named tensors. Avoid silently
            // expanding arbitrary strided/view imports outside the quota.
            if (!ggml_is_contiguous(t) || t->view_src)
                throw std::runtime_error("snapshot import must contain contiguous leaves");
            auto * copy = ggml_new_tensor(pinned_ctx, t->type, GGML_MAX_DIMS, t->ne);
            ggml_set_name(copy, ggml_get_name(t));
        }
        pinned_buf = allocate_budgeted_pinned_snapshot_context(pinned_ctx, *session_snapshot_quota_);
        if (!pinned_buf) throw std::runtime_error("pinned session quota/physical admission denied");
        for (auto * t = ggml_get_first_tensor(ctx); t; t = ggml_get_next_tensor(ctx, t))
            ggml_backend_tensor_copy(t, ggml_get_tensor(pinned_ctx, ggml_get_name(t)));
        if (!deepseek4_snapshot_bind(pinned_ctx, pinned_buf, nullptr, false, pinned_snap, &info))
            throw std::runtime_error("pinned snapshot rebind failed");
    } catch (const std::exception & error) {
        if (pinned_buf) ggml_backend_buffer_free(pinned_buf);
        ggml_free(pinned_ctx);
        return reject(error.what());
    }
    SnapshotAux aux;
    aux.used = true;
    snapshot_free(slot);
    pinned_snap.owns_storage = true;
    snapshots_[slot] = pinned_snap;
    // Transfer ownership only after successful validation, pinning and copy.
    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    snapshot_aux_[slot] = std::move(aux);
    std::fprintf(stderr,
                 "[deepseek4] snapshot adopted slot=%d pos=%d size=%.1f MiB\n",
                 slot, cur_pos,
                 (double) ggml_backend_buffer_get_size(pinned_buf) / (1024.0 * 1024.0));
    return true;
}

bool DeepSeek4Backend::snapshot_restore(int slot) {
    auto foreground_activity = acquire_foreground_activity();
    if (!adaptive_admission_ready()) return false;
    if (slot == live_session_slot_ && snapshot_used(slot)) {
        const int position = live_session_pos_;
        invalidate_live_session();
        std::fprintf(stderr, "[deepseek4] live session restored slot=%d pos=%d copied_kv_bytes=0\n",
                     slot, position);
        return true;
    }
    if (!snapshot_used(slot)) return false;
    // Switching to an independent snapshot overwrites the sole live KV owner;
    // its previous alias must stop matching before the copy.
    snapshot_flush_deferred();
    invalidate_live_session();

    std::vector<float> restored_logits;
    std::vector<float> restored_features;
    try {
        const auto & snap = snapshots_[slot];
        DeepSeek4SnapshotBindInfo info;
        DeepSeek4Snapshot checked;
        if (!deepseek4_snapshot_bind(snap.ctx, snap.buf, nullptr, false, checked, &info)) return false;
        restored_logits.resize(size_t(info.n_vocab));
        restored_features.resize(size_t(info.n_spec_feat));
        ggml_backend_tensor_get(snap.last_logits_snap, restored_logits.data(), 0,
                                restored_logits.size() * sizeof(float));
        if (!restored_features.empty())
            ggml_backend_tensor_get(snap.spec_feat_snap, restored_features.data(), 0,
                                    restored_features.size() * sizeof(float));
    } catch (const std::bad_alloc &) {
        return false;
    }

    if (!deepseek4_snapshot_restore(snapshots_[slot], cache_)) {
        return false;
    }
    last_logits_ = std::move(restored_logits);
    spec_feat_window_ = std::move(restored_features);
    last_logits_pos_ = cache_.cur_pos;
    cache_has_images_ = false;
    return true;
}

GenerateResult DeepSeek4Backend::restore_and_generate_impl(
        int slot, const GenerateRequest & req, const DaemonIO & io) try {
    auto foreground_activity = acquire_execution_activity(io.should_cancel);
    GenerateResult result;
    if (!adaptive_admission_ready()) {
        result.fail(GenerateErrorCode::ResourceExhausted,
                    "resident expert coverage unavailable under host memory pressure; recovery is asynchronous");
        return result;
    }
    if (req.images) {
        result.fail(GenerateErrorCode::PrefillFailed, "image requests cannot restore token-only snapshots");
        return result;
    }
    if (!snapshot_used(slot)) {
        result.fail(GenerateErrorCode::InvalidSnapshotSlot);
        return result;
    }

    const int snap_pos = snapshot_cur_pos(slot);
    if (snap_pos > (int) req.prompt.size()) {
        std::fprintf(stderr,
                     "[pc] DeepSeek snapshot longer than prompt "
                     "(snap=%d > prompt=%zu) -- fresh prefill fallback\n",
                     snap_pos, req.prompt.size());
        return generate_impl(req, io);
    }
    if (!snapshot_restore(slot)) {
        result.fail(GenerateErrorCode::BackendSpecific, "snapshot restore");
        return result;
    }
    // A consumed live alias has no independent rollback payload.
    prefill_retry_slot_ = snapshot_used(slot) ? slot : -1;
    result = generate_from_state(req, io, snap_pos);
    prefill_retry_slot_ = -1;
    if (result.ok()) result.restored_prefix_tokens = snap_pos;
    return result;
} catch (const std::bad_alloc &error) {
    return execution_failure(io, error.what(), true);
} catch (const std::exception &error) {
    return execution_failure(io, error.what(), false);
} catch (...) {
    return execution_failure(io, "unexpected inference failure", false);
}

ModelBackend::CompressResult DeepSeek4Backend::compress(
        const CompressRequest & req) {
    const auto results = compress_batch({req});
    return results.empty() ? CompressResult{} : results.front();
}

std::vector<ModelBackend::CompressResult> DeepSeek4Backend::compress_batch(
        const std::vector<CompressRequest> & requests) {
    auto foreground_activity = acquire_foreground_activity();
    std::vector<CompressResult> results(requests.size());
    if (!adaptive_admission_ready()) return results;
    if(mandatory_no_receipt_profile_ || w_.admitted_paged_mtp_workspace){
        std::fprintf(stderr,"[ds41-workspace] compression/PFlash is outside the qualified workspace profile\n");
        return results;
    }
    if (requests.empty()) return results;

    const auto valid_request = [](const CompressRequest & request) {
        return !request.input_ids.empty() && !request.drafter_path.empty() &&
            std::isfinite(request.keep_ratio) &&
            request.keep_ratio >= 0.0f && request.keep_ratio <= 1.0f;
    };
    const CompressRequest * load_request = nullptr;
    for (const CompressRequest & request : requests) {
        if (!valid_request(request)) continue;
        if (load_request == nullptr) {
            load_request = &request;
        } else if (request.drafter_path != load_request->drafter_path ||
                   request.drafter_gpu != load_request->drafter_gpu ||
                   request.skip_park != load_request->skip_park ||
                   request.residency_action != load_request->residency_action) {
            // A residency window can host only one drafter configuration.
            // Process heterogeneous batches as independent windows instead of
            // calling the virtual base fallback, which would recurse through
            // DeepSeek4Backend::compress().
            std::vector<CompressResult> independent(requests.size());
            for (size_t index = 0; index < requests.size(); ++index) {
                const auto one = compress_batch({requests[index]});
                if (!one.empty()) independent[index] = one.front();
            }
            return independent;
        }
    }
    if (load_request == nullptr) return results;

    // Parking releases target/cache buffers, including the expert backend.
    // Drain their queued work before releasing any of those dependencies.
    if (backend_) ggml_backend_synchronize(backend_);
    if (spec_backend_) ggml_backend_synchronize(spec_backend_);
    if (expert_backend_) ggml_backend_synchronize(expert_backend_);
    const bool was_parked = parked_;
    if (!load_request->skip_park && !parked_ &&
        !park(ParkTarget::TargetModel)) {
        return results;
    }
    if (pflash_drafter_loaded_ &&
        (pflash_drafter_path_ != load_request->drafter_path ||
         pflash_drafter_gpu_ != load_request->drafter_gpu)) {
        release_pflash_drafter();
    }
    if (!pflash_drafter_loaded_) {
        if (!load_drafter(load_request->drafter_path, 999,
                          load_request->drafter_gpu,
                          pflash_drafter_ctx_)) {
            std::fprintf(stderr, "[deepseek4-pflash] load failed: %s\n",
                         luce_last_error());
            release_pflash_drafter();
            if (!load_request->skip_park && !was_parked) {
                unpark(ParkTarget::TargetModel);
            }
            return results;
        }
        pflash_drafter_loaded_ = true;
        pflash_drafter_path_ = load_request->drafter_path;
        pflash_drafter_gpu_ = load_request->drafter_gpu;
    }

    for (size_t index = 0; index < requests.size(); ++index) {
        const CompressRequest & request = requests[index];
        if (!valid_request(request)) continue;
        CompressResult & result = results[index];
        // score_query_end < 0 is the legacy "tail window" request value;
        // the qwen35 scorer requires an explicit end.
        const int score_query_end = request.score_query_end >= 0
            ? request.score_query_end : (int)request.input_ids.size();
        result.compressed_ids = drafter_score_and_compress(
            pflash_drafter_ctx_, request.input_ids, request.keep_ratio,
            /*chunk_size=*/32, request.score_query_tokens, /*pool_kernel=*/13,
            score_query_end, request.required_instruction_spans,
            request.query_suffix_candidates, request.history_query_spans,
            request.turn_query_span, request.extra_query_spans,
            &request.request_messages);
        result.ok = !result.compressed_ids.empty();
        if (result.ok) result.kept_spans = pflash_last_kept_spans();
        if (result.ok) {
            const auto & scoring = pflash_last_scoring_stats();
            result.scorer_resume = scoring.resume;
            result.scorer_new_tokens = scoring.new_tokens;
            result.scorer_forward_s = scoring.forward_s;
            const auto & stage2 = pflash_last_stage2_outcome();
            result.budget_widened = stage2.widened;
            result.raw_fits = stage2.raw_fits;
            result.stage2_budget = stage2.budget;
            result.stage2_budget_widened = stage2.budget_widened;
            const auto & spread = pflash_last_relevance_spread();
            result.spread_valid = spread.valid;
            result.spread = spread.spread;
            result.spread_k = spread.k;
            for (const auto & candidate : pflash_last_candidate_lifts()) {
                result.candidate_lifts.push_back({candidate.span, candidate.lift});
            }
            result.probe_pins = pflash_last_probe_pins();
        }
    }

    if (load_request->residency_action ==
        DraftResidencyAction::ReleaseAfterUse) {
        release_pflash_drafter();
    }
    if (!load_request->skip_park && !was_parked &&
        !unpark(ParkTarget::TargetModel)) {
        std::fill(results.begin(), results.end(), CompressResult{});
    }
    return results;
}

bool DeepSeek4Backend::handle_compress(const std::string & line,
                                       const DaemonIO & io) {
    // Legacy wire format has no GPU/residency fields: retain backend-local
    // GPU 0 and KeepLoaded. HTTP uses the typed API for those controls.
    std::istringstream iss(line.size() > 9 ? line.substr(9) : std::string{});
    std::string prompt_path;
    std::string drafter_path;
    int keep_x1000 = 0;
    if (!(iss >> prompt_path >> keep_x1000)) {
        std::fprintf(stderr, "[deepseek4-pflash] bad compress arguments\n");
        io.emit(-1);
        return false;
    }

    std::getline(iss >> std::ws, drafter_path);
    bool skip_park = false;
    const std::string suffix = " nopark";
    if (drafter_path.size() > suffix.size() &&
        drafter_path.compare(drafter_path.size() - suffix.size(),
                             suffix.size(), suffix) == 0) {
        skip_park = true;
        drafter_path.resize(drafter_path.size() - suffix.size());
    }

    CompressRequest req;
    req.input_ids = read_int32_file(prompt_path);
    req.keep_ratio = (float) keep_x1000 / 1000.0f;
    req.drafter_path = std::move(drafter_path);
    req.skip_park = skip_park;
    CompressResult result = compress(req);
    if (!result.ok) {
        std::fprintf(stderr, "[deepseek4-pflash] compression failed\n");
        io.emit(-1);
        return false;
    }

    std::printf("[deepseek4-pflash] %zu -> %zu tokens\n",
                req.input_ids.size(), result.compressed_ids.size());
    std::fflush(stdout);
    for (int32_t token : result.compressed_ids) io.emit(token);
    io.emit(-1);
    return true;
}

void DeepSeek4Backend::release_pflash_drafter() {
    // A failed load can own a backend even before the loaded flag is set.
    luce::common::free_drafter(pflash_drafter_ctx_);
    pflash_drafter_loaded_ = false;
    pflash_drafter_path_.clear();
    pflash_drafter_gpu_ = -1;
}

void DeepSeek4Backend::free_drafter() {
    // Keep the configured path so request-scoped residency and an explicit
    // later `unpark draft` can restore the DSpark model.
    release_spec_drafter(/*mark_parked=*/true);
    release_pflash_drafter();
}

void DeepSeek4Backend::maybe_save_routing_stats() {
    if (!routing_stats_ || routing_stats_out_path_.empty()) return;
    std::string err;
    if (!routing_stats_->save_csv(routing_stats_out_path_, &err)) {
        std::fprintf(stderr, "[deepseek4] failed to save routing stats %s: %s\n",
                     routing_stats_out_path_.c_str(), err.c_str());
    }
}

void DeepSeek4Backend::shutdown() {
    // Metadata descriptors must retire before their buffer-type backend.
    if(workspace_proof_job_.valid()) (void)workspace_proof_job_.get();
    if(interval_workspace_job_.valid()) (void)interval_workspace_job_.get();
    interval_workspace_sizing_.reset(); // Cached descriptors retire before their buffer type.
    interval_workspace_permit_.reset();
    interval_workspace_profiles_.clear();
    cancel_sequence_quality();
    sequence_quality_.reset();
    invalidate_live_session();
    cache_.cluster_rt = nullptr;
    hooks_ = nullptr;
    if (cluster_) cluster_->free_scratch();   // device scratch belongs to backend_
    release_vision();
    maybe_save_routing_stats();
    seq_engine_.reset(); // Retire sessions before their drafter and observation owner.
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if(w_.adaptive_runtime)w_.adaptive_runtime->shutdown_maintenance();
#endif
    free_drafter();
    for (int i = 0; i < PREFIX_SLOTS; i++) {
        snapshot_free(i);
    }
    session_snapshot_quota_.reset();
    session_snapshot_admitted_bytes_ = 0;
    free_deepseek4_paged_cache(paged_cache_);
    for (auto & cache : image_staging_caches_) free_deepseek4_cache(*cache);
    image_staging_caches_.clear();
    free_deepseek4_cache(cache_);
    expert_runtime_.reset();
    expert_cache_.destroy();
    stream_engine_.destroy();
    moe_hybrid_.reset();
    if (expert_backend_) {
        ggml_backend_free(expert_backend_);
        expert_backend_ = nullptr;
    }
    routing_stats_.reset();
    routing_stats_out_path_.clear();
    moe_placement_ = {};
    moe_decode_placement_ = {};
    release_vision();
    if (vision_backend_) { ggml_backend_free(vision_backend_); vision_backend_ = nullptr; }
    clear_foreground_handle();
    free_deepseek4_weights(w_);
    if (snap_backend_) { ggml_backend_free(snap_backend_); snap_backend_ = nullptr; }
    if (backend_) {
        // Draft/model initialization can leave this thread's admitted pinned
        // copy staging alive. Retire it while the backend can still fence its
        // users; detach runs after context destruction and cannot trim nullptr.
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
        if (mandatory_workspace_bound_) ggml_backend_cuda_trim_pool(backend_);
#endif
        ggml_backend_free(backend_);
        backend_ = nullptr;
    }
#if defined(LUCE_BACKEND_HIP) || defined(GGML_USE_HIP)
    if(mandatory_workspace_provider_) {
        // All GPU contexts/pools and graph arenas have now physically retired.
        if(detach_mandatory_workspace()) {
            mandatory_workspace_provider_->context_destroyed();
            mandatory_workspace_provider_.reset();
        }
    }
#endif
}

}  // namespace luce::common
