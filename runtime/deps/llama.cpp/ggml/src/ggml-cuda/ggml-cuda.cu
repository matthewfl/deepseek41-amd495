#include "../ggml-ds41-mxfp8-hilo.h"
#include <functional>
#include <cmath>
#include "ggml-cuda.h"
#include "ggml-cuda-eager-replay.h"
#include "ggml-cuda/trace.h"
#include "ggml-cuda-workspace.h"
#include "pool-two-region.h"
#include "ggml-cuda-ds41-prefill.h"
#include "ggml-impl.h"
#include "ggml-backend-impl.h"

#include "ggml-cuda/common.cuh"
#include "ggml-cuda/pool-allocation.h"
#include "ggml-cuda/vision-bias.cuh"
#include "ggml-cuda/f16-lt.cuh"
#include "ggml-cuda/hc-f32-lt.cuh"
#include "ggml-cuda/vision-rotary.cuh"
#include "ggml-cuda/vision-softmax.cuh"
#include "ggml-cuda/vision-av.cuh"
#include "ggml-cuda/acc.cuh"
#include "ggml-cuda/add-id.cuh"
#include "ggml-cuda/arange.cuh"
#include "ggml-cuda/argmax.cuh"
#include "ggml-cuda/argsort.cuh"
#include "ggml-cuda/binbcast.cuh"
#include "ggml-cuda/clamp.cuh"
#include "ggml-cuda/concat.cuh"
#include "ggml-cuda/conv-transpose-1d.cuh"
#include "ggml-cuda/conv2d.cuh"
#include "ggml-cuda/conv2d-dw.cuh"
#include "ggml-cuda/conv2d-transpose.cuh"
#include "ggml-cuda/convert.cuh"
#include "ggml-cuda/count-equal.cuh"
#include "ggml-cuda/cpy.cuh"
#include "ggml-cuda/cross-entropy-loss.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/diagmask.cuh"
#include "ggml-cuda/diag.cuh"
#include "ggml-cuda/fattn.cuh"
#include "ggml-cuda/fattn-sparse.cuh"
#include "ggml-cuda/paged-attn.cuh"
#include "ggml-cuda/getrows.cuh"
#include "ggml-cuda/turbo-wht.cuh"
#include "ggml-cuda/im2col.cuh"
#include "ggml-cuda/mmf.cuh"
#include "ggml-cuda/mmb.cuh"
#include "ggml-cuda/hc-mix.cuh"
#include "ggml-cuda/hc-cn.cuh"
#include "ggml-cuda/gated-norm.cuh"
#include "ggml-cuda/ple-conv.cuh"
#include "ggml-cuda/gdn-conv.cuh"
#include "ggml-cuda/mmq.cuh"
#include "ggml-cuda/mix-wmma-moe.cuh"
#include "ggml-cuda/mmvf.cuh"
#include "ggml-cuda/mmvq.cuh"
#include "ggml-cuda/moe-fused-combine.cuh"
#include "ggml-cuda/ds41-adaptive-ffn.cuh"
#include "ggml-cuda/rocmfp3_mix.cuh"
#include "ggml-cuda/mxfp8.cuh"
#include "ggml-cuda/ds41-dense-capture.cuh"
#include "ggml-cuda/rocmfp2_mix.cuh"
#include "ggml-cuda/norm.cuh"
#include "ggml-cuda/opt-step-adamw.cuh"
#include "ggml-cuda/opt-step-sgd.cuh"
#include "ggml-cuda/out-prod.cuh"
#include "ggml-cuda/pad.cuh"
#include "ggml-cuda/pool2d.cuh"
#include "ggml-cuda/quantize.cuh"
#include "ggml-cuda/rope.cuh"
#include "ggml-cuda/roll.cuh"
#include "ggml-cuda/scale.cuh"
#include "ggml-cuda/softcap.cuh"
#include "ggml-cuda/softmax.cuh"
#include "ggml-cuda/ssm-conv.cuh"
#include "ggml-cuda/ssm-scan.cuh"
#include "ggml-cuda/sum.cuh"
#include "ggml-cuda/sumrows.cuh"
#include "ggml-cuda/top-k.cuh"
#include "ggml-cuda/mean.cuh"
#include "ggml-cuda/tsembd.cuh"
#include "ggml-cuda/topk-moe.cuh"
#include "ggml-cuda/unary.cuh"
#include "ggml-cuda/upscale.cuh"
#include "ggml-cuda/wkv.cuh"
#include "ggml-cuda/gla.cuh"
#include "ggml-cuda/gated_delta_net.cuh"
#include "ggml-cuda/copy-batch.cuh"
#include "ggml-cuda/set.cuh"
#include "ggml-cuda/set-rows.cuh"
#include "ggml-cuda/pad_reflect_1d.cuh"
#include "ggml-cuda/solve_tri.cuh"
#include "ggml-cuda/tri.cuh"
#include "ggml-cuda/cumsum.cuh"
#include "ggml-cuda/fill.cuh"
#include "ggml-cuda/moe-fused.cuh"
#include "ggml-cuda/ds4-hc.cuh"
#include "ggml-cuda/ds4-indexer.cuh"
#include "ggml-cuda/ds41-vocab.cuh"
#include "ggml-cuda/ds41-dspark-qat.cuh"
#include "ggml-cuda/qsa-ids.cuh"
#include "ggml.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <cinttypes>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cfloat>
#include <initializer_list>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <cerrno>
#if defined(GGML_USE_HIP) && defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#endif
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <array>
#include <cstdlib>
#include <string>
#include <vector>

#if defined(GGML_USE_HIP)
static std::unordered_map<const ggml_tensor *, const ggml_tensor *> g_hc_marked_xn;
static std::unordered_set<const ggml_tensor *> g_hc_q8_xn;   // marked combines whose xn feeds a W8A8-eligible Q8_0 GEMM
#endif

static_assert(sizeof(half) == sizeof(ggml_fp16_t), "wrong fp16 size");

static thread_local int ggml_cuda_mmvq_max_ncols_override = 0;
static thread_local int ggml_cuda_ds4_mix_mmv_max_tokens = GGML_CUDA_DS4_MIX_MMV_MAX_TOKENS;
static thread_local bool ggml_cuda_graphs_disabled_override = false;
static thread_local bool ggml_cuda_mmvq_batch_invariant_enabled = false;

static thread_local ggml_cuda_qwen4exp_profile qwen4exp_profile = GGML_CUDA_QWEN4EXP_OFF;

ggml_cuda_qwen4exp_profile ggml_backend_cuda_set_qwen4exp_profile(ggml_cuda_qwen4exp_profile profile) {
    const auto previous = qwen4exp_profile;
    qwen4exp_profile = profile;
    return previous;
}

// A qwen4exp graph on any device: its fusions without gfx1151 kernels (WMMA,
// MMB) apply on the other GPU of a split too.
bool ggml_cuda_qwen4exp_graph() {
    return qwen4exp_profile == GGML_CUDA_QWEN4EXP_DEFAULT;
}

// The profile's kernels and fusions are tuned for gfx1151: with a second GPU in the
// same graph (split mode) they apply only while that device is current.
bool ggml_cuda_qwen4exp_enabled() {
    return qwen4exp_profile == GGML_CUDA_QWEN4EXP_DEFAULT &&
           GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ggml_cuda_get_device()].cc);
}

bool ggml_backend_cuda_qwen4exp_supported(ggml_backend_t backend) {
#if defined(GGML_USE_HIP)
    return ggml_backend_is_cuda(backend) &&
        ggml_cuda_info().devices[ggml_backend_cuda_get_device_id(backend)].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151;
#else
    GGML_UNUSED(backend);
    return false;
#endif
}

bool ggml_backend_cuda_qsa_supported(ggml_backend_t backend) {
#if defined(GGML_USE_HIP)
    return ggml_backend_cuda_qwen4exp_supported(backend) || (ggml_backend_is_cuda(backend) &&
        GGML_CUDA_CC_IS_RDNA4(ggml_cuda_info().devices[ggml_backend_cuda_get_device_id(backend)].cc));
#else
    GGML_UNUSED(backend);
    return false;
#endif
}

extern "C" bool ggml_backend_cuda_set_mmvq_batch_invariant(bool enabled) {
    const bool previous = ggml_cuda_mmvq_batch_invariant_enabled;
    ggml_cuda_mmvq_batch_invariant_enabled = enabled;
    return previous;
}

extern "C" void ggml_backend_cuda_mul_mat_whole_row_lanes(ggml_tensor * mul_mat) {
    GGML_ASSERT(mul_mat != nullptr && mul_mat->op == GGML_OP_MUL_MAT);
    ggml_set_op_params_i32(mul_mat, 1, GGML_CUDA_WHOLE_ROW_LANES);
}

bool ggml_cuda_mmvq_batch_invariant() {
    return ggml_cuda_mmvq_batch_invariant_enabled;
}

extern "C" int ggml_backend_cuda_set_ds4_mix_mmv_max_tokens_override(int max_tokens) {
    GGML_ASSERT(max_tokens >= 0 && max_tokens <= GGML_CUDA_DS4_MIX_MMV_PAGED_MAX_TOKENS);
    const int previous = ggml_cuda_ds4_mix_mmv_max_tokens;
    ggml_cuda_ds4_mix_mmv_max_tokens = max_tokens ? max_tokens : GGML_CUDA_DS4_MIX_MMV_MAX_TOKENS;
    return previous;
}

extern "C" int ggml_backend_cuda_set_mmvq_max_ncols_override(int max_ncols) {
    const int previous = ggml_cuda_mmvq_max_ncols_override;
    ggml_cuda_mmvq_max_ncols_override = std::max(0, max_ncols);
    return previous;
}

extern "C" bool ggml_backend_cuda_set_graphs_disabled_override(bool disabled) {
    const bool previous = ggml_cuda_graphs_disabled_override;
    ggml_cuda_graphs_disabled_override = disabled;
    return previous;
}

static bool ggml_cuda_graphs_disabled_for_device(int device) {
    static const uint64_t disabled_mask = []() {
        uint64_t mask = 0;
        const char * cursor = std::getenv("GGML_CUDA_DISABLE_GRAPHS_DEVICES");
        while (cursor && *cursor) {
            char * end = nullptr;
            const long id = std::strtol(cursor, &end, 10);
            if (end == cursor) {
                ++cursor;
                continue;
            }
            if (id >= 0 && id < 64) {
                mask |= uint64_t{1} << id;
            }
            cursor = end;
        }
        return mask;
    }();
    return device >= 0 && device < 64 &&
        (disabled_mask & (uint64_t{1} << device)) != 0;
}

[[noreturn]]
void ggml_cuda_error(const char * stmt, const char * func, const char * file, int line, const char * msg) {
    int id = -1; // in case cudaGetDevice fails
    (void)cudaGetDevice(&id);

    GGML_LOG_ERROR(GGML_CUDA_NAME " error: %s\n", msg);
    GGML_LOG_ERROR("  current device: %d, in function %s at %s:%d\n", id, func, file, line);
    GGML_LOG_ERROR("  %s\n", stmt);
    // abort with GGML_ABORT to get a stack trace
    GGML_ABORT(GGML_CUDA_NAME " error");
}

// this is faster on Windows
// probably because the Windows CUDA libraries forget to make this check before invoking the drivers
void ggml_cuda_set_device(int device) {
    int current_device;
    CUDA_CHECK(cudaGetDevice(&current_device));

    if (device == current_device) {
        return;
    }

    CUDA_CHECK(cudaSetDevice(device));
}

int ggml_cuda_get_device() {
    int id;
    CUDA_CHECK(cudaGetDevice(&id));
    return id;
}

// dflash: auto-enable unified (managed) memory on integrated GPUs (APU shared RAM)
// ONLY for allocations large enough that a plain device buffer plus the mmap source
// page cache (~2x size) would not fit in RAM and would thrash (e.g. an ~86GB DeepSeek-V4
// model on a 125GB box). Managed memory has measurable alloc + access overhead on
// this APU, so small models that fit stay on the faster hipMalloc path (verified:
// 16GB model loads 3s / decodes 11.8 tok/s on hipMalloc vs 15s / 10.9 on managed).
// The cached ggml_cuda_info().devices[].integrated is hard-forced false (#15034
// dodge), so probe a FRESH cudaDeviceProp. Opt out: LUCE_HIP_NO_AUTO_UMA=1.
// Force-all: GGML_CUDA_ENABLE_UNIFIED_MEMORY. Tune gate: LUCE_HIP_UMA_MIN_FRAC.
static size_t ggml_cuda_total_ram_bytes() {
    static const size_t cached = []() -> size_t {
        size_t bytes = 0;
        FILE * f = fopen("/proc/meminfo", "r");
        if (f) {
            char line[256];
            unsigned long kb = 0;
            while (fgets(line, sizeof(line), f)) {
                if (sscanf(line, "MemTotal: %lu kB", &kb) == 1) { bytes = (size_t) kb * 1024; break; }
            }
            fclose(f);
        }
        return bytes;
    }();
    return cached;
}

static bool ggml_cuda_device_is_integrated(int device) {
    static const std::array<bool, GGML_CUDA_MAX_DEVICES> integrated = []() {
        std::array<bool, GGML_CUDA_MAX_DEVICES> flags{};
        int n = 0;
        if (cudaGetDeviceCount(&n) != cudaSuccess) { n = 0; }
        for (int i = 0; i < n && i < GGML_CUDA_MAX_DEVICES; i++) {
            cudaDeviceProp prop;
            flags[i] = (cudaGetDeviceProperties(&prop, i) == cudaSuccess && prop.integrated);
        }
        return flags;
    }();
    return device >= 0 && device < GGML_CUDA_MAX_DEVICES && integrated[device];
}

static bool ggml_cuda_device_use_uma(int device, size_t size) {
    if (getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr) {
        return true;
    }
    if (ggml_cuda_qwen4exp_enabled() || getenv("LUCE_HIP_NO_AUTO_UMA") != nullptr) {
        return false;
    }
    if (!ggml_cuda_device_is_integrated(device)) {
        return false;
    }
    size_t total_ram = ggml_cuda_total_ram_bytes();
    if (total_ram == 0) {
        return false; // unknown RAM: stay conservative on the legacy path
    }
    double frac = 0.45;
    const char * fenv = getenv("LUCE_HIP_UMA_MIN_FRAC");
    if (fenv != nullptr) {
        double v = atof(fenv);
        if (v > 0.0 && v < 1.0) { frac = v; }
    }
    bool use = (double) size > frac * (double) total_ram;
    if (use) {
        GGML_LOG_INFO("ggml_cuda: device %d integrated, alloc %.1f GiB (> %.0f%% of %.1f GiB RAM) "
                      "-> unified (managed) memory; small models stay on hipMalloc "
                      "(LUCE_HIP_NO_AUTO_UMA=1 to disable)\n",
                      device, (double) size / 1073741824.0, frac * 100.0,
                      (double) total_ram / 1073741824.0);
    }
    return use;
}

// Host spill for integrated GPUs (ggml_backend_cuda_set_host_spill): while it
// is on, a device allocation that would leave less than `carve_reserve` free in
// the carve goes to locked host memory instead, which the GPU reads from the
// same DRAM. Those buffers are tracked here and released with cudaFreeHost.
struct ggml_cuda_host_spill_state {
    size_t carve_reserve = 0;
    size_t host_left = 0;
    size_t host_used = 0;
};
static std::mutex g_host_spill_mutex;
static ggml_cuda_host_spill_state g_host_spill[GGML_CUDA_MAX_DEVICES];
struct ggml_cuda_host_spill_allocation {int device;size_t bytes;bool budgeted;};
static std::unordered_map<void *, ggml_cuda_host_spill_allocation> g_host_spill_ptrs;

static bool ggml_cuda_host_spill_take(void * p) {
    std::lock_guard<std::mutex> lock(g_host_spill_mutex);
    auto it = g_host_spill_ptrs.find(p);
    if (it == g_host_spill_ptrs.end()) return false;
    ggml_cuda_host_spill_state & st = g_host_spill[it->second.device];
    st.host_used -= it->second.bytes;
    // The freed bytes go back to the budget while spill is on.
    if (it->second.budgeted && st.carve_reserve > 0) st.host_left += it->second.bytes;
    g_host_spill_ptrs.erase(it);
    return true;
}

// Host bytes this process may lock: unlimited with CAP_IPC_LOCK (a root
// service), else RLIMIT_MEMLOCK, its soft limit first raised to the hard one.
static size_t ggml_cuda_lockable_host_bytes() {
#if defined(GGML_USE_HIP) && defined(__linux__)
    if (FILE * f = fopen("/proc/self/status", "r")) {
        char line[256];
        unsigned long long cap_eff = 0;
        bool found = false;
        while (fgets(line, sizeof(line), f)) {
            if (sscanf(line, "CapEff: %llx", &cap_eff) == 1) { found = true; break; }
        }
        fclose(f);
        constexpr int cap_ipc_lock = 14;
        if (found && (cap_eff >> cap_ipc_lock) & 1) return SIZE_MAX;
    }
    struct rlimit rl;
    if (getrlimit(RLIMIT_MEMLOCK, &rl) != 0) return 0;
    if (rl.rlim_cur < rl.rlim_max) {
        rl.rlim_cur = rl.rlim_max;
        if (setrlimit(RLIMIT_MEMLOCK, &rl) != 0) (void) getrlimit(RLIMIT_MEMLOCK, &rl);
    }
    return rl.rlim_cur == RLIM_INFINITY ? SIZE_MAX : (size_t) rl.rlim_cur;
#else
    return 0;
#endif
}

#if defined(GGML_USE_HIP) && defined(__linux__)
// Locked, coarse-grained host memory for a device buffer. It must be locked:
// the GPU does not mark the host pages it reads as accessed, so reclaim takes
// them for cold and swaps them out, and every swap-in evicts all GPU queues of
// the process until the pages are back.
static bool ggml_cuda_host_spill_malloc(void ** ptr, size_t size, int device,
                                       bool admitted=false,bool force=false,const char *kind="GraphBuffer") {
    // The budget is reserved up front and refunded on failure, so concurrent
    // allocations cannot overdraw it.
    size_t carve_reserve = 0;
    {
        std::lock_guard<std::mutex> lock(g_host_spill_mutex);
        ggml_cuda_host_spill_state & st = g_host_spill[device];
        if(admitted) {
            // The allocation already holds its mandatory host-physical ticket.
            // Preserve small native runway for kernel pools/driver metadata.
            carve_reserve=size_t(512)<<20;
        } else {
            if (st.carve_reserve == 0 || st.host_left < size) return false;
            carve_reserve = st.carve_reserve;
            st.host_left -= size;
        }
    }
    const auto refund = [&]() {
        std::lock_guard<std::mutex> lock(g_host_spill_mutex);
        if(!admitted)g_host_spill[device].host_left += size;
        return false;
    };
    size_t free_b = 0, total_b = 0;
    if (!force && (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
                   (admitted?!ggml_cuda_admitted_graph_needs_mapping(size,free_b):
                    (size<=SIZE_MAX-carve_reserve && free_b>=size+carve_reserve)))) {
        return refund();
    }
    if (hipHostMalloc(ptr, size, hipHostMallocNonCoherent) != hipSuccess) {
        (void) hipGetLastError();
        return refund();
    }
    // Kernels get this pointer as a device address: take the spill only
    // where the host mapping has the same address on the device.
    void * dev_ptr = nullptr;
    if (hipHostGetDevicePointer(&dev_ptr, *ptr, 0) != hipSuccess || dev_ptr != *ptr) {
        (void) hipGetLastError();
        (void) hipHostFree(*ptr);
        *ptr = nullptr;
        return refund();
    }
    if (mlock(*ptr, size) != 0) {
        GGML_LOG_WARN("ggml_cuda: cannot lock %.1f MiB of host memory for device %d (%s)\n",
                      size / 1048576.0, device, strerror(errno));
        (void) hipHostFree(*ptr);
        *ptr = nullptr;
        return refund();
    }
    std::lock_guard<std::mutex> lock(g_host_spill_mutex);
    g_host_spill[device].host_used += size;
    g_host_spill_ptrs[*ptr] = {device,size,!admitted};
    if(admitted)GGML_LOG_INFO("ggml_cuda: admitted %s %.2f MiB uses locked host mapping on device %d\n",kind,size/1048576.0,device);
    return true;
}
#endif

size_t ggml_backend_cuda_set_host_spill(int device, size_t carve_reserve, size_t host_bytes) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES || !ggml_cuda_device_is_integrated(device)) {
        return 0;
    }
    if (carve_reserve == 0 || host_bytes == 0) {
        carve_reserve = 0;
        host_bytes = 0;
    }
    // Under a finite lock limit, leave room for the runtime's own pinned
    // buffers (copy staging, graph inputs).
    const size_t lockable = ggml_cuda_lockable_host_bytes();
    constexpr size_t pinned_headroom = (size_t) 512 << 20;
    host_bytes = std::min(host_bytes, lockable == SIZE_MAX ? lockable
                                      : lockable > pinned_headroom ? lockable - pinned_headroom : 0);
    std::lock_guard<std::mutex> lock(g_host_spill_mutex);
    ggml_cuda_host_spill_state & st = g_host_spill[device];
    st.carve_reserve = host_bytes > 0 ? carve_reserve : 0;
    // Spills still alive count against the new budget.
    st.host_left = host_bytes > st.host_used ? host_bytes - st.host_used : 0;
    return host_bytes;
}

size_t ggml_backend_cuda_host_spill_bytes(int device) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES) return 0;
    std::lock_guard<std::mutex> lock(g_host_spill_mutex);
    return g_host_spill[device].host_used;
}

static cudaError_t ggml_cuda_device_malloc(void ** ptr, size_t size, int device, bool * out_managed = nullptr,bool admitted_graph=false) {
    ggml_cuda_set_device(device);
    cudaError_t err;
    bool managed = false;
    if (ggml_cuda_device_use_uma(device, size)) {
        err = cudaMallocManaged(ptr, size);
        if (err == cudaSuccess) {
            managed = true;
        }
#if defined(GGML_USE_HIP)
        if (err == hipSuccess) {
            // hipMemAdviseSetCoarseGrain is an optional performance hint;
            // ignore errors (e.g. hipErrorInvalidValue on some APU/iGPU configs).
            (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
            (void)hipGetLastError(); // clear any error
        }

        // fall back to cudaMalloc if not supported (e.g. on Windows)
        if (err == hipErrorNotSupported) {
            static bool warned_unsupported = false;
            if (!warned_unsupported) {
                GGML_LOG_WARN("hipMallocManaged unsupported, falling back to hipMalloc.\n");
                warned_unsupported = true;
            }

            err = cudaMalloc(ptr, size);
            managed = false;
        }
#endif // defined(GGML_USE_HIP)
    } else {
#if defined(GGML_USE_HIP) && defined(__linux__)
        // Only buffers spill: their context frees a spilled pointer with
        // cudaFreeHost, the pools (no out_managed) would cudaFree it.
        if (out_managed && ggml_cuda_host_spill_malloc(ptr,size,device,admitted_graph)) {
            *out_managed = true;  // CPU-addressable
            return cudaSuccess;
        }
#endif // defined(GGML_USE_HIP) && defined(__linux__)
        err = cudaMalloc(ptr, size);
#if defined(GGML_USE_HIP) && defined(__linux__)
        if(err==hipErrorOutOfMemory && admitted_graph && out_managed &&
           ggml_cuda_device_is_integrated(device)) {
            (void)cudaGetLastError();
            if(ggml_cuda_host_spill_malloc(ptr,size,device,true,true)) {
                *out_managed=true;
                return cudaSuccess;
            }
        }
#endif
#if defined(GGML_USE_HIP)
        // An integrated GPU with a large carve (e.g. 64 GiB) can fill its
        // device heap mid-load while host RAM still has room. Retry as managed
        // memory so the carve and GTT are usable together; same opt-out as
        // the auto-UMA path above.
        if (err != cudaSuccess && !ggml_cuda_qwen4exp_enabled() && getenv("LUCE_HIP_NO_AUTO_UMA") == nullptr &&
            ggml_cuda_device_is_integrated(device)) {
            (void)hipGetLastError();
            err = cudaMallocManaged(ptr, size);
            if (err == cudaSuccess) {
                managed = true;
                (void)cudaMemAdvise(*ptr, size, hipMemAdviseSetCoarseGrain, device);
                (void)hipGetLastError();
                static bool logged = false;
                if (!logged) {
                    GGML_LOG_INFO("ggml_cuda: device %d heap full; overflowing to unified (managed) memory\n",
                                  device);
                    logged = true;
                }
            }
        }
#endif // defined(GGML_USE_HIP)
    }
    if (out_managed != nullptr) {
        *out_managed = managed && (err == cudaSuccess);
    }
    return err;
}

#if defined(GGML_USE_HIP)
static int ggml_cuda_parse_id(char devName[]) {
    // A list of possible Target IDs can be found under the rocclr/clr repo in device.cpp
    // these values are not stable so this is susceptible to breakage
    // https://github.com/ROCm/clr/blob/amd-staging/rocclr/device/device.cpp
    int archMajor = 0x0;
    int archMinor = 0x0;
    int archNum = GGML_CUDA_CC_OFFSET_AMD;
    int archLen = strlen(devName);
    char archName[archLen + 1];

    // strip leading 'gfx' while copying into our buffer
    if (archLen > 3) {
        strcpy(archName, &devName[3]);
        archLen -= 3;
    }

    // trim trailing :xnack- or :sramecc- statuses
    archLen = strcspn(archName, ":");
    archName[archLen] = '\0';

    // tease out the version information
    if (archLen > 8) {
        // versions labeled generic use '-' as delimiter
        // strip the trailing "-generic" then iterate through what remains
        if ((strstr(archName, "-generic"))) {
            archName[archLen - 8] = '\0';
            char * pch;
            if ((pch = strtok(archName, "-"))) {
                archMajor = (int)strtoul(pch, 0, 16);
                if ((pch = strtok(NULL, "-"))) {
                    archMinor = 0x10 * (int)strtoul(pch, 0, 16);
                }
            }
        }
    } else if (archLen >= 3) {
        // last two digits should be the minor * 0x10 + stepping
        archMinor = (int)strtoul(&archName[archLen - 2], 0, 16);
        archName[archLen - 2] = '\0';

        // only the major version remains
        archMajor = (int)strtoul(archName, 0, 16);
    }
    archNum += archMajor * 0x100;
    archNum += archMinor;
    return archNum;
}
#endif // defined(GGML_USE_HIP)

static ggml_cuda_device_info ggml_cuda_init() {
    ggml_cuda_device_info info = {};

    cudaError_t err = cudaGetDeviceCount(&info.device_count);
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: failed to initialize " GGML_CUDA_NAME ": %s\n", __func__, cudaGetErrorString(err));
        return info;
    }

    GGML_ASSERT(info.device_count <= GGML_CUDA_MAX_DEVICES);

    int64_t total_vram = 0;
    for (int id = 0; id < info.device_count; ++id) {
        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));
        total_vram += prop.totalGlobalMem;
    }
    GGML_LOG_INFO("%s: found %d " GGML_CUDA_NAME " devices (Total VRAM: %zu MiB):\n",
                  __func__, info.device_count, (size_t)(total_vram / (1024 * 1024)));
    total_vram = 0;

    std::vector<std::pair<int, std::string>> turing_devices_without_mma;
    for (int id = 0; id < info.device_count; ++id) {
        int device_vmm = 0;

#if defined(GGML_USE_VMM)
        CUdevice device;
        CU_CHECK(cuDeviceGet(&device, id));
        CU_CHECK(cuDeviceGetAttribute(&device_vmm, CU_DEVICE_ATTRIBUTE_VIRTUAL_MEMORY_MANAGEMENT_SUPPORTED, device));

        if (device_vmm) {
            CUmemAllocationProp alloc_prop = {};
            alloc_prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            alloc_prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            alloc_prop.location.id = id;
            CU_CHECK(cuMemGetAllocationGranularity(&info.devices[id].vmm_granularity, &alloc_prop, CU_MEM_ALLOC_GRANULARITY_RECOMMENDED));
        }
#endif // defined(GGML_USE_VMM)
        info.devices[id].vmm = !!device_vmm;

        cudaDeviceProp prop;
        CUDA_CHECK(cudaGetDeviceProperties(&prop, id));

        info.default_tensor_split[id] = total_vram;
        total_vram += prop.totalGlobalMem;
        info.devices[id].integrated = false; // Temporarily disabled due to issues with corrupted output (e.g. #15034)
        info.devices[id].nsm        = prop.multiProcessorCount;
        info.devices[id].smpb       = prop.sharedMemPerBlock;
        info.devices[id].warp_size  = prop.warpSize;

#ifndef GGML_USE_MUSA
        int supports_coop_launch = 0;
        CUDA_CHECK(cudaDeviceGetAttribute(&supports_coop_launch, cudaDevAttrCooperativeLaunch, id));
        info.devices[id].supports_cooperative_launch = !!supports_coop_launch;
#else
        info.devices[id].supports_cooperative_launch = false;
#endif // !(GGML_USE_MUSA)

#if defined(GGML_USE_HIP)
        info.devices[id].smpbo = prop.sharedMemPerBlock;

        info.devices[id].cc = ggml_cuda_parse_id(prop.gcnArchName);
        if ((info.devices[id].cc & 0xff00) == 0x0) {
            GGML_LOG_WARN("invalid architecture ID received for device %d %s: %s  cc %d.%d\n",
                            id, prop.name, prop.gcnArchName, prop.major, prop.minor);

            // Fallback to prop.major and prop.minor
            if (prop.major > 0) {
                info.devices[id].cc = GGML_CUDA_CC_OFFSET_AMD + prop.major * 0x100;
                info.devices[id].cc += prop.minor * 0x10;
            }
        }
        GGML_LOG_INFO("  Device %d: %s, %s (0x%x), VMM: %s, Wave Size: %d, VRAM: %zu MiB\n",
                      id, prop.name, prop.gcnArchName, info.devices[id].cc & 0xffff,
                      device_vmm ? "yes" : "no", prop.warpSize,
                      (size_t)(prop.totalGlobalMem / (1024 * 1024)));
#elif defined(GGML_USE_MUSA)
        // FIXME: Ensure compatibility with varying warp sizes across different MUSA archs.
        info.devices[id].warp_size = 32;
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = GGML_CUDA_CC_OFFSET_MTHREADS + prop.major * 0x100;
        info.devices[id].cc += prop.minor * 0x10;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      (size_t)(prop.totalGlobalMem / (1024 * 1024)));
#else
        info.devices[id].smpbo = prop.sharedMemPerBlockOptin;
        info.devices[id].cc = 100*prop.major + 10*prop.minor;
        GGML_LOG_INFO("  Device %d: %s, compute capability %d.%d, VMM: %s, VRAM: %zu MiB\n",
                      id, prop.name, prop.major, prop.minor, device_vmm ? "yes" : "no",
                      (size_t)(prop.totalGlobalMem / (1024 * 1024)));
        std::string device_name(prop.name);
        if (device_name == "NVIDIA GeForce MX450") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name == "NVIDIA GeForce MX550") {
            turing_devices_without_mma.push_back({ id, device_name });
        } else if (device_name.substr(0, 21) == "NVIDIA GeForce GTX 16") {
            turing_devices_without_mma.push_back({ id, device_name });
        }

        // Temporary performance fix:
        // Setting device scheduling strategy for iGPUs with cc121 to "spinning" to avoid delays in cuda synchronize calls.
        // TODO: Check for future drivers the default scheduling strategy and
        // remove this call again when cudaDeviceScheduleSpin is default.
        if (prop.major == 12 && prop.minor == 1) {
            CUDA_CHECK(cudaSetDevice(id));
            CUDA_CHECK(cudaSetDeviceFlags(cudaDeviceScheduleSpin));
        }

#endif  // defined(GGML_USE_HIP)
    }

    if (ggml_cuda_highest_compiled_arch(GGML_CUDA_CC_TURING) >= GGML_CUDA_CC_TURING && !turing_devices_without_mma.empty()) {
        GGML_LOG_INFO("The following devices will have suboptimal performance due to a lack of tensor cores:\n");
        for (size_t device_pos = 0; device_pos < turing_devices_without_mma.size(); device_pos++) {
            GGML_LOG_INFO(
                "  Device %d: %s\n", turing_devices_without_mma[device_pos].first, turing_devices_without_mma[device_pos].second.c_str());
        }
        GGML_LOG_INFO(
            "Consider compiling with CMAKE_CUDA_ARCHITECTURES=61-virtual;80-virtual and DGGML_CUDA_FORCE_MMQ to force the use of the Pascal code for Turing.\n");
    }

    for (int id = 0; id < info.device_count; ++id) {
        info.default_tensor_split[id] /= total_vram;
    }

    // configure logging to stdout
    // CUBLAS_CHECK(cublasLoggerConfigure(1, 1, 0, nullptr));

    for (int id = 0; id < info.device_count; ++id) {
        ggml_cuda_set_device(id);
        for (int id_other = 0; id_other < info.device_count; ++id_other) {
            if (id == id_other) {
                continue;
            }
            int can_access_peer;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can_access_peer, id, id_other));
            if (can_access_peer) {
                CUDA_CHECK(cudaDeviceEnablePeerAccess(id_other, 0));
            }
        }
    }

    return info;
}

const ggml_cuda_device_info & ggml_cuda_info() {
    static ggml_cuda_device_info info = ggml_cuda_init();
    return info;
}

// #define DEBUG_CUDA_MALLOC

#include "scratch-accounting.h"
#include "workspace-provider.h"
// Fixed-size device-wide pool domain. No backend-context ABI/layout changes;
// includes pools from every context on a device, never private-job attribution.
static ggml_cuda_scratch_accounting ggml_cuda_device_scratch[GGML_CUDA_MAX_DEVICES];
static ggml_cuda_workspace_binding ggml_cuda_workspace_devices[GGML_CUDA_MAX_DEVICES];
using ggml_cuda_workspace_record = ggml_cuda_pool_physical_record;
using ggml_cuda_workspace_record_value = std::pair<void *const, ggml_cuda_workspace_record>;
using ggml_cuda_workspace_records = std::map<void *, ggml_cuda_workspace_record,
    std::less<void *>, ggml_cuda_workspace_allocator<ggml_cuda_workspace_record_value>>;

static ggml_cuda_workspace_records::node_type ggml_cuda_workspace_prepare_record(
        int device, size_t bytes, ggml_cuda_workspace_kind kind) {
    auto ticket = ggml_cuda_workspace_devices[device].reserve(ggml_cuda_workspace_page_charge(bytes), kind);
    if (!ticket) return {};
    // Allocate bookkeeping BEFORE the driver allocation. Node insertion below
    // transfers an existing std::map node without another heap allocation.
    ggml_cuda_workspace_records staging{
        ggml_cuda_workspace_allocator<ggml_cuda_workspace_record_value>(&ggml_cuda_workspace_devices[device])};
    staging.emplace(nullptr, ggml_cuda_workspace_record{std::move(ticket), false});
    return staging.extract(staging.begin());
}

static void ggml_cuda_workspace_commit_record(ggml_cuda_workspace_records &records,
        void *ptr, ggml_cuda_workspace_records::node_type record, bool locked_host = false) {
    if (record.empty()) return;
    record.key() = ptr;
    record.mapped().materialized(locked_host);
    auto result = records.insert(std::move(record));
    GGML_ASSERT(result.inserted);
}

// Retire placement and admission together only after the driver confirms free.
static void ggml_cuda_pool_release_physical(ggml_cuda_workspace_records &records, void *ptr) {
    const auto record = records.find(ptr);
    if (record == records.end()) {
        CUDA_CHECK(cudaFree(ptr));
        return;
    }
    CUDA_CHECK(record->second.release([&] { return cudaFree(ptr); }, [&] {
        const auto status = cudaFreeHost(ptr);
        if (status == cudaSuccess) GGML_ASSERT(ggml_cuda_host_spill_take(ptr));
        return status;
    }));
    records.erase(record);
}

// buffer pool for cuda (legacy)
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
#include "eager-replay-limits.h"
struct ggml_cuda_eager_replay_state {
    static constexpr size_t max_signature=ggml_cuda_eager_max_signature_bytes;
    static constexpr size_t opaque_admission=ggml_cuda_eager_opaque_admission_bytes;
    static constexpr size_t cache_entries=6;
    struct AtomicStats {
        std::atomic<uint64_t> captures{0},replays{0},warmups{0},evictions{0},key_misses{0},fallbacks{0},scope_eligible{0},graph_nodes{0};
        std::atomic<uint64_t> hip_nodes_last{0};
        std::atomic<uint64_t> hip_nodes_max{0};
        std::atomic<uint64_t> hip_nodes_current{0};
        std::atomic<uint64_t> hip_nodes_peak{0};
        std::atomic<uint64_t> live_execs_current{0};
        std::atomic<uint64_t> live_execs_peak{0};
        std::atomic<uint64_t> signature_bytes_current{0};
        std::atomic<uint64_t> signature_bytes_peak{0};
        std::atomic<uint64_t> signature_capacity_current{0};
        std::atomic<uint64_t> signature_capacity_peak{0};
        std::atomic<uint64_t> evicted_signatures_lru{0};
        std::atomic<uint64_t> evicted_execs_lru{0};
        std::atomic<uint64_t> evicted_signatures_range{0};
        std::atomic<uint64_t> evicted_execs_range{0};
        std::atomic<uint64_t> evicted_signatures_arena{0};
        std::atomic<uint64_t> evicted_execs_arena{0};
        std::atomic<uint64_t> evicted_signatures_provider{0};
        std::atomic<uint64_t> evicted_execs_provider{0};
        std::atomic<uint64_t> evicted_signatures_other{0};
        std::atomic<uint64_t> evicted_execs_other{0};
        std::atomic<const char *> last_fallback{"none"},last_eviction{"none"};
        ggml_cuda_eager_replay_stats snapshot() const {
            ggml_cuda_eager_replay_stats out;
            out.captures=captures.load();out.replays=replays.load();out.warmups=warmups.load();
            out.evictions=evictions.load();out.key_misses=key_misses.load();out.fallbacks=fallbacks.load();
            out.scope_eligible=scope_eligible.load();out.graph_nodes=graph_nodes.load();
            out.hip_nodes_last=hip_nodes_last.load();
            out.hip_nodes_max=hip_nodes_max.load();
            out.hip_nodes_current=hip_nodes_current.load();
            out.hip_nodes_peak=hip_nodes_peak.load();
            out.live_execs_current=live_execs_current.load();
            out.live_execs_peak=live_execs_peak.load();
            out.signature_bytes_current=signature_bytes_current.load();
            out.signature_bytes_peak=signature_bytes_peak.load();
            out.signature_capacity_current=signature_capacity_current.load();
            out.signature_capacity_peak=signature_capacity_peak.load();
            out.evicted_signatures_lru=evicted_signatures_lru.load();
            out.evicted_execs_lru=evicted_execs_lru.load();
            out.evicted_signatures_range=evicted_signatures_range.load();
            out.evicted_execs_range=evicted_execs_range.load();
            out.evicted_signatures_arena=evicted_signatures_arena.load();
            out.evicted_execs_arena=evicted_execs_arena.load();
            out.evicted_signatures_provider=evicted_signatures_provider.load();
            out.evicted_execs_provider=evicted_execs_provider.load();
            out.evicted_signatures_other=evicted_signatures_other.load();
            out.evicted_execs_other=evicted_execs_other.load();
            out.last_fallback=last_fallback.load();out.last_eviction=last_eviction.load();return out;
        }
    } stats;
    std::shared_ptr<const void> resident_lease, opaque_permit;
    const ggml_cgraph *armed_graph=nullptr;
    bool in_compute=false;
    struct Entry {
        cudaGraph_t graph=nullptr;
        cudaGraphExec_t exec=nullptr;
        std::pmr::vector<uint8_t> signature;
        uint64_t generation=0,last_use=0;
        size_t captured_nodes=0;
        explicit Entry(std::pmr::memory_resource *resource):signature(resource?resource:std::pmr::null_memory_resource()){}
        void rebind(std::pmr::memory_resource *resource) {
            GGML_ASSERT(signature.empty()&&!signature.capacity());
            signature.~vector();new(&signature)std::pmr::vector<uint8_t>(resource?resource:std::pmr::null_memory_resource());
        }
    };
    std::shared_ptr<ggml_cuda_workspace_provider> provider;
    std::array<Entry,cache_entries> entries;
    uint64_t counter=0;
    ggml_cuda_eager_replay_state(int device,std::shared_ptr<ggml_cuda_workspace_provider> p)
        :provider(std::move(p)),entries{Entry(provider->eager_replay_signature_resource()),Entry(provider->eager_replay_signature_resource()),
            Entry(provider->eager_replay_signature_resource()),Entry(provider->eager_replay_signature_resource()),
            Entry(provider->eager_replay_signature_resource()),Entry(provider->eager_replay_signature_resource())}{GGML_UNUSED(device);}
    void fallback(const char *reason) {++stats.fallbacks;stats.last_fallback=reason;}
    void release_unused_opaque() {
        for(const auto &entry:entries)if(entry.exec)return;
        opaque_permit.reset();
    }
    enum class Eviction { lru, range, arena, provider, other };
    void refresh_sizes() {
        uint64_t nodes=0,execs=0,bytes=0,capacity=0;
        for(const auto &entry:entries) {
            nodes+=entry.captured_nodes;execs+=entry.exec!=nullptr;
            bytes+=entry.signature.size();capacity+=entry.signature.capacity();
        }
        stats.hip_nodes_current=nodes;stats.live_execs_current=execs;
        stats.signature_bytes_current=bytes;stats.signature_capacity_current=capacity;
        // Mutations are serialized by the backend owner; readers only load atomics.
        stats.hip_nodes_peak=std::max(stats.hip_nodes_peak.load(),nodes);
        stats.live_execs_peak=std::max(stats.live_execs_peak.load(),execs);
        stats.signature_bytes_peak=std::max(stats.signature_bytes_peak.load(),bytes);
        stats.signature_capacity_peak=std::max(stats.signature_capacity_peak.load(),capacity);
    }
    size_t clear_entry(Entry &entry,Eviction reason=Eviction::other) {
        const bool had_exec=entry.exec!=nullptr,occupied=!entry.signature.empty();
        switch(reason) {
            case Eviction::lru: stats.evicted_signatures_lru+=occupied;stats.evicted_execs_lru+=had_exec;break;
            case Eviction::range: stats.evicted_signatures_range+=occupied;stats.evicted_execs_range+=had_exec;break;
            case Eviction::arena: stats.evicted_signatures_arena+=occupied;stats.evicted_execs_arena+=had_exec;break;
            case Eviction::provider: stats.evicted_signatures_provider+=occupied;stats.evicted_execs_provider+=had_exec;break;
            case Eviction::other: stats.evicted_signatures_other+=occupied;stats.evicted_execs_other+=had_exec;break;
        }

        if(entry.exec) {CUDA_CHECK(cudaGraphExecDestroy(entry.exec));entry.exec=nullptr;}
        if(entry.graph) {CUDA_CHECK(cudaGraphDestroy(entry.graph));entry.graph=nullptr;}
        if(occupied)++stats.evictions;
        // Release capacity too: total signature metadata is <=8MiB across
        // all slots, not 8MiB per previously largest resident variant.
        {decltype(entry.signature) empty(entry.signature.get_allocator());entry.signature.swap(empty);}
        entry.generation=entry.last_use=entry.captured_nodes=0;
        release_unused_opaque();refresh_sizes();return occupied?1:0;
    }
    bool empty() const {for(const auto &entry:entries)if(!entry.signature.empty())return false;return true;}
    size_t clear(Eviction reason=Eviction::other) {size_t n=0;for(auto &entry:entries)n+=clear_entry(entry,reason);return n;}
    ~ggml_cuda_eager_replay_state(){clear();}
};
#endif

struct ggml_cuda_pool_leg : public ggml_cuda_pool {
    // Free buffers keyed by size. alloc() takes the smallest cached buffer
    // that fits, the same best-fit choice the original linear scan made, and
    // free() returns a buffer to the cache; both are O(log n). A DeepSeek4
    // gathered graph that packs prompt rows memoizes thousands of q8_1
    // activations per evaluation (LUCE_Q8_MEMO keeps one per quantized
    // matmul), so the original per-operation scan of the whole pool and its
    // cudaFree fallback on a full pool (which serializes the stream) both
    // showed up in the round time. 8192 (upstream 256) bounds the cache.
    static const int MAX_BUFFERS = 8192;

    int device;
    ggml_cuda_scratch_accounting * accounting;
    using FreeValue=std::pair<const size_t,void*>;
    std::multimap<size_t, void *,std::less<size_t>,ggml_cuda_workspace_allocator<FreeValue>> free_buffers;
    size_t pool_size = 0;
    ggml_cuda_workspace_records workspace_records;
    std::shared_ptr<ggml_cuda_eager_pool_budget> eager_budget;
    std::function<void(bool)> eager_guard;
    size_t eager_physical = 0, eager_active = 0, eager_peak = 0, eager_evicted = 0,
           eager_oversized = 0;
    uint64_t arena_generation=1;
    bool replay_capture_authorized=false;
    std::weak_ptr<ggml_cuda_eager_replay_state> replay_owner;
    void retire_replay() {
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
        if(auto owner=replay_owner.lock()) {owner->clear(ggml_cuda_eager_replay_state::Eviction::arena);owner->stats.last_eviction="arena_retired";}
#endif
        ++arena_generation;
    }
    void * arena_ptr = nullptr;
    size_t arena_capacity = 0;
    bool arena_mode = false;
    size_t arena_graphs = 0;
    const ggml_cgraph *arena_graph = nullptr;
    std::unique_ptr<ggml_cuda_two_region_plan> arena_plan;

    void release_arena() {
        if(replay_capture_authorized) throw std::logic_error("replay capture cannot retire arena");
        if (arena_plan && !arena_plan->empty())
            throw std::logic_error("arena retirement has live owners");
        if (arena_ptr) {
            eager_guard(true); // No CPU/GPU reader can outlive physical backing.
            retire_replay();
            ggml_cuda_pool_release_physical(workspace_records, arena_ptr);
            eager_physical -= arena_capacity; pool_size -= arena_capacity;
            if (accounting) accounting->release(arena_capacity);
            arena_ptr = nullptr; arena_capacity = 0;
        }
        arena_plan.reset(); arena_mode = false;
    }
    void ensure_arena_storage() {
        if (arena_ptr) return;
        if(replay_capture_authorized) throw std::logic_error("replay capture cannot materialize arena");
        const size_t bytes = eager_budget->bytes();
        auto record=ggml_cuda_workspace_prepare_record(device,bytes,ggml_cuda_workspace_kind::PoolPhysical);
        if(accounting)accounting->reserve(bytes);
        bool locked_host=false;
        const bool mapped=!record.empty() && record.mapped().ticket->allows_locked_host_mapping() &&
            ggml_cuda_device_is_integrated(device) &&
            ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151;
        const auto status=ggml_cuda_pool_allocate_physical(mapped,locked_host,
            [&]{return ggml_cuda_device_malloc(&arena_ptr,bytes,device);},
            [&]{
#if defined(GGML_USE_HIP) && defined(__linux__)
                return ggml_cuda_host_spill_malloc(&arena_ptr,bytes,device,true,true,"PoolPhysicalArena");
#else
                return false;
#endif
            });
        if(status!=cudaSuccess){if(accounting)accounting->release(bytes);CUDA_CHECK(status);}
        try {
            ggml_cuda_workspace_commit_record(workspace_records,arena_ptr,std::move(record),locked_host);
        } catch (...) {
            // A provider callback may throw even though insertion transfers a
            // preallocated map node. Never leave unaccounted physical backing.
            if (locked_host) {
                CUDA_CHECK(cudaFreeHost(arena_ptr));
                GGML_ASSERT(ggml_cuda_host_spill_take(arena_ptr));
            } else { CUDA_CHECK(cudaFree(arena_ptr)); }
            arena_ptr=nullptr;
            if(accounting)accounting->release(bytes);
            throw;
        }
        ++arena_generation;
        arena_capacity=bytes; eager_physical+=bytes; pool_size+=bytes;
        eager_peak=std::max(eager_peak,eager_physical);
        GGML_LOG_INFO("[cuda-admitted-arena] materialized_backing=%zu cap=%zu graphs=%zu\n",
            arena_capacity,eager_budget->bytes(),arena_graphs);
    }
    void * arena_allocate(size_t request,size_t *actual_size,bool retained) {
        eager_guard(false);
        ggml_cuda_two_region_plan::allocation a{};
        try {
            ensure_arena_storage();
            a=arena_plan->allocate(request,retained
            ? ggml_cuda_two_region_plan::lifetime::retained
            : ggml_cuda_two_region_plan::lifetime::transient); }
        catch (...) {
            const auto st=arena_plan->snapshot();
            GGML_LOG_ERROR("[cuda-admitted-arena] allocation failure request=%zu lifetime=%s T=%zu M=%zu t_bump=%zu m_bump=%zu owners=%zu scope=%d graph=%p\n",
                request,retained?"retained":"transient",st.transient_limit,st.retained_limit,
                st.transient_bump,st.retained_bump,st.owners,int(arena_mode),(const void*)arena_graph);
            if(arena_graph)for(int i=0;i<arena_graph->n_nodes;i++) {
                const auto *n=arena_graph->nodes[i];
                GGML_LOG_ERROR("[cuda-admitted-arena] node=%d name=%s op=%s type=%s ne=[%lld,%lld,%lld,%lld]\n",
                    i,n->name,ggml_op_name(n->op),ggml_type_name(n->type),
                    (long long)n->ne[0],(long long)n->ne[1],(long long)n->ne[2],(long long)n->ne[3]);
            }
            ggml_print_backtrace();
            throw;
        }
        try { if(accounting)accounting->acquire(a.bytes); }
        catch (...) { arena_plan->release(a.offset,a.bytes); throw; }
        *actual_size=a.bytes; eager_active+=a.bytes;
        return static_cast<char *>(arena_ptr)+a.offset;
    }

    explicit ggml_cuda_pool_leg(int device) :
        device(device), accounting(&ggml_cuda_device_scratch[device]),
        free_buffers(ggml_cuda_workspace_allocator<FreeValue>(&ggml_cuda_workspace_devices[device])),
        workspace_records(ggml_cuda_workspace_allocator<ggml_cuda_workspace_record_value>(&ggml_cuda_workspace_devices[device])) {
    }

    ~ggml_cuda_pool_leg() {
        ggml_cuda_set_device(device);
        release_arena();
        for (auto & entry : free_buffers) {
            ggml_cuda_pool_release_physical(workspace_records,entry.second);
            pool_size -= entry.first;
            if(accounting)accounting->release(entry.first);
        }
        free_buffers.clear();
        GGML_ASSERT(pool_size == 0);
    }

    void *alloc(size_t size, size_t *actual_size) override {
        if(arena_mode) return arena_allocate(size,actual_size,false);
        // Direct backend helpers are outside the previous graph's declared
        // envelope. Retire idle backing before the legacy allocator can charge
        // a new block; never inherit its last (possibly tiny) T/M bounds.
        if(arena_ptr) release_arena();
        size_t bounded_lookahead = 0, request_charge = 0;
        if (eager_budget) {
            eager_guard(false);
            // Use the exact checked rounding consumed by graph sizing.
            if (!size)
                throw std::bad_alloc();
            bounded_lookahead = ggml_cuda_pool_cold_bytes(size);
            request_charge = ggml_cuda_workspace_page_charge(bounded_lookahead);
        }
        auto it = free_buffers.lower_bound(size);
        if (eager_budget && it != free_buffers.end() &&
            ggml_cuda_workspace_page_charge(it->first) > request_charge) {
            // An oversized cache hit would invalidate a bound derived from
            // rounded simultaneous requests. Leave it cached until eviction.
            ++eager_oversized;
            it = free_buffers.end();
        }
        if (it != free_buffers.end()) {
            void *ptr = it->second;
            *actual_size = it->first;
            free_buffers.erase(it);
            if (accounting)
                accounting->acquire(*actual_size);
            if (eager_budget)
                eager_active += ggml_cuda_workspace_page_charge(*actual_size);
            return ptr;
        }
        void *ptr;
        size_t look_ahead_size = ggml_cuda_pool_cold_bytes(size);
        if (eager_budget) {
            look_ahead_size = bounded_lookahead;
            const size_t limit = eager_budget->bytes();
            if (request_charge > limit || eager_active > limit - request_charge)
                throw std::bad_alloc(); // Active owners are never candidates.
            if (eager_physical > limit - request_charge) {
                eager_guard(true); // Fence readers before physical cache free.
                while (eager_physical > limit - request_charge && !free_buffers.empty()) {
                    auto victim = std::prev(free_buffers.end());
                    const size_t bytes = victim->first;
                    ggml_cuda_pool_release_physical(workspace_records, victim->second);
                    const size_t charge = ggml_cuda_workspace_page_charge(bytes);
                    eager_physical -= charge;
                    eager_evicted += charge;
                    pool_size -= bytes;
                    if (accounting)
                        accounting->release(bytes);
                    free_buffers.erase(victim);
                }
                GGML_ASSERT(eager_physical <= limit - request_charge);
            }
        }
        ggml_cuda_set_device(device);
        auto record=ggml_cuda_workspace_prepare_record(device,look_ahead_size,ggml_cuda_workspace_kind::PoolPhysical);
        if(accounting)accounting->reserve(look_ahead_size);
        bool locked_host = false;
        const bool admitted_mapping = !record.empty() &&
            record.mapped().ticket->allows_locked_host_mapping() &&
            ggml_cuda_device_is_integrated(device) &&
            ggml_cuda_info().devices[device].cc == GGML_CUDA_CC_OFFSET_AMD + 0x1151;
        const auto status = ggml_cuda_pool_allocate_physical(admitted_mapping, locked_host,
            [&] { return ggml_cuda_device_malloc(&ptr, look_ahead_size, device); },
            [&] {
#if defined(GGML_USE_HIP) && defined(__linux__)
                return ggml_cuda_host_spill_malloc(&ptr, look_ahead_size, device, true, true, "PoolPhysical");
#else
                return false;
#endif
            });
        if (status != cudaSuccess) {
            if (accounting) accounting->release(look_ahead_size);
            CUDA_CHECK(status);
        }
        ggml_cuda_workspace_commit_record(workspace_records, ptr, std::move(record), locked_host);
        *actual_size = look_ahead_size;
        pool_size += look_ahead_size;
        if (eager_budget) {
            eager_physical += request_charge;
            eager_active += request_charge;
            eager_peak = std::max(eager_peak, eager_physical);
        }
        if(accounting)accounting->acquire(look_ahead_size);
        return ptr;
    }

    void free(void * ptr, size_t size) override {
        if(arena_ptr && uintptr_t(ptr)>=uintptr_t(arena_ptr) &&
           uintptr_t(ptr)-uintptr_t(arena_ptr)<arena_capacity) {
            arena_plan->release(uintptr_t(ptr)-uintptr_t(arena_ptr),size);
            GGML_ASSERT(eager_active>=size); eager_active-=size;
            if(accounting)accounting->retire(size);
            return;
        }
        if (eager_budget) {
            const size_t charge = ggml_cuda_workspace_page_charge(size);
            GGML_ASSERT(eager_active >= charge);
            eager_active -= charge;
        }
        if(accounting)accounting->retire(size);
        if ((int) free_buffers.size() < MAX_BUFFERS) {
            try{free_buffers.emplace(size, ptr);return;}
            catch(const std::bad_alloc&){
                // A bounded metadata pool can exhaust. Return this already
                // retired block physically instead of losing its ownership.
            }
        }
        GGML_LOG_DEBUG(GGML_CUDA_NAME " buffer pool full, increase MAX_CUDA_BUFFERS\n");
        ggml_cuda_set_device(device);
        ggml_cuda_pool_release_physical(workspace_records,ptr);
        if(eager_budget)eager_physical-=ggml_cuda_workspace_page_charge(size);
        pool_size -= size;
        if(accounting)accounting->release(size);
    }

    void *alloc_retained(size_t size,size_t *actual_size) {
        return arena_mode ? arena_allocate(size,actual_size,true) : alloc(size,actual_size);
    }
    void end_eager_graph() {
        if(arena_plan && !arena_plan->empty())
            throw std::logic_error("arena graph exit has live owners");
        arena_mode=false; arena_graph=nullptr;
    }
    bool eager_arena_active() const { return arena_mode || arena_ptr; }
    void begin_eager_graph(size_t transient,size_t retained,bool supported) {
        if(!eager_budget) return;
        if(arena_plan && !arena_plan->empty())
            throw std::logic_error("arena graph transition before owner retirement");
        if(!supported) { release_arena(); return; }
        eager_guard(false);
        if(eager_active) throw std::logic_error("arena transition has legacy live owners");
        if(transient>eager_budget->bytes() || retained>eager_budget->bytes()-transient) {
            GGML_LOG_INFO("[cuda-admitted-arena] fallback: union exceeds existing cap T=%zu M=%zu cap=%zu\n",
                transient,retained,eager_budget->bytes());
            release_arena();return;
        }
        if(!arena_plan) {
            eager_guard(true);
            trim(); // Physical legacy cache must not coexist beyond its budget.
            auto provider=eager_budget->provider();
            arena_plan=std::make_unique<ggml_cuda_two_region_plan>(eager_budget->bytes(),provider->metadata_resource());
        }
        arena_plan->begin_graph(transient,retained);
        arena_mode=true;
        ++arena_graphs;
        if(arena_graphs==1 || arena_graphs%128==0)
            GGML_LOG_INFO("[cuda-admitted-arena] graphs=%zu transient=%zu retained=%zu admitted_backing=%zu physical=%zu\n",
                arena_graphs,transient,retained,eager_budget->bytes(),arena_capacity);
    }
    bool local_stream0_only() const override {
        return bool(eager_budget);
    }

    bool is_legacy() const override {
        return true;
    }

    size_t trim() override {
        ggml_cuda_set_device(device);
        size_t freed = arena_capacity;
        release_arena();
        for (auto & entry : free_buffers) {
            ggml_cuda_pool_release_physical(workspace_records,entry.second);
            freed += entry.first;
            if(eager_budget)eager_physical-=ggml_cuda_workspace_page_charge(entry.first);
            pool_size -= entry.first;
            if(accounting)accounting->release(entry.first);
        }
        free_buffers.clear();
        return freed;
    }
};

void * ggml_cuda_pool_alloc_retained(ggml_cuda_pool &pool,size_t bytes,size_t *actual) {
    return pool.is_legacy() ? static_cast<ggml_cuda_pool_leg &>(pool).alloc_retained(bytes,actual)
                            : pool.alloc(bytes,actual);
}
void ggml_cuda_pool_end_eager_graph(ggml_cuda_pool &pool) {
    if(pool.is_legacy())static_cast<ggml_cuda_pool_leg &>(pool).end_eager_graph();
}
void ggml_cuda_pool_begin_eager_graph(ggml_cuda_pool &pool,size_t transient,size_t retained,bool supported) {
    if(pool.is_legacy()) static_cast<ggml_cuda_pool_leg &>(pool).begin_eager_graph(transient,retained,supported);
}
bool ggml_cuda_pool_eager_arena_active(const ggml_cuda_pool &pool) {
    return pool.is_legacy() && static_cast<const ggml_cuda_pool_leg &>(pool).eager_arena_active();
}


// pool with virtual memory
#if defined(GGML_USE_VMM)
struct ggml_cuda_pool_vmm : public ggml_cuda_pool {
    static const size_t CUDA_POOL_VMM_MAX_SIZE = 1ull << 35; // 32 GB

    int device;
    ggml_cuda_scratch_accounting * accounting;
    CUdeviceptr pool_addr = 0;
    size_t pool_used = 0;
    size_t pool_size = 0;
    size_t granularity;
    std::vector<std::unique_ptr<ggml_cuda_workspace_reservation>,ggml_cuda_workspace_allocator<std::unique_ptr<ggml_cuda_workspace_reservation>>> workspace_tickets;
#if defined(GGML_USE_HIP)
    std::vector<std::pair<CUdeviceptr, size_t>,ggml_cuda_workspace_allocator<std::pair<CUdeviceptr,size_t>>> mappings;
#endif

    explicit ggml_cuda_pool_vmm(int device) :
        device(device), accounting(&ggml_cuda_device_scratch[device]),
        granularity(ggml_cuda_info().devices[device].vmm_granularity),
        workspace_tickets(ggml_cuda_workspace_allocator<std::unique_ptr<ggml_cuda_workspace_reservation>>(&ggml_cuda_workspace_devices[device]))
#if defined(GGML_USE_HIP)
        ,mappings(ggml_cuda_workspace_allocator<std::pair<CUdeviceptr,size_t>>(&ggml_cuda_workspace_devices[device]))
#endif
        {
    }

    ~ggml_cuda_pool_vmm() {
        if (pool_addr != 0) {
#if defined(GGML_USE_HIP)
            // Workaround for https://github.com/ROCm/ROCR-Runtime/issues/285
            for (std::pair<CUdeviceptr, size_t> & mapping : mappings) {
                CU_CHECK(cuMemUnmap(mapping.first, mapping.second));
            }
#else
            CU_CHECK(cuMemUnmap(pool_addr, pool_size));
#endif
            CU_CHECK(cuMemAddressFree(pool_addr, CUDA_POOL_VMM_MAX_SIZE));
            if(accounting)accounting->release(pool_size);
            for(auto &ticket:workspace_tickets)ticket->retire_after_physical_free();
            workspace_tickets.clear();
        }
    }

    void * alloc(size_t size, size_t * actual_size) override {
        // round up the allocation size to the alignment to ensure that all allocations are aligned for all data types
        const size_t alignment = 128;
        size = alignment * ((size + alignment - 1) / alignment);

        size_t avail = pool_size - pool_used;

        if (size > avail) {
            // round up to the next multiple of the granularity
            size_t reserve_size = size - avail;
            reserve_size = granularity * ((reserve_size + granularity - 1) / granularity);

            GGML_ASSERT(pool_size + reserve_size <= CUDA_POOL_VMM_MAX_SIZE);

            // Pool extension via cuMem* must run with the device idle. Without
            // this sync, cuMemSetAccess below can fire while previously-queued
            // async kernels (compute, tensor copies) are still in flight on
            // the default stream and return CUDA_ERROR_NOT_READY. The CU_CHECK
            // macro hits GGML_ABORT on that error and the resulting
            // signal/longjmp ends up corrupting the just-mapped region: the
            // mapping is registered but access permissions are never set, so
            // every subsequent read/write to it silently misbehaves. Easiest
            // visible failure: prefix-cache snapshots stored into freshly
            // extended pool memory return zeroed/garbled state on restore.
            // Repro: any workload that queues compute then immediately
            // alloc_ctx_tensors on the same backend.
            CUDA_CHECK(cudaDeviceSynchronize());

            auto workspace_ticket=ggml_cuda_workspace_devices[device].reserve(reserve_size,ggml_cuda_workspace_kind::PoolPhysical);
            if(workspace_ticket)workspace_tickets.reserve(workspace_tickets.size()+1);
            if(accounting)accounting->reserve(reserve_size);
            // allocate more physical memory
            CUmemAllocationProp prop = {};
            prop.type = CU_MEM_ALLOCATION_TYPE_PINNED;
            prop.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            prop.location.id = device;
            CUmemGenericAllocationHandle handle;
            CU_CHECK(cuMemCreate(&handle, reserve_size, &prop, 0));

            // reserve virtual address space (if not already reserved)
            if (pool_addr == 0) {
                CU_CHECK(cuMemAddressReserve(&pool_addr, CUDA_POOL_VMM_MAX_SIZE, 0, 0, 0));
            }

            // map at the end of the pool
            CUdeviceptr start_ptr = (CUdeviceptr)((char *)(pool_addr) + pool_size);
            CU_CHECK(cuMemMap(start_ptr, reserve_size, 0, handle, 0));
#if defined(GGML_USE_HIP)
            mappings.push_back({start_ptr, reserve_size});
#endif

            // the memory allocation handle is no longer needed after mapping
            CU_CHECK(cuMemRelease(handle));

            // set access
            CUmemAccessDesc access = {};
            access.location.type = CU_MEM_LOCATION_TYPE_DEVICE;
            access.location.id = device;
            access.flags = CU_MEM_ACCESS_FLAGS_PROT_READWRITE;
            // The sync above is not enough under concurrency: other threads
            // (snapshot D2H, a second client, the draft backend) can queue
            // async work between it and this remap, and cuMemSetAccess then
            // returns CUDA_ERROR_NOT_READY (observed on WSL2 at >19GB load).
            // NOT_READY is transient: re-sync and retry instead of aborting.
            CUresult set_err = cuMemSetAccess(start_ptr, reserve_size, &access, 1);
            for (int retry = 0; set_err == CUDA_ERROR_NOT_READY && retry < 100; ++retry) {
                CUDA_CHECK(cudaDeviceSynchronize());
                set_err = cuMemSetAccess(start_ptr, reserve_size, &access, 1);
            }
            CU_CHECK(set_err);

            // add to the pool
            pool_size += reserve_size;
            if(workspace_ticket){workspace_ticket->mark_materialized();workspace_tickets.push_back(std::move(workspace_ticket));}

            //printf("cuda pool[%d]: size increased to %llu MB (reserved %llu MB)\n",
            //       device, (unsigned long long) (pool_size/1024/1024),
            //       (unsigned long long) (reserve_size/1024/1024));
        }

        GGML_ASSERT(pool_addr != 0);

        void * ptr = (void *) ((CUdeviceptr)((char *)(pool_addr) + pool_used));
        *actual_size = size;
        pool_used += size;
        if(accounting)accounting->acquire(size);

#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: allocated %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        return ptr;
    }

    void free(void * ptr, size_t size) override {
#ifdef DEBUG_CUDA_MALLOC
        printf("cuda pool[%d]: freed %llu bytes at %llx\n", device, (unsigned long long) size, ptr);
#endif

        pool_used -= size;
        if(accounting)accounting->retire(size);

        // all deallocations must be in reverse order of the allocations
        GGML_ASSERT(ptr == (void *) ((char *)(pool_addr) + pool_used));
    }

    bool is_legacy() const override {
        return false;
    }

    // VMM mappings form a contiguous reusable arena and do not suffer from
    // the fragmented legacy-pool failure this hook addresses.
    size_t trim() override {
        return 0;
    }
};
#endif // defined(GGML_USE_VMM)

std::unique_ptr<ggml_cuda_pool> ggml_backend_cuda_context::new_pool_for_device(int                  device,
                                                                               [[maybe_unused]] int stream_no) {
#if defined(GGML_USE_VMM)
    if (ggml_cuda_info().devices[device].vmm) {
        return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_vmm(device));
    }
#endif // defined(GGML_USE_VMM)
    return std::unique_ptr<ggml_cuda_pool>(new ggml_cuda_pool_leg(device));
}

// destroying a cuBLAS handle while a graph is being captured in a different thread can result in a CUDA error
// this lock is used to ensure that no cuBLAS handle is destroyed while a graph is being captured

static std::mutex ggml_cuda_lock;
static std::condition_variable ggml_cuda_lock_cv;
static std::atomic<int> ggml_cuda_lock_counter;

ggml_backend_cuda_context::~ggml_backend_cuda_context() {
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    if(eager_replay) {
        ggml_cuda_set_device(device);CUDA_CHECK(cudaStreamSynchronize(stream()));
        const auto s=eager_replay->stats.snapshot();
        std::fprintf(stderr,"[cuda-eager-replay-summary] device=%d captures=%llu replays=%llu warmups=%llu evictions=%llu key_misses=%llu fallbacks=%llu scope_eligible=%llu graph_nodes=%llu last_fallback=%s last_eviction=%s",
            device,(unsigned long long)s.captures,(unsigned long long)s.replays,
            (unsigned long long)s.warmups,(unsigned long long)s.evictions,
            (unsigned long long)s.key_misses,(unsigned long long)s.fallbacks,
            (unsigned long long)s.scope_eligible,(unsigned long long)s.graph_nodes,
            s.last_fallback,s.last_eviction);
        std::fprintf(stderr," hip_nodes_last=%llu",(unsigned long long)s.hip_nodes_last);
        std::fprintf(stderr," hip_nodes_max=%llu",(unsigned long long)s.hip_nodes_max);
        std::fprintf(stderr," hip_nodes_current=%llu",(unsigned long long)s.hip_nodes_current);
        std::fprintf(stderr," hip_nodes_peak=%llu",(unsigned long long)s.hip_nodes_peak);
        std::fprintf(stderr," live_execs_current=%llu",(unsigned long long)s.live_execs_current);
        std::fprintf(stderr," live_execs_peak=%llu",(unsigned long long)s.live_execs_peak);
        std::fprintf(stderr," signature_bytes_current=%llu",(unsigned long long)s.signature_bytes_current);
        std::fprintf(stderr," signature_bytes_peak=%llu",(unsigned long long)s.signature_bytes_peak);
        std::fprintf(stderr," signature_capacity_current=%llu",(unsigned long long)s.signature_capacity_current);
        std::fprintf(stderr," signature_capacity_peak=%llu",(unsigned long long)s.signature_capacity_peak);
        std::fprintf(stderr," evicted_signatures_lru=%llu",(unsigned long long)s.evicted_signatures_lru);
        std::fprintf(stderr," evicted_execs_lru=%llu",(unsigned long long)s.evicted_execs_lru);
        std::fprintf(stderr," evicted_signatures_range=%llu",(unsigned long long)s.evicted_signatures_range);
        std::fprintf(stderr," evicted_execs_range=%llu",(unsigned long long)s.evicted_execs_range);
        std::fprintf(stderr," evicted_signatures_arena=%llu",(unsigned long long)s.evicted_signatures_arena);
        std::fprintf(stderr," evicted_execs_arena=%llu",(unsigned long long)s.evicted_execs_arena);
        std::fprintf(stderr," evicted_signatures_provider=%llu",(unsigned long long)s.evicted_signatures_provider);
        std::fprintf(stderr," evicted_execs_provider=%llu",(unsigned long long)s.evicted_execs_provider);
        std::fprintf(stderr," evicted_signatures_other=%llu",(unsigned long long)s.evicted_signatures_other);
        std::fprintf(stderr," evicted_execs_other=%llu",(unsigned long long)s.evicted_execs_other);
        std::fputc('\n',stderr);
        std::atomic_store(&eager_replay,std::shared_ptr<ggml_cuda_eager_replay_state>{});
    }
#endif
    std::unique_lock<std::mutex> lock(ggml_cuda_lock);
    ggml_cuda_lock_cv.wait(lock, []{ return ggml_cuda_lock_counter.load(std::memory_order_relaxed) == 0; });

    // Memo entries own allocations from pools that are destroyed before the
    // memo vector by member destruction order. Release them while the pools
    // are still alive, preserving the LIFO discipline required by VMM pools.
    while (!luce_q8_memo.empty()) {
        luce_q8_memo.pop_back();
    }
    if (ds4_hc_barrier != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ds4_hc_barrier));
        ds4_hc_barrier = nullptr;
    }
    if (ds4_hc_split_scratch != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaFree(ds4_hc_split_scratch));
        ds4_hc_split_scratch = nullptr;
    }

#if defined(GGML_HIP_DS4V_VISION)
    if (vision_bias_workspace) {
        ggml_cuda_set_device(device);
        // The latest event follows every use of the shared workspace.
        if (vision_bias_launches || vision_av_launches) CUDA_CHECK(cudaEventSynchronize(vision_bias_event));
        CUDA_CHECK(cudaFree(vision_bias_workspace));
        CUDA_CHECK(cudaEventDestroy(vision_bias_event));
    }
    if (vision_bias_handle) CUBLAS_CHECK(hipblasLtDestroy(vision_bias_handle));
    if (f16_lt_handle) CUBLAS_CHECK(hipblasLtDestroy(f16_lt_handle));
#endif
    if (copy_event != nullptr) {
        CUDA_CHECK(cudaEventDestroy(copy_event));
        copy_event = nullptr;
    }
    if (side_copy_stream != nullptr) {
        ggml_cuda_set_device(device);
        CUDA_CHECK(cudaStreamSynchronize(side_copy_stream));
        CUDA_CHECK(cudaStreamDestroy(side_copy_stream));
        CUDA_CHECK(cudaEventDestroy(side_copy_ready));
        CUDA_CHECK(cudaEventDestroy(side_copy_done));
        side_copy_stream = nullptr;
    }
    for (int i = 0; i < GGML_CUDA_MAX_DEVICES; ++i) {
        for (int j = 0; j < GGML_CUDA_MAX_STREAMS; ++j) {
            if (streams[i][j] != nullptr) {
                CUDA_CHECK(cudaStreamDestroy(streams[i][j]));
            }
        }
        if (cublas_handles[i] != nullptr) {
            CUBLAS_CHECK(cublasDestroy(cublas_handles[i]));
        }
    }
}


// cuda buffer

struct ggml_backend_cuda_buffer_context {
    int device;
    void * dev_ptr = nullptr;
    void * external_owner = nullptr;
    void (*external_release)(void *) = nullptr;
    std::unique_ptr<ggml_cuda_workspace_reservation> workspace_ticket;
    bool is_managed = false; // dflash: dev_ptr is unified/managed (CPU-addressable)
    std::string name;

    ggml_backend_cuda_buffer_context(int device, void * dev_ptr) :
        device(device), dev_ptr(dev_ptr),
        name(GGML_CUDA_NAME + std::to_string(device)) {
    }

    ~ggml_backend_cuda_buffer_context() {
        if (external_release) {
            external_release(external_owner);
        } else if (ggml_cuda_host_spill_take(dev_ptr)) {
            CUDA_CHECK(cudaFreeHost(dev_ptr));
        } else {
            CUDA_CHECK(cudaFree(dev_ptr));
        }
        if(workspace_ticket && dev_ptr)workspace_ticket->retire_after_physical_free();
    }
};

static void ggml_backend_cuda_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    delete ctx;
}

static bool ggml_backend_buffer_is_cuda(ggml_backend_buffer_t buffer) {
    return buffer->iface.free_buffer == ggml_backend_cuda_buffer_free_buffer;
}

static void * ggml_backend_cuda_buffer_get_base(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;
    return ctx->dev_ptr;
}

// dflash: query whether a buffer is unified/managed (CPU-addressable) so loaders can
// stream weights straight into it with explicit reads instead of a host->device copy.
extern "C" bool ggml_backend_cuda_buffer_is_managed(ggml_backend_buffer_t buffer) {
    if (buffer == nullptr || !ggml_backend_buffer_is_cuda(buffer)) {
        return false;
    }
    return ((ggml_backend_cuda_buffer_context *) buffer->context)->is_managed;
}

static enum ggml_status ggml_backend_cuda_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    if (tensor->view_src != NULL) {
        assert(tensor->view_src->buffer->buft == buffer->buft);
        return GGML_STATUS_SUCCESS;
    }

    if (ggml_is_quantized(tensor->type) && tensor->view_src == nullptr && ggml_backend_buffer_get_usage(buffer) != GGML_BACKEND_BUFFER_USAGE_COMPUTE) {
        // initialize padding to 0 to avoid possible NaN values
        const size_t original_size = ggml_nbytes(tensor);
        const size_t padded_size = ggml_backend_buft_get_alloc_size(buffer->buft, tensor);

        if (padded_size > original_size) {
            ggml_cuda_set_device(ctx->device);
            CUDA_CHECK(cudaMemset((char *)tensor->data + original_size, 0, padded_size - original_size));
        }
    }
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_buffer_memset_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, uint8_t value, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync((char *) tensor->data + offset, value, size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

// Large host<->device copies go through a pinned staging buffer of this thread
// instead of letting the runtime pin the caller's pages (on ROCm a pageable
// transfer registers them as userptr memory, which the kernel must keep
// restoring while the page cache churns, e.g. when the source is a mapped
// model file). Small copies keep the direct path.
static constexpr size_t GGML_CUDA_STAGED_COPY_MIN = (size_t) 1 << 20;
static constexpr size_t GGML_CUDA_STAGED_COPY_CHUNK = (size_t) 16 << 20;

// Released when the thread exits: short-lived worker threads (std::async
// owner evaluations) would otherwise leak 32 MiB of pinned memory each.
static std::atomic<size_t> ggml_cuda_staging_live[GGML_CUDA_MAX_DEVICES]{};
struct ggml_cuda_copy_staging_buffers {
    char * buf[2] = {nullptr, nullptr};
    std::unique_ptr<ggml_cuda_workspace_reservation> tickets[2];
    int devices[2]={0,0};
    void clear() {
        for(int i=0;i<2;++i)if(buf[i]) {
            CUDA_CHECK(cudaFreeHost(buf[i]));buf[i]=nullptr;
            ggml_cuda_staging_live[devices[i]].fetch_sub(GGML_CUDA_STAGED_COPY_CHUNK);
            if(tickets[i]){tickets[i]->retire_after_physical_free();tickets[i].reset();}
        }
    }
    ~ggml_cuda_copy_staging_buffers() {clear();}
};

static thread_local ggml_cuda_copy_staging_buffers ggml_cuda_thread_staging;

// Null when pinned memory is off (GGML_CUDA_NO_PINNED) or cannot be had:
// the caller then copies directly from pageable memory.
static char * ggml_cuda_copy_staging(int slot) {
    static const bool no_pinned = getenv("GGML_CUDA_NO_PINNED") != nullptr;
    if (no_pinned) return nullptr;
    auto &staging=ggml_cuda_thread_staging;
    if (!staging.buf[slot]) {
        int device=0;CUDA_CHECK(cudaGetDevice(&device));
        auto ticket=ggml_cuda_workspace_devices[device].reserve(GGML_CUDA_STAGED_COPY_CHUNK,ggml_cuda_workspace_kind::HostPhysical);
        void * ptr = nullptr;
        if (cudaMallocHost(&ptr, GGML_CUDA_STAGED_COPY_CHUNK) != cudaSuccess) {
            (void) cudaGetLastError();
            return nullptr;
        }
        if(ticket)ticket->mark_materialized_device(false);
        staging.tickets[slot]=std::move(ticket);
        staging.devices[slot]=device;
        ggml_cuda_staging_live[device].fetch_add(GGML_CUDA_STAGED_COPY_CHUNK);
        staging.buf[slot] = (char *) ptr;
    }
    return staging.buf[slot];
}

static void ggml_cuda_staged_h2d(char * dst, const char * src, size_t size) {
    // Two buffers: fill one while the other uploads.
    cudaEvent_t done[2] = {nullptr, nullptr};
    for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
    for (size_t at = 0, k = 0; at < size; at += GGML_CUDA_STAGED_COPY_CHUNK, ++k) {
        const int slot = (int) (k & 1);
        const size_t n = std::min(GGML_CUDA_STAGED_COPY_CHUNK, size - at);
        char * staging = ggml_cuda_copy_staging(slot);
        if (k >= 2) CUDA_CHECK(cudaEventSynchronize(done[slot]));
        memcpy(staging, src + at, n);
        CUDA_CHECK(cudaMemcpyAsync(dst + at, staging, n, cudaMemcpyHostToDevice, cudaStreamPerThread));
        CUDA_CHECK(cudaEventRecord(done[slot], cudaStreamPerThread));
    }
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    for (int i = 0; i < 2; ++i) CUDA_CHECK(cudaEventDestroy(done[i]));
}

static void ggml_cuda_staged_d2h(char * dst, const char * src, size_t size) {
    char * staging = ggml_cuda_copy_staging(0);
    for (size_t at = 0; at < size; at += GGML_CUDA_STAGED_COPY_CHUNK) {
        const size_t n = std::min(GGML_CUDA_STAGED_COPY_CHUNK, size - at);
        CUDA_CHECK(cudaMemcpyAsync(staging, src + at, n, cudaMemcpyDeviceToHost, cudaStreamPerThread));
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        memcpy(dst + at, staging, n);
    }
}

static void ggml_backend_cuda_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (ctx->is_managed) {
        // Unified/managed memory is CPU-addressable: copy weights straight in with a
        // host memcpy, skipping the pageable host->device staged copy + per-tensor
        // synchronize that dominate large-model load on shared-memory (integrated)
        // GPUs. GPU visibility is established by the backend synchronize before the
        // first graph compute.
        char * dst = (char *) tensor->data + offset;
        const char * src = (const char *) data;
        const size_t par_threshold = (size_t) 16 * 1024 * 1024;
        unsigned nth = std::thread::hardware_concurrency();
        if (nth == 0) nth = 4;
        if (nth > 16) nth = 16;
        if (size >= par_threshold && nth > 1) {
            // Split large copies across threads so cold-cache page-ins and the
            // RAM->RAM copy run in parallel (disjoint byte ranges, no sharing).
            std::vector<std::thread> workers;
            workers.reserve(nth);
            const size_t chunk = (size + nth - 1) / nth;
            for (unsigned t = 0; t < nth; t++) {
                const size_t s0 = (size_t) t * chunk;
                if (s0 >= size) break;
                const size_t n = (chunk < size - s0) ? chunk : (size - s0);
                workers.emplace_back([dst, src, s0, n]() {
                    memcpy(dst + s0, src + s0, n);
                });
            }
            for (auto & w : workers) {
                w.join();
            }
        } else {
            memcpy(dst, src, size);
        }
        return;
    }
    if (size >= GGML_CUDA_STAGED_COPY_MIN && ggml_cuda_copy_staging(0) && ggml_cuda_copy_staging(1)) {
        ggml_cuda_staged_h2d((char *) tensor->data + offset, (const char *) data, size);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    if (size >= GGML_CUDA_STAGED_COPY_MIN && !ctx->is_managed && ggml_cuda_copy_staging(0)) {
        ggml_cuda_staged_d2h((char *) data, (const char *) tensor->data + offset, size);
        return;
    }
    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_set_tensor_2d(ggml_backend_buffer_t buffer, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *) buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static void ggml_backend_cuda_buffer_get_tensor_2d(ggml_backend_buffer_t buffer, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static bool ggml_backend_cuda_buffer_cpy_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * src, ggml_tensor * dst) {
    if (ggml_backend_buffer_is_cuda(src->buffer)) {
        ggml_backend_cuda_buffer_context * src_ctx = (ggml_backend_cuda_buffer_context *)src->buffer->context;
        ggml_backend_cuda_buffer_context * dst_ctx = (ggml_backend_cuda_buffer_context *)dst->buffer->context;
        // The per-thread stream is the current device's. On ROCm a peer copy queued on another device's stream
        // completes without writing (an R9700 to a Strix Halo iGPU), so queue it on the source's, as
        // ggml_backend_cuda_cpy_tensor_async does.
        ggml_cuda_set_device(src_ctx->device);
        if (src_ctx->device == dst_ctx->device) {
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(src), cudaMemcpyDeviceToDevice, cudaStreamPerThread));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, dst_ctx->device, src->data, src_ctx->device, ggml_nbytes(src), cudaStreamPerThread));
#endif
        }
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
        return true;
    }
    return false;

    GGML_UNUSED(buffer);
}

static void ggml_backend_cuda_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    ggml_backend_cuda_buffer_context * ctx = (ggml_backend_cuda_buffer_context *)buffer->context;

    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemsetAsync(ctx->dev_ptr, value, buffer->size, cudaStreamPerThread));
    CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
}

static const ggml_backend_buffer_i ggml_backend_cuda_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_buffer_init_tensor,
    /* .memset_tensor   = */ ggml_backend_cuda_buffer_memset_tensor,
    /* .set_tensor      = */ ggml_backend_cuda_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_buffer_get_tensor,
    /* .set_tensor_2d   = */ ggml_backend_cuda_buffer_set_tensor_2d,
    /* .get_tensor_2d   = */ ggml_backend_cuda_buffer_get_tensor_2d,
    /* .cpy_tensor      = */ ggml_backend_cuda_buffer_cpy_tensor,
    /* .clear           = */ ggml_backend_cuda_buffer_clear,
    /* .reset           = */ NULL,
};

extern "C" ggml_backend_buffer_t ggml_backend_cuda_buffer_from_device_ptr(
        int device, void * ptr, size_t bytes, void * owner, void (*release)(void *)) {
    if (!ptr || !bytes || !owner || !release || device < 0 ||
            device >= ggml_backend_cuda_get_device_count() || uintptr_t(ptr) % 128 != 0) {
        return nullptr;
    }
    auto * ctx = new ggml_backend_cuda_buffer_context(device, ptr);
    auto * buffer = ggml_backend_buffer_init(ggml_backend_cuda_buffer_type(device),
            ggml_backend_cuda_buffer_interface, ctx, bytes);
    if (!buffer) {
        // Failure transfers neither VA nor owner.
        ctx->dev_ptr = nullptr;
        delete ctx;
        return nullptr;
    }
    ctx->external_owner = owner;
    ctx->external_release = release;
    return buffer;
}

// cuda buffer type
struct ggml_backend_cuda_buffer_type_context {
    int device;
    std::string name;
};

static const char * ggml_backend_cuda_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_buffer_type_context * ctx = (ggml_backend_cuda_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto *buft_ctx=static_cast<ggml_backend_cuda_buffer_type_context *>(buft->context);
    ggml_cuda_set_device(buft_ctx->device);
    std::unique_ptr<ggml_backend_cuda_buffer_context> ctx;
    try {
        auto ticket=ggml_cuda_workspace_devices[buft_ctx->device].reserve(
            ggml_cuda_workspace_page_charge(size),ggml_cuda_workspace_kind::GraphBuffer);
        ctx.reset(new ggml_backend_cuda_buffer_context(buft_ctx->device,nullptr));
        ctx->workspace_ticket=std::move(ticket);
    }catch(const std::bad_alloc&){return nullptr;}
    void *ptr=nullptr;bool managed=false;
    cudaError_t err=ggml_cuda_device_malloc(&ptr,size,buft_ctx->device,&managed,
        ctx->workspace_ticket && ctx->workspace_ticket->allows_locked_host_mapping() &&
        ggml_cuda_device_is_integrated(buft_ctx->device));
    if(err!=cudaSuccess) {
        (void)cudaGetLastError();
        GGML_LOG_ERROR("%s: allocating %.2f MiB on device %d: cudaMalloc failed: %s\n",__func__,size/1024.0/1024.0,buft_ctx->device,cudaGetErrorString(err));
        return nullptr;
    }
    ctx->dev_ptr=ptr;ctx->is_managed=managed;
    if(ctx->workspace_ticket)ctx->workspace_ticket->mark_materialized_device(!ctx->is_managed);
    auto *buffer=ggml_backend_buffer_init(buft,ggml_backend_cuda_buffer_interface,ctx.get(),size);
    if(buffer)ctx.release();
    return buffer;
}

static size_t ggml_backend_cuda_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    size_t size = ggml_nbytes(tensor);
    int64_t ne0 = tensor->ne[0];

    if (ggml_is_quantized(tensor->type)) {
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            GGML_ASSERT(tensor->nb[0] == ggml_element_size(tensor));
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return size;

    GGML_UNUSED(buft);
}

// Explicit weight-loading experiment: let the generic context allocator
// split large constants so native allocations can coexist with host spill.
// Outside an active spill policy the ordinary unlimited buffer type remains.
static size_t ggml_backend_cuda_buffer_type_get_max_size(ggml_backend_buffer_type_t buft) {
    const char * value = std::getenv("GGML_CUDA_SPILL_BUFFER_MB");
    if (!value || !*value) return SIZE_MAX;
    const auto * ctx = static_cast<const ggml_backend_cuda_buffer_type_context *>(buft->context);
    {
        std::lock_guard<std::mutex> lock(g_host_spill_mutex);
        if (g_host_spill[ctx->device].carve_reserve == 0) return SIZE_MAX;
    }
    char * end = nullptr;
    const unsigned long long mb = std::strtoull(value, &end, 10);
    GGML_ASSERT(end != value && *end == '\0' && value[0] != '-' && mb <= (SIZE_MAX >> 20));
    return mb ? (size_t)mb << 20 : SIZE_MAX;
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_buffer_type_get_alignment,
    /* .get_max_size     = */ ggml_backend_cuda_buffer_type_get_max_size,
    /* .get_alloc_size   = */ ggml_backend_cuda_buffer_type_get_alloc_size,
    /* .is_host          = */ NULL,
};

ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    if (device >= ggml_backend_cuda_get_device_count()) {
        return nullptr;
    }

    static ggml_backend_buffer_type ggml_backend_cuda_buffer_types[GGML_CUDA_MAX_DEVICES];

    static bool ggml_backend_cuda_buffer_type_initialized = false;

    if (!ggml_backend_cuda_buffer_type_initialized) {
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); i++) {
            ggml_backend_cuda_buffer_types[i] = {
                /* .iface    = */ ggml_backend_cuda_buffer_type_interface,
                /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), i),
                /* .context  = */ new ggml_backend_cuda_buffer_type_context{i, GGML_CUDA_NAME + std::to_string(i)},
            };
        }
        ggml_backend_cuda_buffer_type_initialized = true;
    }

    return &ggml_backend_cuda_buffer_types[device];
}

// cuda split buffer

static int64_t get_row_rounding(const std::array<float, GGML_CUDA_MAX_DEVICES> & tensor_split) {
    int64_t row_rounding = 0;
    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        if (tensor_split[id] >= (id + 1 < ggml_backend_cuda_get_device_count() ? tensor_split[id + 1] : 1.0f)) {
            continue;
        }

        const int cc = ggml_cuda_info().devices[id].cc;
        row_rounding = std::max(row_rounding, (int64_t)get_mmq_y_host(cc));
    }
    return row_rounding;
}

static void get_row_split(int64_t * row_low, int64_t * row_high, const ggml_tensor * tensor, const std::array<float, GGML_CUDA_MAX_DEVICES> & tensor_split, int id) {
    const int64_t nrows = ggml_nrows(tensor);
    const int64_t rounding = get_row_rounding(tensor_split);

    *row_low = id == 0 ? 0 : nrows*tensor_split[id];
    *row_low -= *row_low % rounding;

    if (id == ggml_backend_cuda_get_device_count() - 1) {
        *row_high = nrows;
    } else {
        *row_high = nrows*tensor_split[id + 1];
        *row_high -= *row_high % rounding;
    }
}

static size_t ggml_nbytes_split(const struct ggml_tensor * tensor, int nrows_split) {
    static_assert(GGML_MAX_DIMS == 4, "GGML_MAX_DIMS is not 4 - update this function");

    return nrows_split*ggml_row_size(tensor->type, tensor->ne[0]);
}

struct ggml_backend_cuda_split_buffer_type_context {
    int main_device;
    std::array<float, GGML_CUDA_MAX_DEVICES> tensor_split;
    std::string name;
};

struct ggml_backend_cuda_split_buffer_context {
    ~ggml_backend_cuda_split_buffer_context() {
        for (ggml_tensor_extra_gpu * extra : tensor_extras) {
            for (int id = 0; id < GGML_CUDA_MAX_DEVICES; ++id) {
                for (int64_t is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
                    if (extra->events[id][is] != nullptr) {
                        CUDA_CHECK(cudaEventDestroy(extra->events[id][is]));
                    }
                }
                if (extra->data_device[id] != nullptr) {
                    CUDA_CHECK(cudaFree(extra->data_device[id]));
                }
            }
            delete extra;
        }
    }

    std::vector<ggml_tensor_extra_gpu *> tensor_extras;
};


static void ggml_backend_cuda_split_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    ggml_backend_cuda_split_buffer_context * ctx = (ggml_backend_cuda_split_buffer_context *)buffer->context;
    delete ctx;
}

static void * ggml_backend_cuda_split_buffer_get_base(ggml_backend_buffer_t buffer) {
    // the pointers are stored in the tensor extras, this is just a dummy address and never dereferenced
    return (void *)0x1000;

    GGML_UNUSED(buffer);
}

static enum ggml_status ggml_backend_cuda_split_buffer_init_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor) {
    GGML_ASSERT(tensor->view_src == nullptr); // views of split tensors are not supported
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    ggml_backend_cuda_split_buffer_context * ctx = (ggml_backend_cuda_split_buffer_context *)buffer->context;
    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];

    ggml_tensor_extra_gpu * extra = new ggml_tensor_extra_gpu{};
    ctx->tensor_extras.push_back(extra);

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        // FIXME: do not crash if cudaMalloc fails
        // currently, init_tensor cannot fail, it needs to be fixed in ggml-backend first
        ggml_cuda_set_device(id);
        char * buf;
        if(ggml_cuda_workspace_devices[id].attached())
            throw std::runtime_error("mandatory workspace rejects unqualified split tensor allocations");
        CUDA_CHECK(ggml_cuda_device_malloc((void**)&buf, size, id));

        // set padding to 0 to avoid possible NaN values
        if (size > original_size) {
            CUDA_CHECK(cudaMemset(buf + original_size, 0, size - original_size));
        }

        extra->data_device[id] = buf;

        for (int64_t is = 0; is < GGML_CUDA_MAX_STREAMS; ++is) {
            CUDA_CHECK(cudaEventCreateWithFlags(&extra->events[id][is], cudaEventDisableTiming));
        }
    }
    tensor->extra = extra;
    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_split_buffer_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        const char * buf_host = (const char *)data + offset_split;
        CUDA_CHECK(cudaMemcpyAsync(extra->data_device[id], buf_host, original_size, cudaMemcpyHostToDevice, cudaStreamPerThread));
    }

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
}

static void ggml_backend_cuda_split_buffer_get_tensor(ggml_backend_buffer_t buffer, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    // split tensors must always be set in their entirety at once
    GGML_ASSERT(offset == 0);
    GGML_ASSERT(size == ggml_nbytes(tensor));
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *)buffer->buft->context;

    const int64_t ne0 = tensor->ne[0];
    const size_t nb1 = tensor->nb[1];
    ggml_tensor_extra_gpu * extra = (ggml_tensor_extra_gpu *)tensor->extra;

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, buft_ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        const size_t offset_split = row_low*nb1;
        size_t size = ggml_nbytes_split(tensor, nrows_split);
        const size_t original_size = size;

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }

        char * buf_host = (char *)data + offset_split;
        CUDA_CHECK(cudaMemcpyAsync(buf_host, extra->data_device[id], original_size, cudaMemcpyDeviceToHost, cudaStreamPerThread));
    }

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        CUDA_CHECK(cudaStreamSynchronize(cudaStreamPerThread));
    }
}

static void ggml_backend_cuda_split_buffer_clear(ggml_backend_buffer_t buffer, uint8_t value) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(value);
}

static const ggml_backend_buffer_i ggml_backend_cuda_split_buffer_interface = {
    /* .free_buffer     = */ ggml_backend_cuda_split_buffer_free_buffer,
    /* .get_base        = */ ggml_backend_cuda_split_buffer_get_base,
    /* .init_tensor     = */ ggml_backend_cuda_split_buffer_init_tensor,
    /* .memset_tensor   = */ NULL,
    /* .set_tensor      = */ ggml_backend_cuda_split_buffer_set_tensor,
    /* .get_tensor      = */ ggml_backend_cuda_split_buffer_get_tensor,
    /* .set_tensor_2d   = */ NULL,
    /* .get_tensor_2d   = */ NULL,
    /* .cpy_tensor      = */ NULL,
    /* .clear           = */ ggml_backend_cuda_split_buffer_clear,
    /* .reset           = */ NULL,
};

// cuda split buffer type

static const char * ggml_backend_cuda_split_buffer_type_get_name(ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_split_buffer_type_context * ctx = (ggml_backend_cuda_split_buffer_type_context *)buft->context;

    return ctx->name.c_str();
}

static bool ggml_backend_buft_is_cuda_split(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_split_buffer_type_get_name;
}

static ggml_backend_buffer_t ggml_backend_cuda_split_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    // since we don't know the exact split after rounding, we cannot allocate the device buffers at this point
    // instead, we allocate them for each tensor separately in init_tensor
    // however, the size still represents the maximum cumulative size of all the device buffers after the tensors are allocated,
    // as returned by get_alloc_size. this limit is enforced during tensor allocation by ggml-alloc, so it must be correct.
    ggml_backend_cuda_split_buffer_context * ctx = new ggml_backend_cuda_split_buffer_context();

    return ggml_backend_buffer_init(buft, ggml_backend_cuda_split_buffer_interface, ctx, size);
}

static size_t ggml_backend_cuda_split_buffer_type_get_alignment(ggml_backend_buffer_type_t buft) {
    return 128;

    GGML_UNUSED(buft);
}

static size_t ggml_backend_cuda_split_buffer_type_get_alloc_size(ggml_backend_buffer_type_t buft, const ggml_tensor * tensor) {
    ggml_backend_cuda_split_buffer_type_context * ctx = (ggml_backend_cuda_split_buffer_type_context *)buft->context;
    GGML_ASSERT(ggml_is_contiguous(tensor) && "split buffers only supported for contiguous tensors");

    size_t total_size = 0;

    const int64_t ne0 = tensor->ne[0];

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        int64_t row_low, row_high;
        get_row_split(&row_low, &row_high, tensor, ctx->tensor_split, id);

        int64_t nrows_split = row_high - row_low;
        if (nrows_split == 0) {
            continue;
        }

        total_size += ggml_nbytes_split(tensor, nrows_split);

        // pad last row to a multiple of 512 elements to avoid out-of-bounds memory accesses
        if (ne0 % MATRIX_ROW_PADDING != 0) {
            total_size += ggml_row_size(tensor->type, MATRIX_ROW_PADDING - ne0 % MATRIX_ROW_PADDING);
        }
    }

    return total_size;
}

static bool ggml_backend_cuda_split_buffer_type_is_host(ggml_backend_buffer_type_t buft) {
    return false;

    GGML_UNUSED(buft);
}

static const ggml_backend_buffer_type_i ggml_backend_cuda_split_buffer_type_interface = {
    /* .get_name         = */ ggml_backend_cuda_split_buffer_type_get_name,
    /* .alloc_buffer     = */ ggml_backend_cuda_split_buffer_type_alloc_buffer,
    /* .get_alignment    = */ ggml_backend_cuda_split_buffer_type_get_alignment,
    /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
    /* .get_alloc_size   = */ ggml_backend_cuda_split_buffer_type_get_alloc_size,
    /* .is_host          = */ ggml_backend_cuda_split_buffer_type_is_host,
};

#ifdef GGML_USE_NCCL
struct ggml_backend_cuda_comm_context {
    std::vector<ggml_backend_t> backends;
    std::vector<ncclComm_t> comms;

    ~ggml_backend_cuda_comm_context() {
        for (ncclComm_t comm : comms) {
            NCCL_CHECK(ncclCommDestroy(comm));
        }
    }
};
#endif // GGML_USE_NCCL

static void ggml_backend_cuda_comm_free(void * comm_ctx_v) {
#ifdef GGML_USE_NCCL
    if (comm_ctx_v == nullptr) {
        return;
    }
    ggml_backend_cuda_comm_context * comm_ctx = (ggml_backend_cuda_comm_context *) comm_ctx_v;
    delete comm_ctx;
#else
    GGML_UNUSED(comm_ctx_v);
#endif // GGML_USE_NCCL
}

static void * ggml_backend_cuda_comm_init(ggml_backend_t * backends, size_t n_backends) {
#ifdef GGML_USE_NCCL
    if (n_backends == 0 || n_backends > GGML_CUDA_MAX_DEVICES) {
        return nullptr;
    }

    std::array<bool, GGML_CUDA_MAX_DEVICES> seen_devices = {};
    for (size_t i = 0; i < n_backends; i++) {
        if (!ggml_backend_is_cuda(backends[i])) {
            return nullptr;
        }
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backends[i]->context;
        if (cuda_ctx->device < 0 || cuda_ctx->device >= GGML_CUDA_MAX_DEVICES ||
            seen_devices[cuda_ctx->device]) {
            return nullptr;
        }
        seen_devices[cuda_ctx->device] = true;
    }

    ggml_backend_cuda_comm_context * ret = new ggml_backend_cuda_comm_context;
    std::vector<int> dev_ids;
    ret->backends.reserve(n_backends);
    dev_ids.reserve(n_backends);
    for (size_t i = 0; i < n_backends; i++) {
        ret->backends.push_back(backends[i]);
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backends[i]->context;
        dev_ids.push_back(cuda_ctx->device);
    }

    ret->comms.resize(n_backends);
    NCCL_CHECK(ncclCommInitAll(ret->comms.data(), n_backends, dev_ids.data()));
    return ret;
#else
    // If NCCL is installed it is used by default for optimal performance.
    // However, NVIDIA does not distribute NCCL with CUDA so users may be unwittingly missing this package.
    // RCCL is disabled by default, users are explicitly opting in.
    // Therefore print no warning for RCCL.
#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    static bool warning_printed = false;
    if (!warning_printed) {
        GGML_LOG_WARN("%s: NVIDIA Collective Communications Library (NCCL) is unavailable, multi GPU performance will be suboptimal\n", __func__);
        warning_printed = true;
    }
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    GGML_UNUSED_VARS(backends, n_backends);
    return nullptr;
#endif // GGML_USE_NCCL
}

static bool ggml_backend_cuda_comm_allreduce_tensor(void * comm_ctx_v, struct ggml_tensor ** tensors) {
#ifdef GGML_USE_NCCL
    const int64_t ne = ggml_nelements(tensors[0]);
    // FIXME the input of llm_graph_context::build_in_out_ids can produce a tensor with 0 elements if n_outputs == 0
    // This then causes a crash in this function
    if (ne == 0) {
        return true;
    }

    GGML_ASSERT(comm_ctx_v != nullptr);
    ggml_backend_cuda_comm_context * comm_ctx = (ggml_backend_cuda_comm_context *) comm_ctx_v;
    const size_t n_backends = comm_ctx->backends.size();

    for (size_t i = 0; i < n_backends; ++i) {
        GGML_ASSERT(tensors[i] != nullptr);
        GGML_ASSERT(ggml_nelements(tensors[i]) == ne);
        GGML_ASSERT(ggml_is_contiguously_allocated(tensors[i]));
    }

    // For small tensors, simply reduce them as FP32.
    // The following heuristic for how "small" a tensor should be is based on RTX 4090s connected via 16x PCIe 4.0.
    if ((n_backends <= 2 && ne < 32768) || (n_backends == 3 && ne < 131072) || (n_backends >= 4 && ne < 262144)) {
        for (size_t i = 0; i < n_backends; ++i) {
            if ((tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) == 0) {
                ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
                ggml_cuda_set_device(cuda_ctx->device);
                CUDA_CHECK(cudaMemsetAsync(tensors[i]->data, 0, ggml_nbytes(tensors[i]), cuda_ctx->stream()));
            }
        }
        NCCL_CHECK(ncclGroupStart());
        for (size_t i = 0; i < n_backends; ++i) {
            ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
            NCCL_CHECK(ncclAllReduce(tensors[i]->data, tensors[i]->data, ne, ncclFloat, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
        }
        NCCL_CHECK(ncclGroupEnd());

        return true;
    }

    // For large tensors it's faster to compress them to BF16 for the reduction:
    to_bf16_cuda_t to_bf16 = ggml_get_to_bf16_cuda(GGML_TYPE_F32);
    to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);

    ggml_cuda_pool_alloc<nv_bfloat16> tmp[GGML_CUDA_MAX_DEVICES];
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        tmp[i].pool = &cuda_ctx->pool();
        tmp[i].alloc(ne);

        ggml_cuda_set_device(cuda_ctx->device);
        if (tensors[i]->flags & GGML_TENSOR_FLAG_COMPUTE) {
            to_bf16(tensors[i]->data, tmp[i].get(), ne, cuda_ctx->stream());
        } else {
            CUDA_CHECK(cudaMemsetAsync(tmp[i].get(), 0, ne * sizeof(nv_bfloat16), cuda_ctx->stream()));
        }
        CUDA_CHECK(cudaGetLastError());
    }

    NCCL_CHECK(ncclGroupStart());
    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;
        NCCL_CHECK(ncclAllReduce(tmp[i].get(), tmp[i].get(), ne, ncclBfloat16, ncclSum, comm_ctx->comms[i], cuda_ctx->stream()));
    }
    NCCL_CHECK(ncclGroupEnd());

    for (size_t i = 0; i < n_backends; ++i) {
        ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) comm_ctx->backends[i]->context;

        ggml_cuda_set_device(cuda_ctx->device);
        to_fp32(tmp[i].get(), (float *) tensors[i]->data, ne, cuda_ctx->stream());
        CUDA_CHECK(cudaGetLastError());
    }

    return true;
#else
    GGML_UNUSED_VARS(comm_ctx_v, tensors);
    return false;
#endif // GGML_USE_NCCL
}

bool ggml_backend_cuda_allreduce_tensor(
        ggml_backend_t * backends,
        struct ggml_tensor ** tensors,
        size_t n_backends) {
    void * comm_ctx = ggml_backend_cuda_comm_init(backends, n_backends);
    if (comm_ctx == nullptr) {
        return false;
    }

    const bool result = ggml_backend_cuda_comm_allreduce_tensor(comm_ctx, tensors);
    ggml_backend_cuda_comm_free(comm_ctx);
    return result;
}

ggml_backend_buffer_type_t ggml_backend_cuda_split_buffer_type(int main_device, const float * tensor_split) {
    static std::mutex mutex;
    std::lock_guard<std::mutex> lock(mutex);

    static std::map<std::pair<int, std::array<float, GGML_CUDA_MAX_DEVICES>>, struct ggml_backend_buffer_type> buft_map;

    std::array<float, GGML_CUDA_MAX_DEVICES> tensor_split_arr = {};

    bool all_zero = tensor_split == nullptr || std::all_of(tensor_split, tensor_split + GGML_CUDA_MAX_DEVICES, [](float x) { return x == 0.0f; });
    if (all_zero) {
        tensor_split_arr = ggml_cuda_info().default_tensor_split;
    } else {
        float split_sum = 0.0f;
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
            tensor_split_arr[i] = split_sum;
            split_sum += tensor_split[i];
        }
        for (int i = 0; i < ggml_backend_cuda_get_device_count(); ++i) {
            tensor_split_arr[i] /= split_sum;
        }
    }

    auto it = buft_map.find({main_device, tensor_split_arr});
    if (it != buft_map.end()) {
        return &it->second;
    }
    auto * ctx = new ggml_backend_cuda_split_buffer_type_context{
        main_device,
        tensor_split_arr,
        GGML_CUDA_NAME + std::to_string(main_device) + "_Split",
    };

    struct ggml_backend_buffer_type buft {
        /* .iface   = */ ggml_backend_cuda_split_buffer_type_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), main_device),
        /* .context = */ ctx,
    };

    auto result = buft_map.emplace(std::make_pair(main_device, tensor_split_arr), buft);
    return &result.first->second;
}

// host buffer type

static const char * ggml_backend_cuda_host_buffer_type_name(ggml_backend_buffer_type_t buft) {
    return GGML_CUDA_NAME "_Host";

    GGML_UNUSED(buft);
}

static bool ggml_backend_buft_is_cuda_host(ggml_backend_buffer_type_t buft) {
    return buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
}

struct ggml_cuda_host_workspace_context {
    void*ptr=nullptr;
    std::unique_ptr<ggml_cuda_workspace_reservation> ticket;
};
static void*ggml_cuda_host_workspace_base(ggml_backend_buffer_t buffer){return static_cast<ggml_cuda_host_workspace_context*>(buffer->context)->ptr;}
static void ggml_cuda_host_workspace_clear(ggml_backend_buffer_t buffer,uint8_t value){std::memset(ggml_cuda_host_workspace_base(buffer),value,buffer->size);}
static void ggml_backend_cuda_host_buffer_free_buffer(ggml_backend_buffer_t buffer) {
    auto*ctx=static_cast<ggml_cuda_host_workspace_context*>(buffer->context);
    CUDA_CHECK(cudaFreeHost(ctx->ptr));
    if(ctx->ticket)ctx->ticket->retire_after_physical_free();
    delete ctx;
}

static void * ggml_cuda_host_malloc(size_t size) {
    if (getenv("GGML_CUDA_NO_PINNED") != nullptr) {
        return nullptr;
    }

    void * ptr = nullptr;
    cudaError_t err = cudaMallocHost((void **) &ptr, size);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
        GGML_LOG_DEBUG("%s: failed to allocate %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return nullptr;
    }

    return ptr;
}

static ggml_backend_buffer_t ggml_backend_cuda_host_buffer_type_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    int device=0;CUDA_CHECK(cudaGetDevice(&device));
    auto&binding=ggml_cuda_workspace_devices[device];
    auto owner=std::make_unique<ggml_cuda_host_workspace_context>();
    owner->ticket=binding.reserve(ggml_cuda_workspace_page_charge(size),ggml_cuda_workspace_kind::HostPhysical);
    void * ptr = ggml_cuda_host_malloc(size);

    if (ptr == nullptr) {
        if(binding.attached())return nullptr; // never pageable fallback in admitted native mode
        // fallback to cpu buffer
        return ggml_backend_buft_alloc_buffer(ggml_backend_cpu_buffer_type(), size);
    }

    ggml_backend_buffer_t buffer = ggml_backend_cpu_buffer_from_ptr(ptr, size);
    if(owner->ticket)owner->ticket->mark_materialized_device(false);
    owner->ptr=ptr;
    buffer->context=owner.release();
    buffer->iface.get_base=ggml_cuda_host_workspace_base;
    buffer->iface.clear=ggml_cuda_host_workspace_clear;
    buffer->buft = buft;
    buffer->iface.free_buffer = ggml_backend_cuda_host_buffer_free_buffer;

    return buffer;
}

ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type() {
    static struct ggml_backend_buffer_type ggml_backend_cuda_buffer_type_host = {
        /* .iface    = */ {
            /* .get_name         = */ ggml_backend_cuda_host_buffer_type_name,
            /* .alloc_buffer     = */ ggml_backend_cuda_host_buffer_type_alloc_buffer,
            /* .get_alignment    = */ ggml_backend_cpu_buffer_type()->iface.get_alignment,
            /* .get_max_size     = */ NULL, // defaults to SIZE_MAX
            /* .get_alloc_size   = */ ggml_backend_cpu_buffer_type()->iface.get_alloc_size,
            /* .is_host          = */ ggml_backend_cpu_buffer_type()->iface.is_host,
        },
        /* .device   = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), 0),
        /* .context  = */ nullptr,
    };

    return &ggml_backend_cuda_buffer_type_host;
}

//static bool ggml_backend_buffer_is_cuda_host(ggml_backend_buffer_t buffer) {
//    return buffer->buft->iface.get_name == ggml_backend_cuda_host_buffer_type_name;
//}

/// kernels

typedef void (*ggml_cuda_op_mul_mat_t)(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream);

#ifndef GGML_CUDA_PEER_MAX_BATCH_SIZE
#define GGML_CUDA_PEER_MAX_BATCH_SIZE 128
#endif // GGML_CUDA_PEER_MAX_BATCH_SIZE

#define MUL_MAT_SRC1_COL_STRIDE 128

static cudaError_t ggml_cuda_cpy_tensor_2d(
    void * dst, const struct ggml_tensor * src, int64_t i3, int64_t i2, int64_t i1_low, int64_t i1_high, cudaStream_t stream) {

    const char * src_ptr = (const char *) src->data;
    char       * dst_ptr = (char       *) dst;

    const int64_t ne0 = src->ne[0];
    const int64_t nb0 = src->nb[0];
    const int64_t nb1 = src->nb[1];
    const int64_t nb2 = src->nb[2];
    const int64_t nb3 = src->nb[3];
    const enum ggml_type type = src->type;
    const int64_t ts = ggml_type_size(type);
    const int64_t bs = ggml_blck_size(type);
    const int64_t i1_diff = i1_high - i1_low;

    const char * x = src_ptr + i1_low*nb1 + i2*nb2 + i3*nb3;
    if (nb0 == ts && nb1 == ts*ne0/bs) {
        return cudaMemcpyAsync(dst_ptr, x, i1_diff*nb1, cudaMemcpyDeviceToDevice, stream);
    } else if (nb0 == ts) {
        return cudaMemcpy2DAsync(dst_ptr, ts*ne0/bs, x, nb1, ts*ne0/bs, i1_diff, cudaMemcpyDeviceToDevice, stream);
    } else {
        for (int64_t i1 = 0; i1 < i1_diff; i1++) {
            const void * rx = (const void *) ((const char *) x + i1*nb1);
            void * rd = (void *) (dst_ptr + i1*ts*ne0/bs);
            // pretend the row is a matrix with cols=1
            cudaError_t r = cudaMemcpy2DAsync(rd, ts/bs, rx, nb0, ts/bs, ne0, cudaMemcpyDeviceToDevice, stream);
            if (r != cudaSuccess) {
                return r;
            }
        }
        return cudaSuccess;
    }
}

struct cublas_force_compute_type {
    bool fp32 = false;
    bool fp16 = false;
};

static const cublas_force_compute_type & ggml_cuda_cublas_get_force_compute_type() {
    static const cublas_force_compute_type compute_type = [] {
        cublas_force_compute_type result;

        const bool ggml_cuda_force_cublas_compute_32f_env = getenv("GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F") != nullptr;
        const bool ggml_cuda_force_cublas_compute_16f_env = getenv("GGML_CUDA_FORCE_CUBLAS_COMPUTE_16F") != nullptr;

        GGML_ASSERT(ggml_cuda_force_cublas_compute_16f_env == false || ggml_cuda_force_cublas_compute_32f_env == false);

        if (ggml_cuda_force_cublas_compute_32f_env) {
            GGML_LOG_INFO("Detected GGML_CUDA_FORCE_CUBLAS_COMPUTE_32F\n");
            result.fp32 = true;
        } else if (ggml_cuda_force_cublas_compute_16f_env) {
            GGML_LOG_INFO("Detected GGML_CUDA_FORCE_CUBLAS_COMPUTE_16F\n");
            result.fp16 = true;
        }

        return result;
    }();

    return compute_type;
}

static void ggml_cuda_op_mul_mat_cublas(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, const char * src0_dd_i, const float * src1_ddf_i,
    const char * src1_ddq_i, float * dst_dd_i, const int64_t row_low, const int64_t row_high, const int64_t src1_ncols,
    const int64_t src1_padded_row_size, cudaStream_t stream) {

    GGML_ASSERT(src0_dd_i  != nullptr);
    GGML_ASSERT(src1_ddf_i != nullptr);
    GGML_ASSERT(dst_dd_i   != nullptr);

    const int64_t ne00 = src0->ne[0];
    const int64_t ne10 = src1->ne[0];

    const int64_t ne0 = dst->ne[0];

    const int64_t row_diff = row_high - row_low;

    int id = ggml_cuda_get_device();

    // the main device has a larger memory buffer to hold the results from all GPUs
    // ldc == nrows of the matrix that cuBLAS writes into
    int64_t ldc = id == ctx.device ? ne0 : row_diff;

    const int cc = ggml_cuda_info().devices[id].cc;

    const bool supports_bf16 = GGML_CUDA_CC_IS_NVIDIA(cc) || GGML_CUDA_CC_IS_AMD(cc) ||
        (GGML_CUDA_CC_IS_MTHREADS(cc) && cc >= GGML_CUDA_CC_QY2);

    const bool use_fp16 =
        src0->type != GGML_TYPE_NVFP4 &&
        (src0->type == GGML_TYPE_F16 || ggml_is_quantized(src0->type)) &&
        ggml_is_contiguous(src0) &&
        row_diff == src0->ne[1] &&
        dst->op_params[0] == GGML_PREC_DEFAULT;

    // MXFP8 past the GEMV width (mxfp8.cu keeps F32 activations up to 8 columns):
    // exact BF16 decode of the weights, activations rounded to BF16 for the GEMM
    // (a prefill-width path, not the decode/verify one). Without BF16 GEMM
    // support the generic F32 dequantize + SGEMM path below serves it.
    if (src0->type == GGML_TYPE_MXFP8 && supports_bf16) {
        GGML_ASSERT(ggml_is_contiguous(src0) && row_diff == src0->ne[1]);
        const auto scratch = ggml_cuda_bf16_blas_sizes(ne00, row_diff, src1_ncols,
            true, true, true);
        ggml_cuda_pool_alloc<nv_bfloat16> src0_as_bf16(ctx.pool(id), scratch.weights_elements);
        ggml_get_to_bf16_cuda(GGML_TYPE_MXFP8)(src0_dd_i, src0_as_bf16.get(), row_diff*ne00, stream);
        ggml_cuda_pool_alloc<nv_bfloat16> src1_as_bf16(ctx.pool(id));
        const nv_bfloat16 * src1_bf16 = reinterpret_cast<const nv_bfloat16 *>(src1_ddf_i);
        if (src1->type != GGML_TYPE_BF16) {
            src1_as_bf16.alloc(scratch.activation_elements);
            const to_bf16_cuda_t to_bf16_cuda = ggml_get_to_bf16_cuda(src1->type);
            GGML_ASSERT(to_bf16_cuda != nullptr);
            to_bf16_cuda(src1_ddf_i, src1_as_bf16.get(), src1_ncols*ne10, stream);
            src1_bf16 = src1_as_bf16.get();
        }
        // gfx1151's mixed BF16-input/F32-output rocBLAS path is much slower
        // than BF16 output with the same F32 accumulation. Match ordinary
        // BF16 matmul's result boundary, then restore the graph's F32 storage.
        // Explicit F32 precision (e.g. Engram/indexer references) and narrow
        // decode/verification retain their established F32-output arithmetic.
        const bool bf16_output =
#if defined(GGML_USE_HIP)
            GGML_CUDA_CC_IS_RDNA3_5(cc) && src1_ncols > MXFP8_MMV_MAX_NCOLS &&
            ldc == row_diff &&
            dst->op_params[0] == GGML_PREC_DEFAULT;
#else
            false;
#endif
        ggml_cuda_pool_alloc<nv_bfloat16> dst_as_bf16(ctx.pool(id));
        if (bf16_output) dst_as_bf16.alloc(scratch.output_elements);
        const float alpha_f32 = 1.0f;
        const float beta_f32  = 0.0f;
        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(id), stream));
        CUBLAS_CHECK(
            cublasGemmEx(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,
                    row_diff, src1_ncols, ne10,
                    &alpha_f32,  src0_as_bf16.get(), CUDA_R_16BF, ne00,
                                 src1_bf16, CUDA_R_16BF, ne10,
                    &beta_f32,   bf16_output ? static_cast<void *>(dst_as_bf16.get()) : static_cast<void *>(dst_dd_i),
                                 bf16_output ? CUDA_R_16BF : CUDA_R_32F, ldc,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        if (bf16_output) {
            const to_fp32_cuda_t to_fp32 = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
            to_fp32(dst_as_bf16.get(), dst_dd_i, row_diff*src1_ncols, stream);
        }
    } else if (supports_bf16 && src0->type == GGML_TYPE_BF16 && ggml_is_contiguous(src0) && row_diff == src0->ne[1]) {
        const auto scratch = ggml_cuda_bf16_blas_sizes(ne00, row_diff, src1_ncols,
            false, src1->type != GGML_TYPE_BF16, true);
        ggml_cuda_pool_alloc<nv_bfloat16> src1_as_bf16(ctx.pool(id));
        if (src1->type != GGML_TYPE_BF16) {
            const to_bf16_cuda_t to_bf16_cuda = ggml_get_to_bf16_cuda(src1->type);
            GGML_ASSERT(to_bf16_cuda != nullptr);
            size_t ne = src1_ncols*ne10;
            src1_as_bf16.alloc(scratch.activation_elements);
            to_bf16_cuda(src1_ddf_i, src1_as_bf16.get(), ne, stream);
        }
        const nv_bfloat16 * src1_ptr = src1->type == GGML_TYPE_BF16 ? (const nv_bfloat16 *) src1_ddf_i : src1_as_bf16.get();
        const nv_bfloat16 * src0_ptr = (const nv_bfloat16 *)src0_dd_i;
        ggml_cuda_pool_alloc<nv_bfloat16> dst_bf16(ctx.pool(id), scratch.output_elements);

        const float alpha_f32 = 1.0f;
        const float beta_f32  = 0.0f;

        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(id), stream));
        CUBLAS_CHECK(
            cublasGemmEx(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,
                    row_diff, src1_ncols, ne10,
                    &alpha_f32,  src0_ptr,       CUDA_R_16BF, ne00,
                                 src1_ptr,       CUDA_R_16BF, ne10,
                    &beta_f32,   dst_bf16.get(), CUDA_R_16BF, ldc,
                    CUBLAS_COMPUTE_32F,
                    CUBLAS_GEMM_DEFAULT_TENSOR_OP));

        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(GGML_TYPE_BF16);
        to_fp32_cuda(dst_bf16.get(), dst_dd_i, row_diff*src1_ncols, stream);
    } else if (fast_fp16_hardware_available(cc) && use_fp16) {
        // convert src0 and src1 to fp16, multiply as fp16, convert dst to fp32
        ggml_cuda_pool_alloc<half> src0_as_f16(ctx.pool(id));
        if (src0->type != GGML_TYPE_F16) {
            const to_fp16_cuda_t to_fp16_cuda = ggml_get_to_fp16_cuda(src0->type);
            GGML_ASSERT(to_fp16_cuda != nullptr);
            size_t ne = row_diff*ne00;
            src0_as_f16.alloc(ne);
            to_fp16_cuda(src0_dd_i, src0_as_f16.get(), ne, stream);
        }
        const half * src0_ptr = src0->type == GGML_TYPE_F16 ? (const half *) src0_dd_i : src0_as_f16.get();

        ggml_cuda_pool_alloc<half> src1_as_f16(ctx.pool(id));
        if (src1->type != GGML_TYPE_F16) {
            const to_fp16_cuda_t to_fp16_cuda = ggml_get_to_fp16_cuda(src1->type);
            GGML_ASSERT(to_fp16_cuda != nullptr);
            size_t ne = src1_ncols*ne10;
            src1_as_f16.alloc(ne);
            to_fp16_cuda(src1_ddf_i, src1_as_f16.get(), ne, stream);
        }
        const half * src1_ptr = src1->type == GGML_TYPE_F16 ? (const half *) src1_ddf_i : src1_as_f16.get();

        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(id), stream));

        const auto & force_compute_type = ggml_cuda_cublas_get_force_compute_type();

        if (!force_compute_type.fp16 && (GGML_CUDA_CC_IS_CDNA(cc)
                                        || GGML_CUDA_CC_IS_RDNA4(cc)
                                        || cc == GGML_CUDA_CC_VOLTA
                                        || force_compute_type.fp32))
        {
            const float alpha = 1.0f;
            const float beta = 0.0f;
            CUBLAS_CHECK(
                cublasGemmEx(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,
                        row_diff, src1_ncols, ne10,
                        &alpha, src0_ptr,  CUDA_R_16F, ne00,
                                src1_ptr,  CUDA_R_16F, ne10,
                        &beta,   dst_dd_i, CUDA_R_32F, ldc,
                        CUBLAS_COMPUTE_32F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        } else {
            ggml_cuda_pool_alloc<half> dst_f16(ctx.pool(id), row_diff*src1_ncols);

            const half alpha_f16 = 1.0f;
            const half beta_f16 = 0.0f;

            CUBLAS_CHECK(
                cublasGemmEx(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,
                        row_diff, src1_ncols, ne10,
                        &alpha_f16, src0_ptr,      CUDA_R_16F, ne00,
                                    src1_ptr,      CUDA_R_16F, ne10,
                        &beta_f16,  dst_f16.get(), CUDA_R_16F, ldc,
                        CUBLAS_COMPUTE_16F,
                        CUBLAS_GEMM_DEFAULT_TENSOR_OP));

            const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(GGML_TYPE_F16);
            to_fp32_cuda(dst_f16.get(), dst_dd_i, row_diff*src1_ncols, stream);
        }
    } else {
        ggml_cuda_pool_alloc<float> src0_ddq_as_f32(ctx.pool(id));
        ggml_cuda_pool_alloc<float> src1_ddq_as_f32(ctx.pool(id));

        if (src0->type != GGML_TYPE_F32) {
            const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(src0->type);
            GGML_ASSERT(to_fp32_cuda != nullptr);
            src0_ddq_as_f32.alloc(row_diff*ne00);
            to_fp32_cuda(src0_dd_i, src0_ddq_as_f32.get(), row_diff*ne00, stream);
        }
        if (src1->type != GGML_TYPE_F32) {
            const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(src1->type);
            GGML_ASSERT(to_fp32_cuda != nullptr);
            src1_ddq_as_f32.alloc(src1_ncols*ne10);
            to_fp32_cuda(src1_ddf_i, src1_ddq_as_f32.get(), src1_ncols*ne10, stream);
        }

        const float * src0_ddf_i = src0->type == GGML_TYPE_F32 ? (const float *) src0_dd_i : src0_ddq_as_f32.get();
        const float * src1_ddf1_i = src1->type == GGML_TYPE_F32 ? (const float *) src1_ddf_i : src1_ddq_as_f32.get();

        const float alpha = 1.0f;
        const float beta = 0.0f;

        CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(id), stream));
        CUBLAS_CHECK(
            cublasSgemm(ctx.cublas_handle(id), CUBLAS_OP_T, CUBLAS_OP_N,
                    row_diff, src1_ncols, ne10,
                    &alpha, src0_ddf_i,  ne00,
                            src1_ddf1_i, ne10,
                    &beta,  dst_dd_i,    ldc));
    }

    GGML_UNUSED_VARS(dst, src1_ddq_i, src1_padded_row_size);
}

static cudaError_t ggml_cuda_Memcpy2DPeerAsync(
    void * dst, int dstDevice, size_t dpitch, void * src, int srcDevice, size_t spitch, size_t width, size_t height, cudaStream_t stream) {

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
    // cudaMemcpy2DAsync may fail with copies between vmm pools of different devices
    cudaMemcpy3DPeerParms p = {};
    p.dstDevice = dstDevice;
    p.dstPtr = make_cudaPitchedPtr(dst, dpitch, dpitch, height);
    p.srcDevice = srcDevice;
    p.srcPtr = make_cudaPitchedPtr(src, spitch, spitch, height);
    p.extent = make_cudaExtent(width, height, 1);
    return cudaMemcpy3DPeerAsync(&p, stream);
#else
    // HIP does not support cudaMemcpy3DPeerAsync or vmm pools
    GGML_UNUSED(dstDevice);
    GGML_UNUSED(srcDevice);
    return cudaMemcpy2DAsync(dst, dpitch, src, spitch, width, height, cudaMemcpyDeviceToDevice, stream);
#endif // !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)
}

static void ggml_cuda_op_mul_mat(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst, ggml_cuda_op_mul_mat_t op,
    quantize_cuda_t quantize_src1) {

    const int64_t ne00 = src0->ne[0];
    const int64_t ne01 = src0->ne[1];
    const int64_t ne02 = src0->ne[2];
    const int64_t ne03 = src0->ne[3];

    const int64_t ne10 = src1->ne[0];
    const int64_t ne11 = src1->ne[1];
    const int64_t ne12 = src1->ne[2];
    const int64_t ne13 = src1->ne[3];
    const int64_t nrows1 = ggml_nrows(src1);

    const int64_t ne0 = dst->ne[0];
    const int64_t ne1 = dst->ne[1];

    // const int64_t nb10 = src1->nb[0];
    const int64_t nb11 = src1->nb[1];
    const int64_t nb12 = src1->nb[2];
    const int64_t nb13 = src1->nb[3];

    const int64_t nb2 = dst->nb[2];
    const int64_t nb3 = dst->nb[3];

    // UMA inputs can use CUDA_Host buffers, whose context is the allocation
    // pointer, not a CUDA device context. Treat them as local to this backend;
    // misreading the context selects an uninitialized staging allocation.
    const int src1_device = ggml_backend_buft_is_cuda_host(src1->buffer->buft) ? ctx.device :
        ((ggml_backend_cuda_buffer_context *) src1->buffer->context)->device;
    const int dst_device = ggml_backend_buft_is_cuda_host(dst->buffer->buft) ? ctx.device :
        ((ggml_backend_cuda_buffer_context *) dst->buffer->context)->device;

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || (src1->ne[2] == 1 && src1->ne[3] == 1));

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    const int64_t i02_divisor = ne12 / ne02;
    const int64_t i03_divisor = ne13 / ne03;

    const size_t src0_ts = ggml_type_size(src0->type);
    const size_t src0_bs = ggml_blck_size(src0->type);
    const size_t q8_1_ts = sizeof(block_q8_1);
    const size_t q8_1_bs = QK8_1;

    const bool src0_is_contiguous = ggml_is_contiguous(src0);
    const bool src1_is_contiguous = ggml_is_contiguous(src1);

    const int64_t src1_padded_col_size = GGML_PAD(ne10, MATRIX_ROW_PADDING);

    const bool split = ggml_backend_buft_is_cuda_split(src0->buffer->buft);
    GGML_ASSERT(!(split && ne02 > 1));
    GGML_ASSERT(!(split && ne03 > 1));
    GGML_ASSERT(!(split && ne02 < ne12));
    GGML_ASSERT(!(split && ne03 < ne13));

    ggml_tensor_extra_gpu * src0_extra = split ? (ggml_tensor_extra_gpu *) src0->extra : nullptr;


    std::array<float, GGML_CUDA_MAX_DEVICES> tensor_split;
    if (split) {
        ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *) src0->buffer->buft->context;
        tensor_split = buft_ctx->tensor_split;
    }

    // MXFP8 channels/samples are submitted serially on this one stream. A
    // permuted activation needs only ONE matrix's packed F32 scratch, not a
    // copy of all groups (e.g. grouped output-A previously packed 1 GiB).
    const bool reuse_mxfp8_matrix_pack =
#if defined(GGML_USE_HIP)
        src0->type == GGML_TYPE_MXFP8 && src1->type == GGML_TYPE_F32 &&
        GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[ctx.device].cc) &&
        !split && src0_is_contiguous && !src1_is_contiguous && !quantize_src1 &&
        src1_device == ctx.device && dst_device == ctx.device;
#else
        false;
#endif

    // Qualified grouped output-A layout. Round the original strided F32
    // activation directly to the SAME BF16 GEMM boundary, avoiding a blocking
    // hipMemcpy2DAsync F32 pack followed by another conversion pass. Other
    // layouts/backends keep their established packing path. The planner's old
    // conservative F32-pack/conversion charge is deliberately retained.
    const bool direct_mxfp8_bf16_pack = reuse_mxfp8_matrix_pack &&
        op == ggml_cuda_op_mul_mat_cublas &&
        src0->ne[0] == 4096 && src0->ne[1] == 1024 && src0->ne[2] == 8 && src0->ne[3] == 1 &&
        src1->ne[0] == 4096 && src1->ne[1] == 2048 && src1->ne[2] == 8 && src1->ne[3] == 1 &&
        src1->nb[0] == sizeof(float) && src1->nb[1] == 131072 && src1->nb[2] == 16384 &&
        ggml_get_to_bf16_nc_cuda(src1->type) != nullptr;

    struct dev_data {
        int cc;

        ggml_cuda_pool_alloc<char>   src0_dd_alloc;
        ggml_cuda_pool_alloc<float> src1_ddf_alloc;
        ggml_cuda_pool_alloc<nv_bfloat16> src1_bf16_alloc;
        ggml_cuda_pool_alloc<char>  src1_ddq_alloc;
        ggml_cuda_pool_alloc<float>   dst_dd_alloc;

        char  *  src0_dd = nullptr;
        float * src1_ddf = nullptr; // float
        char  * src1_ddq = nullptr; // q8_1
        float *   dst_dd = nullptr;

        int64_t  row_low;
        int64_t row_high;
    };

    dev_data dev[GGML_CUDA_MAX_DEVICES];

    int used_devices = 0;

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        dev[id].cc = ggml_cuda_info().devices[id].cc;

        // by default, use all rows
        dev[id].row_low  = 0;
        dev[id].row_high = ne01;

        // for multi GPU, get the row boundaries from tensor split
        // and round to mul_mat_q tile sizes
        if (split) {
            const int64_t rounding = get_row_rounding(tensor_split);

            if (id != 0) {
                dev[id].row_low  = ne01*tensor_split[id];
                if (dev[id].row_low < ne01) {
                    dev[id].row_low -= dev[id].row_low % rounding;
                }
            }

            if (id != ggml_backend_cuda_get_device_count() - 1) {
                dev[id].row_high  = ne01*tensor_split[id + 1];
                if (dev[id].row_high < ne01) {
                    dev[id].row_high -= dev[id].row_high % rounding;
                }
            }
        }
    }

    for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
        if ((!split && id != ctx.device) || dev[id].row_low == dev[id].row_high) {
            continue;
        }

        used_devices++;

        const bool src1_on_device = id == src1_device;
        const bool  dst_on_device = id == dst_device;

        ggml_cuda_set_device(id);
        cudaStream_t stream = ctx.stream(id, 0);

        if (src0_is_contiguous) {
            dev[id].src0_dd = split ? (char *) src0_extra->data_device[id] : (char *) src0->data;
        } else {
            // If src0 is not contiguous it will be copied to a temporary buffer.
            // This buffer needs to be cleared entirely because multiple regions will function as padding.
            const size_t nbytes_data    = ggml_nbytes(src0);
            const size_t nbytes_padding = ggml_row_size(src0->type, MATRIX_ROW_PADDING - ne00 % MATRIX_ROW_PADDING);
            dev[id].src0_dd = dev[id].src0_dd_alloc.alloc(ctx.pool(id), nbytes_data + nbytes_padding);
            CUDA_CHECK(cudaMemsetAsync(dev[id].src0_dd, 0, nbytes_data + nbytes_padding, stream));
        }

        // If src0 is on a temporary compute buffer (partial offloading) there may be some padding that needs to be cleared:
        if (ne00 % MATRIX_ROW_PADDING != 0 && ggml_is_quantized(src0->type) && ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE && src0->view_src == nullptr) {
            GGML_ASSERT(ggml_is_contiguously_allocated(src0));
            GGML_ASSERT(!src0->view_src);
            const size_t nbytes_data    = ggml_row_size(src0->type, (dev[id].row_high - dev[id].row_low)*ne00);
            const size_t nbytes_padding = ggml_row_size(src0->type, MATRIX_ROW_PADDING - ne00 % MATRIX_ROW_PADDING);
            CUDA_CHECK(cudaMemsetAsync(dev[id].src0_dd + nbytes_data, 0, nbytes_padding, stream));
        }

        if (direct_mxfp8_bf16_pack) {
            dev[id].src1_ddf = reinterpret_cast<float *>(
                dev[id].src1_bf16_alloc.alloc(ctx.pool(id), ne10*ne11));
        } else if (src1_on_device && src1_is_contiguous) {
            dev[id].src1_ddf = (float *) src1->data;
        } else {
            const size_t packed_elements = ggml_cuda_matrix_pack_elements(
                reuse_mxfp8_matrix_pack, ne10, ne11, ggml_nelements(src1));
            dev[id].src1_ddf = dev[id].src1_ddf_alloc.alloc(ctx.pool(id), packed_elements);
        }

        if (quantize_src1) {
            size_t src_1_ddq_size = nrows1*src1_padded_col_size*q8_1_ts/q8_1_bs;
            if (quantize_src1 == quantize_mmq_q8_1_cuda) {
                src_1_ddq_size += get_mmq_x_max_host(dev[id].cc)*sizeof(block_q8_1_mmq);
            }
            dev[id].src1_ddq = dev[id].src1_ddq_alloc.alloc(ctx.pool(id), src_1_ddq_size);

            if (src1_on_device && src1_is_contiguous) {
                quantize_src1(
                    dev[id].src1_ddf, nullptr, dev[id].src1_ddq, src0->type, ne10,
                    nb11/sizeof(float), nb12/sizeof(float), nb13/sizeof(float),
                    src1_padded_col_size, ne11, ne12, ne13, stream);
                CUDA_CHECK(cudaGetLastError());
            }
        }

        if (dst_on_device) {
            dev[id].dst_dd = (float *) dst->data;
        } else {
            const size_t size_dst_ddf = split ? (dev[id].row_high - dev[id].row_low)*ne1 : ggml_nelements(dst);
            dev[id].dst_dd = dev[id].dst_dd_alloc.alloc(ctx.pool(id), size_dst_ddf);
        }
    }

    // if multiple devices are used they need to wait for the main device
    // here an event is recorded that signals that the main device has finished calculating the input data
    if (split && used_devices > 1) {
        ggml_cuda_set_device(ctx.device);
        CUDA_CHECK(cudaEventRecord(src0_extra->events[ctx.device][0], ctx.stream()));
    }

    const int64_t src1_col_stride = split && used_devices > 1 ? MUL_MAT_SRC1_COL_STRIDE : ne11;
    for (int64_t src1_col_0 = 0; src1_col_0 < ne11; src1_col_0 += src1_col_stride) {
        const int64_t is = split ? (src1_col_0/src1_col_stride) % GGML_CUDA_MAX_STREAMS : 0;
        const int64_t src1_ncols = src1_col_0 + src1_col_stride > ne11 ? ne11 - src1_col_0 : src1_col_stride;

        for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
            if ((!split && id != ctx.device) || dev[id].row_low == dev[id].row_high) {
                continue;
            }

            const bool src1_on_device = id == src1_device;
            const bool  dst_on_device = id == dst_device;
            const int64_t row_diff = dev[id].row_high - dev[id].row_low;

            ggml_cuda_set_device(id);
            cudaStream_t stream = ctx.stream(id, is);

            // wait for main GPU data if necessary
            if (split && (id != ctx.device || is != 0)) {
                CUDA_CHECK(cudaStreamWaitEvent(stream, src0_extra->events[ctx.device][0], 0));
            }

            for (int64_t i0 = 0; i0 < ne13*ne12; ++i0) {
                const int64_t i03 = i0 / ne12;
                const int64_t i02 = i0 % ne12;

                size_t src1_ddq_i_offset = i0*ne11 * src1_padded_col_size*q8_1_ts/q8_1_bs;
                if (quantize_src1 == quantize_mmq_q8_1_cuda) {
                    src1_ddq_i_offset += src1_col_0 * sizeof(block_q8_1_mmq);
                } else {
                    src1_ddq_i_offset += src1_col_0 * src1_padded_col_size*q8_1_ts/q8_1_bs;
                }

                // for split tensors the data begins at i0 == i0_offset_low
                const size_t nbytes_src0_matrix = ne01*ne00*src0_ts / src0_bs;
                char  *  src0_dd_i =  dev[id].src0_dd + ((i03/i03_divisor)*ne02 + (i02/i02_divisor)) * nbytes_src0_matrix;
                float * src1_ddf_i = dev[id].src1_ddf +
                    (reuse_mxfp8_matrix_pack ? 0 : (i0*ne11 + src1_col_0)*ne10);
                char  * src1_ddq_i = dev[id].src1_ddq +  src1_ddq_i_offset;
                float *   dst_dd_i =   dev[id].dst_dd + (i0*ne1  + src1_col_0) * (dst_on_device ? ne0 : row_diff);

                // the main device memory buffer can be on VRAM scratch, with space for all partial results
                // in that case an offset on dst_ddf_i is needed
                if (id == ctx.device) {
                    dst_dd_i += dev[id].row_low; // offset is 0 if no tensor split
                }

                // copy src0, src1 to device if necessary
                if (src1_is_contiguous) {
                    if (id != ctx.device) {
                        if (quantize_src1) {
                            char * src1_ddq_i_source = dev[ctx.device].src1_ddq + src1_ddq_i_offset;
                            if (quantize_src1 == quantize_mmq_q8_1_cuda) {
                                const size_t pitch = ne11*sizeof(block_q8_1_mmq);
                                const size_t width = src1_ncols*sizeof(block_q8_1_mmq);
                                const size_t height = src1_padded_col_size/(4*QK8_1);
                                CUDA_CHECK(ggml_cuda_Memcpy2DPeerAsync(src1_ddq_i, id, pitch, src1_ddq_i_source, ctx.device, pitch, width, height, stream));
                            } else {
                                CUDA_CHECK(cudaMemcpyPeerAsync(
                                    src1_ddq_i, id, src1_ddq_i_source, ctx.device, src1_ncols*src1_padded_col_size*q8_1_ts/q8_1_bs, stream));
                            }
                        } else {
                            float * src1_ddf_i_source = (float *) src1->data;
                            src1_ddf_i_source += (i0*ne11 + src1_col_0) * ne10;
                            CUDA_CHECK(cudaMemcpyPeerAsync(src1_ddf_i, id, src1_ddf_i_source, ctx.device,
                                                            src1_ncols*ne10*sizeof(float), stream));
                        }
                    }
                } else if (direct_mxfp8_bf16_pack) {
                    const char * matrix = static_cast<const char *>(src1->data) +
                        i03*src1->nb[3] + i02*src1->nb[2] + src1_col_0*src1->nb[1];
                    ggml_get_to_bf16_nc_cuda(GGML_TYPE_F32)(matrix,
                        reinterpret_cast<nv_bfloat16 *>(src1_ddf_i), ne10, src1_ncols, 1, 1,
                        src1->nb[1]/sizeof(float), src1->nb[2]/sizeof(float), src1->nb[3]/sizeof(float), stream);
                    CUDA_CHECK(cudaGetLastError());
                } else if (src1_on_device && !src1_is_contiguous) {
                    CUDA_CHECK(ggml_cuda_cpy_tensor_2d(
                                src1_ddf_i, src1, i03, i02, src1_col_0, src1_col_0+src1_ncols, stream));
                } else {
                    GGML_ABORT("fatal error");
                }

                if (quantize_src1 && !src1_is_contiguous) {
                    quantize_src1(
                        src1_ddf_i, nullptr, src1_ddq_i, src0->type, ne10, ne10, ne11*ne10, ne12*ne11*ne10,
                        src1_padded_col_size, src1_ncols, 1, 1, stream);
                    CUDA_CHECK(cudaGetLastError());
                }

                if (src1_col_0 == 0 && !src0_is_contiguous && i03 % i03_divisor == 0 && i02 % i02_divisor == 0) {
                    CUDA_CHECK(ggml_cuda_cpy_tensor_2d(
                        src0_dd_i, src0, i03/i03_divisor, i02/i02_divisor, dev[id].row_low, dev[id].row_high, stream));
                }

                // do the computation
                // A per-call descriptor communicates the already-rounded matrix;
                // never mutate the graph tensor or retain this stack descriptor.
                ggml_tensor packed_src1;
                const ggml_tensor * op_src1 = src1;
                if (direct_mxfp8_bf16_pack) {
                    packed_src1 = *src1;
                    packed_src1.type = GGML_TYPE_BF16;
                    packed_src1.ne[1] = src1_ncols;
                    packed_src1.ne[2] = packed_src1.ne[3] = 1;
                    packed_src1.nb[0] = sizeof(nv_bfloat16);
                    for (int dim = 1; dim < GGML_MAX_DIMS; ++dim) {
                        packed_src1.nb[dim] = packed_src1.nb[dim - 1]*packed_src1.ne[dim - 1];
                    }
                    packed_src1.data = src1_ddf_i;
                    op_src1 = &packed_src1;
                }
                op(ctx, src0, op_src1, dst, src0_dd_i, src1_ddf_i, src1_ddq_i, dst_dd_i,
                    dev[id].row_low, dev[id].row_high, src1_ncols, src1_padded_col_size, stream);
                CUDA_CHECK(cudaGetLastError());

                // copy dst to host or other device if necessary
                if (!dst_on_device) {
                    void * dst_off_device = dst->data;
                    if (split) {
                        // src0 = weight matrix is saved as a transposed matrix for better memory layout.
                        // dst is NOT transposed.
                        // The outputs of matrix matrix multiplications can therefore NOT simply be concatenated for >1 GPU.
                        // Instead they need to be copied to the correct slice in ne0 = dst row index.
                        // If dst is a vector with ne0 == 1 then you don't have to do this but it still produces correct results.
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0 + dev[id].row_low;
                        CUDA_CHECK(ggml_cuda_Memcpy2DPeerAsync(
                            dhf_dst_i, ctx.device, ne0*sizeof(float), dst_dd_i, id, row_diff*sizeof(float), row_diff*sizeof(float), src1_ncols, stream));
                    } else {
                        float * dhf_dst_i = (float *) ((char *) dst_off_device + i02*nb2 + i03*nb3);
                        GGML_ASSERT(dst->nb[1] == ne0*sizeof(float));
                        dhf_dst_i += src1_col_0*ne0;
                        CUDA_CHECK(cudaMemcpyAsync(dhf_dst_i, dst_dd_i, src1_ncols*ne0*sizeof(float), cudaMemcpyDeviceToDevice, stream));
                    }
                }

                // add event for the main device to wait on until other device is done
                if (split && (id != ctx.device || is != 0)) {
                    CUDA_CHECK(cudaEventRecord(src0_extra->events[id][is], stream));
                }
            }
        }
    }

    // main device waits for all other devices to be finished
    if (split && ggml_backend_cuda_get_device_count() > 1) {
        int64_t is_max = (ne11 + MUL_MAT_SRC1_COL_STRIDE - 1) / MUL_MAT_SRC1_COL_STRIDE;
        is_max = is_max <= GGML_CUDA_MAX_STREAMS ? is_max : GGML_CUDA_MAX_STREAMS;

        ggml_cuda_set_device(ctx.device);
        for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
            if (dev[id].row_low == dev[id].row_high) {
                continue;
            }
            for (int64_t is = 0; is < is_max; ++is) {
                CUDA_CHECK(cudaStreamWaitEvent(ctx.stream(), src0_extra->events[id][is], 0));
            }
        }
    }
}

static __global__ void k_compute_batched_ptrs(
        const void * src0_as_f16, const void * src1_as_f16, char * dst,
        const void ** ptrs_src, void ** ptrs_dst,
        int64_t ne12, int64_t ne13,
        int64_t ne23,
        size_t  nb02, size_t  nb03,
        size_t  nb12, size_t  nb13,
        size_t  nbd2, size_t  nbd3,
        int64_t r2,   int64_t r3) {
    const int64_t i13 = blockIdx.x * blockDim.x + threadIdx.x;
    const int64_t i12 = blockIdx.y * blockDim.y + threadIdx.y;

    if (i13 >= ne13 || i12 >= ne12) {
        return;
    }

    const int64_t i03 = i13 / r3;
    const int64_t i02 = i12 / r2;

    ptrs_src[0*ne23 + i12 + i13*ne12] = (const char *) src0_as_f16 + i02*nb02 + i03*nb03;
    ptrs_src[1*ne23 + i12 + i13*ne12] = (const char *) src1_as_f16 + i12*nb12 + i13*nb13;
    ptrs_dst[0*ne23 + i12 + i13*ne12] = (      char *)         dst + i12*nbd2 + i13*nbd3;
}

// Type traits for mapping ggml types to CUDA/cuBLAS types
template<ggml_type T>
struct batched_mul_mat_traits;

template<>
struct batched_mul_mat_traits<GGML_TYPE_F32> {
    using cuda_type = float;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_32F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F32;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto get_nc_converter(ggml_type src_type) { return ggml_get_to_fp32_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_BF16> {
    using cuda_type = nv_bfloat16;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_32F;
    static inline const cudaDataType_t data_type = CUDA_R_16BF;
    static inline const ggml_type ggml_type_val = GGML_TYPE_BF16;
    static inline const float alpha = 1.0f;
    static inline const float beta = 0.0f;
    static inline const void* get_alpha() { static const float val = alpha; return &val; }
    static inline const void* get_beta() { static const float val = beta; return &val; }
    static inline auto get_nc_converter(ggml_type src_type) { return ggml_get_to_bf16_nc_cuda(src_type); }
};

template<>
struct batched_mul_mat_traits<GGML_TYPE_F16> {
    using cuda_type = half;
    static inline const cublasComputeType_t compute_type = CUBLAS_COMPUTE_16F;
    static inline const cudaDataType_t data_type = CUDA_R_16F;
    static inline const ggml_type ggml_type_val = GGML_TYPE_F16;
    static inline const half alpha = 1.0;
    static inline const half beta = 0.0;
    static inline const void* get_alpha() { static const half val = alpha; return &val; }
    static inline const void* get_beta() { static const half val = beta; return &val; }
    static inline auto get_nc_converter(ggml_type src_type) { return ggml_get_to_fp16_nc_cuda(src_type); }
};

template<ggml_type src0_type>
static void ggml_cuda_mul_mat_batched_cublas_impl(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    using traits = batched_mul_mat_traits<src0_type>;
    using cuda_t = typename traits::cuda_type;

    GGML_ASSERT(!ggml_is_transposed(src0));
    GGML_ASSERT(!ggml_is_transposed(src1));
    GGML_ASSERT(!ggml_backend_buft_is_cuda_split(src0->buffer->buft));
    GGML_ASSERT(src0->type == src0_type);
    GGML_ASSERT(ggml_is_contiguous(dst));

    // Byte offsets and tensor dimensions are currently used in an inconsistent way for dst.
    // As long as dst is contiguous this does not matter though.

    GGML_TENSOR_BINARY_OP_LOCALS

    const int64_t ne_dst = ggml_nelements(dst);
    cudaStream_t main_stream = ctx.stream();
    CUBLAS_CHECK(cublasSetStream(ctx.cublas_handle(), main_stream));

    float * dst_ddf = (float *) dst->data;
    const size_t ts_src1 = ggml_type_size(src1->type);
    GGML_ASSERT(nb10 == ts_src1);
    int64_t s11 = nb11 / ts_src1;
    int64_t s12 = nb12 / ts_src1;
    int64_t s13 = nb13 / ts_src1;

    const cuda_t * src0_ptr = nullptr;
    const cuda_t * src1_ptr = nullptr;

    ggml_cuda_pool_alloc<cuda_t> src0_alloc(ctx.pool());
    ggml_cuda_pool_alloc<cuda_t> src1_alloc(ctx.pool());

    bool is_src0_cont_2 = ggml_is_contiguous_2(src0);
    bool is_src1_cont_2 = ggml_is_contiguous_2(src1);

    // Handle src0
    src0_ptr = (const cuda_t *) src0->data;

    // Handle src1 - convert if necessary
    if (src1->type == src0_type) {
        src1_ptr = (const cuda_t *) src1->data;
    } else {
        // Convert src1 to target type using traits conversion functions
        const int64_t ne_src1 = ggml_nelements(src1);
        src1_alloc.alloc(ne_src1);

        const auto convert_func = traits::get_nc_converter(src1->type);
        GGML_ASSERT(convert_func != nullptr);
        convert_func(src1->data, src1_alloc.get(), ne10, ne11, ne12, ne13, s11, s12, s13, main_stream);
        src1_ptr = src1_alloc.get();
        s11 = ne10;
        s12 = ne11*s11;
        s13 = ne12*s12;

        is_src1_cont_2 = true;
    }

    // Setup destination buffer
    ggml_cuda_pool_alloc<cuda_t> dst_temp(ctx.pool());
    char * dst_t;
    size_t nbd2 = dst->nb[2];
    size_t nbd3 = dst->nb[3];

    cublasComputeType_t cu_compute_type = traits::compute_type;
    cudaDataType_t cu_data_type = traits::data_type;
    cudaDataType_t cu_data_type_a = traits::data_type;
    cudaDataType_t cu_data_type_b = traits::data_type;
    const void * alpha = traits::get_alpha();
    const void * beta = traits::get_beta();

    const auto & force_compute_type = ggml_cuda_cublas_get_force_compute_type();

    int id = ggml_cuda_get_device();
    const int cc = ggml_cuda_info().devices[id].cc;
    static constexpr bool is_src0_type_f16 = src0_type == GGML_TYPE_F16;

    // bf16 and fp32 are already being computed in fp32 (ensure it using static_assert),
    // so checking necessity of forced fp32 only for fp16 src0_type
    static_assert(is_src0_type_f16 || traits::compute_type == CUBLAS_COMPUTE_32F);

    const bool need_compute_32f = is_src0_type_f16 && !force_compute_type.fp16 && (GGML_CUDA_CC_IS_CDNA(cc)
                                                                                  || GGML_CUDA_CC_IS_RDNA4(cc)
                                                                                  || cc == GGML_CUDA_CC_VOLTA
                                                                                  || force_compute_type.fp32);

    if (dst->op_params[0] == GGML_PREC_DEFAULT && !need_compute_32f) {
        if constexpr (src0_type == GGML_TYPE_F32) {
            dst_t = (char *) dst_ddf;  // Direct F32 output
        } else {
            dst_t = (char *) dst_temp.alloc(ne_dst);
            nbd2 /= sizeof(float) / sizeof(cuda_t);
            nbd3 /= sizeof(float) / sizeof(cuda_t);
        }
    } else {
        dst_t = (char *) dst_ddf;
        cu_compute_type = batched_mul_mat_traits<GGML_TYPE_F32>::compute_type;
        cu_data_type = batched_mul_mat_traits<GGML_TYPE_F32>::data_type;
        alpha = batched_mul_mat_traits<GGML_TYPE_F32>::get_alpha();
        beta = batched_mul_mat_traits<GGML_TYPE_F32>::get_beta();
    }

    GGML_ASSERT(ne12 % ne02 == 0);
    GGML_ASSERT(ne13 % ne03 == 0);

    // broadcast factors
    const int64_t r2 = ne12/ne02;
    const int64_t r3 = ne13/ne03;

    if (r2 == 1 && r3 == 1 && is_src0_cont_2 && is_src1_cont_2) {
        // with a [0, 2, 1, 3] perm. and ne02==1 the matrix strides need to be determined from dim 3:
        const int64_t sma = ne02 == 1 ? nb03/nb00 : nb02/nb00;
        const int64_t smb = ne12 == 1 ? s13       : s12;

        // there is no broadcast and src0, src1 are contiguous across dims 2, 3
        // use cublasGemmStridedBatchedEx
        CUBLAS_CHECK(
        cublasGemmStridedBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, src0_ptr, cu_data_type_a, nb01/nb00, sma,     // strideA
                       src1_ptr, cu_data_type_b, s11,       smb,     // strideB
                beta,     dst_t, cu_data_type,   ne0,       ne1*ne0, // strideC
                ne12*ne13,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    } else {
        // use cublasGemmBatchedEx
        const int64_t ne23 = ne12*ne13;

        ggml_cuda_pool_alloc<const void *> ptrs_src(ctx.pool(), 2*ne23);
        ggml_cuda_pool_alloc<      void *> ptrs_dst(ctx.pool(), 1*ne23);

        size_t src1_stride_size = sizeof(cuda_t);

        const int threads_x = 16;
        const int threads_y = 16;
        dim3 block_dims(threads_x, threads_y);

        dim3 grid_dims(
            (ne13 + threads_x - 1) / threads_x,
            (ne12 + threads_y - 1) / threads_y
        );
        k_compute_batched_ptrs<<<grid_dims, block_dims, 0, main_stream>>>(
                src0_ptr, src1_ptr, dst_t,
                ptrs_src.get(), ptrs_dst.get(),
                ne12, ne13,
                ne23,
                nb02, nb03,
                (src1->type == src0_type) ? nb12 : s12*src1_stride_size,
                (src1->type == src0_type) ? nb13 : s13*src1_stride_size,
                nbd2, nbd3,
                r2, r3);

        CUDA_CHECK(cudaGetLastError());

        CUBLAS_CHECK(
        cublasGemmBatchedEx(ctx.cublas_handle(), CUBLAS_OP_T, CUBLAS_OP_N,
                ne01, ne11, ne10,
                alpha, (const void **) (ptrs_src.get() + 0*ne23), cu_data_type_a, nb01/nb00,
                       (const void **) (ptrs_src.get() + 1*ne23), cu_data_type_b, s11,
                beta,  (      void **) (ptrs_dst.get() + 0*ne23), cu_data_type,   ne0,
                ne23,
                cu_compute_type,
                CUBLAS_GEMM_DEFAULT_TENSOR_OP));
    }

    // Convert output back to F32 if needed
    if (dst->op_params[0] == GGML_PREC_DEFAULT && cu_data_type != CUDA_R_32F) {
        const to_fp32_cuda_t to_fp32_cuda = ggml_get_to_fp32_cuda(traits::ggml_type_val);
        to_fp32_cuda(dst_temp.get(), dst_ddf, ne_dst, main_stream);
    }
}

static void ggml_cuda_mul_mat_batched_cublas(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    GGML_ASSERT(src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16 || src0->type == GGML_TYPE_F32);

    switch (src0->type) {
        case GGML_TYPE_F32:
            ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_F32>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_BF16:
            ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_BF16>(ctx, src0, src1, dst);
            break;
        case GGML_TYPE_F16:
            ggml_cuda_mul_mat_batched_cublas_impl<GGML_TYPE_F16>(ctx, src0, src1, dst);
            break;
        default:
            GGML_ABORT("Unsupported type");
    }
}

static bool ggml_cuda_should_fuse_mul_mat(const ggml_tensor * ffn_up,
                                          const ggml_tensor * ffn_gate,
                                          const ggml_tensor * glu,
                                          const ggml_tensor * ffn_up_bias = nullptr,
                                          const ggml_tensor * ffn_gate_bias = nullptr,
                                          const ggml_tensor * ffn_up_glu = nullptr,
                                          const ggml_tensor * ffn_gate_glu = nullptr) {
    const bool has_bias = ffn_up_bias != nullptr || ffn_gate_bias != nullptr;

    // Shape-only views are common between routed expert projections and GLU.
    // Keep validation anchored on the actual matmuls while allowing the GLU
    // to consume their equivalent reshape nodes.
    ffn_up_glu   = ffn_up_glu   ? ffn_up_glu   : ffn_up;
    ffn_gate_glu = ffn_gate_glu ? ffn_gate_glu : ffn_gate;

    if (has_bias && (!ffn_up_bias || !ffn_gate_bias)) {
        return false;
    }

    const bool is_mul_mat     = ffn_up->op == GGML_OP_MUL_MAT     && ffn_gate->op == GGML_OP_MUL_MAT     && glu->op == GGML_OP_GLU;
    const bool is_mul_mat_id  = ffn_up->op == GGML_OP_MUL_MAT_ID  && ffn_gate->op == GGML_OP_MUL_MAT_ID  && glu->op == GGML_OP_GLU;

    GGML_ASSERT(ffn_up && ffn_gate && glu);

    if (!is_mul_mat && !is_mul_mat_id) {
        return false;
    }

    const ggml_op expected_bias_op = is_mul_mat ? GGML_OP_ADD : GGML_OP_ADD_ID;

    if (has_bias) {
        if (ffn_up_bias->op != expected_bias_op || ffn_gate_bias->op != expected_bias_op) {
            return false;
        }

        if (glu->src[0] != ffn_gate_bias || glu->src[1] != ffn_up_bias) {
            return false;
        }

        if (expected_bias_op == GGML_OP_ADD) {
            const bool up_has_mul   = ffn_up_bias->src[0] == ffn_up || ffn_up_bias->src[1] == ffn_up;
            const bool gate_has_mul = ffn_gate_bias->src[0] == ffn_gate || ffn_gate_bias->src[1] == ffn_gate;
            if (!up_has_mul || !gate_has_mul) {
                return false;
            }
        } else { // GGML_OP_ADD_ID
            if (ffn_up_bias->src[0] != ffn_up || ffn_gate_bias->src[0] != ffn_gate) {
                return false;
            }
            if (ffn_up_bias->src[2] != ffn_up->src[2] || ffn_gate_bias->src[2] != ffn_gate->src[2]) {
                return false;
            }
        }
    } else {
        if (glu->src[0] != ffn_gate_glu || glu->src[1] != ffn_up_glu) {
            return false;
        }
    }

    if (ffn_up->src[0]->type != ffn_gate->src[0]->type || !ggml_are_same_shape(ffn_up->src[0], ffn_gate->src[0]) ||
        !ggml_are_same_stride(ffn_up->src[0], ffn_gate->src[0])) {
        return false;
    }

    if (ffn_up->src[1] != ffn_gate->src[1]) {
        return false;
    }

    if (ffn_up->src[2] && (ffn_up->src[2] != ffn_gate->src[2])) {
        return false;
    }

    static constexpr std::array<ggml_glu_op, 4> valid_glu_ops = {
        GGML_GLU_OP_SWIGLU,
        GGML_GLU_OP_GEGLU,
        GGML_GLU_OP_SWIGLU_OAI,
        GGML_GLU_OP_SWIGLU_DS4,
    };

    if (std::find(valid_glu_ops.begin(), valid_glu_ops.end(), ggml_get_glu_op(glu)) == valid_glu_ops.end()) {
        return false;
    }

    if (const bool swapped = ggml_get_op_params_i32(glu, 1); swapped) {
        return false;
    }

    const bool split = ggml_backend_buft_is_cuda_split(ffn_up->src[0]->buffer->buft) ||
                       ggml_backend_buft_is_cuda_split(ffn_gate->src[0]->buffer->buft);

    //TODO: add support for fusion for split buffers
    if (split) {
        return false;
    }

    return true;
}

static int ggml_cuda_mmvq_max_ncols() {
    static const int configured = []() {
        const char * e = getenv("LUCE_MMVQ_MAX_NCOLS");
        const int v = e ? atoi(e) : 3;
        return v > 0 ? v : MMVQ_MAX_BATCH_SIZE;
    }();
    if (ggml_cuda_mmvq_batch_invariant_enabled) {
        return MMVQ_MAX_BATCH_SIZE;
    }
    return ggml_cuda_mmvq_max_ncols_override > 0
        ? ggml_cuda_mmvq_max_ncols_override : configured;
}

static bool ggml_cuda_should_fuse_mul_mat_vec_f(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;

    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    bool use_mul_mat_vec_f =
        (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16) &&
        src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

    const int cc      = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    use_mul_mat_vec_f = use_mul_mat_vec_f && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, is_mul_mat_id ? src1->ne[2] : src1->ne[1]);

    const bool split = ggml_backend_buft_is_cuda_split(src0->buffer->buft) ||
                       ggml_backend_buft_is_cuda_split(src1->buffer->buft);

    //TODO: add support for fusion for split buffers
    if (split) {
        return false;
    }

    //we only support fusion for ncols_dst = 1
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }

    if (tensor->op == GGML_OP_MUL_MAT_ID && dst->ne[2] != 1) {
        return false;
    }


    return use_mul_mat_vec_f;
}

static inline void ggml_cuda_set_fusion_glu_params(ggml_cuda_mm_fusion_args_host & fusion_data, const ggml_tensor * glu) {
    fusion_data.glu_op     = ggml_get_glu_op(glu);
    fusion_data.glu_param0 = ggml_get_op_params_f32(glu, 2);
    fusion_data.glu_param1 = ggml_get_op_params_f32(glu, 3);
}

static bool ggml_cuda_should_fuse_mul_mat_vec_q(const ggml_tensor * tensor) {
    ggml_tensor *       src0 = tensor->src[0];
    ggml_tensor *       src1 = tensor->src[1];
    const ggml_tensor * dst  = tensor;
    const bool is_mul_mat_id = tensor->op == GGML_OP_MUL_MAT_ID;

    const bool bad_padding_clear = ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                                   ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) &&
                                   src0->view_src;

    const int64_t ncols_dst = is_mul_mat_id ? dst->ne[2] : src1->ne[1];
    // MXFP8 has its own matvec (ggml_cuda_mxfp8_mul_mat_vec); MMVQ has no kernel for it.
    bool use_mul_mat_vec_q = ggml_is_quantized(src0->type) && src0->type != GGML_TYPE_MXFP8 && !bad_padding_clear &&
                             src1->type == GGML_TYPE_F32 &&
                             dst->type == GGML_TYPE_F32 &&
                             ncols_dst <= (is_mul_mat_id ? MMVQ_MAX_MOE_BATCH_SIZE : MMVQ_MAX_BATCH_SIZE);
#ifdef ROCMFP2_AFFINE
    // The affine MMVQ dot includes the offset correction in vecdotq.cuh.
    // Keep the conservative dequantize fallback unless explicitly enabled.
    if (src0->type == GGML_TYPE_Q2_0_ROCMFP2 &&
        std::getenv("LUCE_CUDA_MMVQ_FP2_AFFINE") == nullptr) {
        use_mul_mat_vec_q = false;
    }
#endif // ROCMFP2_AFFINE

    // fusion is not universally faster on Pascal
    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (is_mul_mat_id && ggml_cuda_mmvq_mmid_grouped_enabled(
            src0->type, cc, dst->ne[2], dst->ne[1]*dst->ne[2])) {
        return false;
    }
    if (cc <= GGML_CUDA_CC_PASCAL) {
        return false;
    }
    if (is_mul_mat_id) {
        const int mmvq_mmid_max = get_mmvq_mmid_max_batch(src0->type, cc);
        if (dst->ne[2] > mmvq_mmid_max) {
            return false;
        }
    }
    if (tensor->op == GGML_OP_MUL_MAT && dst->ne[1] != 1) {
        return false;
    }
    const bool split = ggml_backend_buft_is_cuda_split(src0->buffer->buft) ||
                       ggml_backend_buft_is_cuda_split(src1->buffer->buft);

    //TODO: add support for fusion for split buffers
    if (split) {
        return false;
    }

    return use_mul_mat_vec_q;
}

// Execute an unbiased gate/up GLU while retaining the caller's existing
// output tensors. Vector kernels write the GLU directly. Large routed-expert
// MMQ keeps both ordinary matmul writes (and therefore numerical behavior),
// but shares the identical ids sort and F32->Q8 activation quantization.
// Whether the DeepSeek4 mix-qtype (105/106) fused gate/up+SwiGLU path may run for this
// triple. Deliberately NOT static: the dispatcher below is, and a graph-level test cannot
// tell "correctly refused to fuse" from "fused and happened to be right", so the negative
// cases are only testable if the predicate itself is reachable. One definition, two callers.
//
// direct_layout is passed in rather than recomputed so this cannot drift from the value the
// sibling vector-fusion paths are gated on.
bool ggml_cuda_ds4_mix_glu_fusable(
        const ggml_tensor * gate,
        const ggml_tensor * up,
        const ggml_tensor * glu,
        bool direct_layout) {
    if (!direct_layout || !gate || !up || !glu) {
        return false;
    }
    const ggml_tensor * src0 = up->src[0];
    const ggml_tensor * src1 = up->src[1];
    const ggml_tensor * ids  = up->src[2];
    if (!src0 || !src1 || !ids || !gate->src[0]) {
        return false;
    }
    // Both halves must be the SAME mul_mat_id shape over the same activations and the same
    // routing ids. Matching weight types alone would let two unrelated mul_mat_ids fuse,
    // reading one expert's rows under the other's routing.
    if (up->op != GGML_OP_MUL_MAT_ID || gate->op != GGML_OP_MUL_MAT_ID) {
        return false;
    }
    if (gate->src[1] != src1 || gate->src[2] != ids) {
        return false;
    }
    if (gate->src[0]->type != src0->type) {
        return false;
    }
    if (ggml_get_glu_op(glu) != GGML_GLU_OP_SWIGLU_DS4) {
        return false;
    }
    if (src1->type != GGML_TYPE_F32 || glu->type != GGML_TYPE_F32 ||
        ids->type != GGML_TYPE_I32) {
        return false;
    }
    return src0->type == GGML_TYPE_Q2_1_ROCMFP2_MIX ||
           src0->type == GGML_TYPE_Q3_1_ROCMFP3_MIX;
}

static bool ggml_cuda_try_fuse_mul_mat_glu(
        ggml_backend_cuda_context & ctx,
        ggml_tensor * gate,
        ggml_tensor * up,
        ggml_tensor * glu) {
    const ggml_tensor * src0 = up->src[0];
    const ggml_tensor * src1 = up->src[1];
    const ggml_tensor * ids  = up->src[2];

    // The fused kernels read F32 activations; q8_1 rows (an MoE owner's input
    // quantized on another device) take the unfused MMVQ dispatch.
    if (src1->type != GGML_TYPE_F32) {
        return false;
    }
#if defined(GGML_USE_HIP)
    if (ids && ggml_cuda_mmb_supported_glu(gate->src[0], up->src[0], src1, ids, glu)) {
        ggml_cuda_mul_mat_id_mmb_glu(ctx, gate->src[0], up->src[0], src1, ids, glu);
        return true;
    }
#endif

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    if (ids && ggml_cuda_mmvq_mmid_grouped_enabled(
            src0->type, cc, up->ne[2], up->ne[1]*up->ne[2])) {
        return false;
    }

    // Vector fusion writes the final GLU tensor directly and indexes routing
    // ids from the matmul layout. A reshape that changes token/expert axes is
    // therefore not a shape-only detail for this kernel. MMQ below remains
    // safe because it materializes both matmul outputs and lets GLU consume
    // the original reshape nodes.
    const bool direct_vector_layout =
        ggml_are_same_shape(gate, glu->src[0]) &&
        ggml_are_same_stride(gate, glu->src[0]) &&
        ggml_are_same_shape(up, glu->src[1]) &&
        ggml_are_same_stride(up, glu->src[1]);

    // ---- DeepSeek4 mix qtypes (105/106) --------------------------------------------------
    // These cannot go through mul_mat_vec_q at all: get_mmvq_mmid_max_batch returns 0 for them
    // because their learned per-expert codebooks live in a side registry that the mmvq kernels
    // know nothing about. So they were the only expert types paying the UNFUSED shape -- two
    // mul_mat_id launches plus a separate swiglu_ds4 pass -- which the profile measured as
    // 30100 launches against qtype 107's 15050, and ~102% of the observed 4.6% decode gap.
    //
    // Placed after direct_vector_layout and gated on it: this path writes straight into
    // glu->data and derives its strides from glu->nb, which is exactly the aliasing the
    // other direct vector fusions guard against. The guard postdates this kernel upstream,
    // and carrying the kernel forward without it would silently fuse a reshaped graph with
    // the wrong token/expert mapping.
    //
    // gate is validated as an operand, not just by weight type: a matching src0 type says
    // nothing about whether gate consumes the same activations and routing ids as up, and
    // fusing across two different mul_mat_ids would read one expert's rows with the other's
    // routing. Each launcher additionally returns false unless BOTH halves are registered,
    // so a partial registration keeps the correct unfused path.
    if (src1->ne[2] <= ggml_cuda_ds4_mix_mmv_max_tokens &&
            ggml_cuda_ds4_mix_glu_fusable(gate, up, glu, direct_vector_layout)) {
        const float limit = ggml_get_op_params_f32(glu, 2);
        // dst is the GLU tensor: the fused kernel writes the SwiGLU result straight there and
        // the two intermediates are never materialised.
        const int64_t ids_s0  = (int64_t) (ids->nb[0] / sizeof(int32_t));
        const int64_t ids_s1  = (int64_t) (ids->nb[1] / sizeof(int32_t));
        const int64_t src1_s1 = (int64_t) (src1->nb[1] / sizeof(float));
        const int64_t src1_s2 = (int64_t) (src1->nb[2] / sizeof(float));
        const int64_t dst_s1  = (int64_t) (glu->nb[1] / sizeof(float));
        const int64_t dst_s2  = (int64_t) (glu->nb[2] / sizeof(float));
        const int in  = (int) src0->ne[0];
        const int out = (int) src0->ne[1];
        const int n_expert_used = (int) ids->ne[0];
        const int n_tokens = (int) src1->ne[2];
        const int ne11     = (int) src1->ne[1];

        if (src0->type == GGML_TYPE_Q2_1_ROCMFP2_MIX
                && ggml_cuda_rocmfp2_mix_mul_mat_id_glu(
                    src0->data, gate->src[0]->data,
                    (const float *) src1->data, (const int32_t *) ids->data,
                    (float *) glu->data, in, out, n_expert_used, n_tokens, ne11,
                    ids_s0, ids_s1, src1_s1, src1_s2, dst_s1, dst_s2, limit, ctx.stream())) {
            return true;
        }
        if (src0->type == GGML_TYPE_Q3_1_ROCMFP3_MIX
                && ggml_cuda_rocmfp3_mix_mul_mat_id_glu(
                    src0->data, gate->src[0]->data,
                    (const float *) src1->data, (const int32_t *) ids->data,
                    (float *) glu->data, in, out, n_expert_used, n_tokens, ne11,
                    ids_s0, ids_s1, src1_s1, src1_s2, dst_s1, dst_s2, limit, ctx.stream())) {
            return true;
        }
    }

    if (direct_vector_layout && ggml_cuda_should_fuse_mul_mat_vec_f(up)) {
        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.gate = gate->src[0];
        ggml_cuda_set_fusion_glu_params(fusion_data, glu);
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, glu, &fusion_data);
        return true;
    }

    // RDNA4 Q8_0 gate/up pairs at several columns (the cluster shared expert in
    // a verify): one launch reads both matrices and writes the SwiGLU-DS4.
    if (!ids && direct_vector_layout && src1->ne[1] <= ggml_cuda_mmvq_max_ncols() &&
        !ggml_backend_buft_is_cuda_split(src0->buffer->buft) &&
        !ggml_backend_buft_is_cuda_split(gate->src[0]->buffer->buft) &&
        ggml_cuda_mmvq_rdna4_glu_pair(gate, up, glu)) {
        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.gate = gate->src[0];
        ggml_cuda_set_fusion_glu_params(fusion_data, glu);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, glu, &fusion_data);
        return true;
    }

    if (direct_vector_layout && ggml_cuda_should_fuse_mul_mat_vec_q(up)) {
        ggml_cuda_mm_fusion_args_host fusion_data{};
        fusion_data.gate = gate->src[0];
        ggml_cuda_set_fusion_glu_params(fusion_data, glu);
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, glu, &fusion_data);
        return true;
    }

    if (ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_DS4) {
#if defined(GGML_USE_HIP)
        // Preserve the ordinary projections' requested BF16 MMB arithmetic.
        // Paired MMQ would bypass their dispatch and quantize activations.
        if (ids &&
            (ggml_cuda_mmb_supported_mmid(up->src[0], src1, ids, up) ||
             ggml_cuda_mmb_supported_mmid(gate->src[0], src1, ids, gate))) {
            return false;
        }
#endif
        if (!ids && (ggml_mul_mat_is_grouped_src(up) ||
                     ggml_mul_mat_is_grouped_src(gate))) {
            return false;
        }

        const ggml_tensor * weights[] = { up->src[0], gate->src[0] };
        for (const ggml_tensor * weight : weights) {
            const bool bad_padding_clear =
                ggml_backend_buffer_get_usage(weight->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                ggml_nbytes(weight) != ggml_backend_buffer_get_alloc_size(weight->buffer, weight) &&
                weight->view_src;
            if (bad_padding_clear) {
                return false;
            }
        }

        const int64_t ncols = ids ? src1->ne[2] : src1->ne[1];
        // Sharing activation quantization must not change the ordinary
        // dispatch's arithmetic. Dense multi-column MMVQ takes precedence
        // over MMQ even though direct GLU fusion only supports one column.
        if (!ids && ncols <= ggml_cuda_mmvq_max_ncols()) {
            return false;
        }
#ifdef GGML_CUDA_FORCE_CUBLAS
        // The global force-cuBLAS policy is authoritative over this RDNA 3.5 default.
        constexpr bool default_ds4_mix_gate_up_mmq = false;
#else
        const bool default_ds4_mix_gate_up_mmq =
            src0->type == GGML_TYPE_Q2_1_ROCMFP2_MIX &&
            ids != nullptr &&
            GGML_CUDA_CC_IS_RDNA3_5(cc) &&
            ggml_cuda_mixed_mmq_enabled(up, true) &&
            ggml_cuda_mixed_mmq_enabled(gate, true);
#endif
        if ((default_ds4_mix_gate_up_mmq ||
             ggml_cuda_should_use_mmq(
                 up, cc, ncols,
                 ids ? src0->ne[2] : /*n_experts=*/0)) &&
            ggml_mul_mat_get_mixed_mmq(up) == ggml_mul_mat_get_mixed_mmq(gate) &&
            !(ggml_cuda_mmvq_max_ncols_override > 0 &&
              ncols <= ggml_cuda_mmvq_max_ncols_override)) {
            // RDNA3.5 prefill: ROCmFP2/FP3 MIX experts on the F16 WMMA GEMM
            // (mix-wmma-moe.cu). When the GLU reads exactly this gate/up
            // pair, SwiGLU-DS4 runs in the up launch's epilogue.
            static const bool wmma_glu = [] {
                const char * v = std::getenv("LUCE_MIX_WMMA_GLU");
                return !(v && v[0] == '0');
            }();
            // The pair launches assume one weight type and shape; any other
            // pair stays on MMQ.
            const bool wmma = ids && up->src[0]->type == gate->src[0]->type &&
                ggml_are_same_shape(up->src[0], gate->src[0]) &&
                ggml_cuda_mix_wmma_moe_enabled(up->src[0], src1, ids, ncols, cc);
            if (wmma && wmma_glu &&
                glu->op == GGML_OP_GLU && ggml_get_glu_op(glu) == GGML_GLU_OP_SWIGLU_DS4 &&
                glu->src[0] && glu->src[1] && glu->src[0]->data == gate->data && glu->src[1]->data == up->data &&
                ggml_is_contiguous(glu->src[0]) && ggml_is_contiguous(glu->src[1]) &&
                ggml_nelements(glu->src[0]) == ggml_nelements(gate) && ggml_is_contiguous(glu) &&
                ggml_are_same_shape(glu, gate) && ggml_are_same_stride(glu, gate)) {
                ggml_cuda_mix_wmma_moe_pair_glu(ctx, up->src[0], gate->src[0], src1, ids, gate, glu,
                                                ggml_get_op_params_f32(glu, 2));
                return true;
            }
            if (wmma) {
                ggml_cuda_mix_wmma_moe_pair(ctx, up->src[0], gate->src[0], src1, ids, up, gate);
            } else {
                ggml_cuda_mul_mat_q_pair(
                    ctx, up->src[0], gate->src[0], src1, ids, up, gate);
            }
            ggml_cuda_op_swiglu_ds4(ctx, glu);
            return true;
        }
    }

    return false;
}

#if defined(GGML_USE_HIP)
// Qualified mode-5 shapes; other shapes keep MMB.
static bool ggml_cuda_mmb_cublas_shape_ok(const ggml_tensor * w) {
    return ggml_cuda_qwen4exp_enabled() && w->ne[2] == 1 && w->ne[3] == 1 &&
        ((w->ne[0] == 2560 && (w->ne[1] == 10240 || w->ne[1] == 6144 || w->ne[1] == 12288)) ||
         (w->ne[0] == 6144 && w->ne[1] == 2560) ||
         (w->ne[0] == 10240 && w->ne[1] == 320) || (w->ne[0] == 320 && w->ne[1] == 10240));
}

// The BF16 shadow of src0 when ggml_cuda_mul_mat runs the product as a BF16
// cuBLAS GEMM on it (qualified qwen4exp shapes), else null.
static const void * ggml_cuda_mul_mat_bf16_shadow(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ggml_cuda_qwen4exp_enabled() || ggml_backend_buft_is_cuda_split(src0->buffer->buft) ||
        ggml_mul_mat_is_grouped_src(dst) || src0->ne[2] != 1 || src0->ne[3] != 1 ||
        (src0->type != GGML_TYPE_IQ4_NL && src0->type != GGML_TYPE_Q6_K && src0->type != GGML_TYPE_Q5_K) ||
        src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(src0) || !ggml_is_contiguous(src1) ||
        !ggml_cuda_mmb_cublas_shape_ok(src0) || src1->ne[1] * src1->ne[2] * src1->ne[3] < 512) {
        return nullptr;
    }
    return ggml_cuda_mmb_shadow_ptr(src0);
}
#endif // defined(GGML_USE_HIP)

// If src0 is a temporary compute buffer it may have some padding that needs to be cleared for mul_mat_vec_q or mul_mat_q.
// But if src0 is also a view of another tensor then this cannot be done safely because it may overwrite valid tensor data.
// Therefore, in such cases use cuBLAS.
static bool ggml_cuda_src0_bad_padding_clear(const ggml_tensor * src0) {
    return ggml_backend_buffer_get_usage(src0->buffer) == GGML_BACKEND_BUFFER_USAGE_COMPUTE
        && ggml_nbytes(src0) != ggml_backend_buffer_get_alloc_size(src0->buffer, src0) && src0->view_src;
}

// Whether ggml_cuda_mul_mat may run this product on MMVQ, before a device
// chooses between MMVQ and MMQ (ggml_cuda_mul_mat_prefers_mmq). The mix
// qtypes have no generic MMVQ path because their per-expert codebooks live in
// an out-of-band registry, and MXFP8 has its own matvec.
static bool ggml_cuda_mul_mat_vec_q_eligible(const ggml_tensor * src0, const ggml_tensor * src1, const ggml_tensor * dst) {
    if (!ggml_is_quantized(src0->type) || src0->type == GGML_TYPE_MXFP8 ||
        src0->type == GGML_TYPE_Q3_1_ROCMFP3_MIX || src0->type == GGML_TYPE_Q2_1_ROCMFP2_MIX ||
        ggml_cuda_src0_bad_padding_clear(src0) || src1->type != GGML_TYPE_F32 || dst->type != GGML_TYPE_F32 ||
        // Tuning thresholds cannot enlarge the selected kernel's launch capacity.
        src1->ne[1] > ggml_cuda_mmvq_max_ncols() ||
        src1->ne[1] > get_mmvq_dense_max_batch(
            src0->type, ggml_cuda_info().devices[ggml_cuda_get_device()].cc)) {
        return false;
    }
#ifdef ROCMFP2_AFFINE
    // The affine MMVQ dot carries the offset correction (vecdotq.cuh); it
    // stays behind its A/B switch.
    if (src0->type == GGML_TYPE_Q2_0_ROCMFP2 && std::getenv("LUCE_CUDA_MMVQ_FP2_AFFINE") == nullptr) {
        return false;
    }
#endif // ROCMFP2_AFFINE
    return true;
}

// Rows from which RDNA4 runs a Q4_K product of two or more columns on MMQ:
// MMQ streams such tall matrices faster than MMVQ, which keeps shorter ones.
#define GGML_CUDA_RDNA4_Q4_K_MMQ_MIN_ROWS 2048

// Whether a product that both MMVQ and MMQ can run takes MMQ on device cc.
static bool ggml_cuda_mul_mat_prefers_mmq(const ggml_tensor * src0, const ggml_tensor * src1, const int cc) {
    return src0->type == GGML_TYPE_Q4_K && GGML_CUDA_CC_IS_RDNA4(cc) && src1->ne[1] > 1 &&
           src0->ne[1] >= GGML_CUDA_RDNA4_Q4_K_MMQ_MIN_ROWS;
}

static void ggml_cuda_mul_mat(ggml_backend_cuda_context & ctx, const ggml_tensor * src0, const ggml_tensor * src1, ggml_tensor * dst) {
    const bool split = ggml_backend_buft_is_cuda_split(src0->buffer->buft);
    const bool grouped_src = ggml_mul_mat_is_grouped_src(dst);
#if defined(GGML_USE_HIP)
    if (dst->op_params[GGML_DS41_MXFP8_HILO_PARAM]) {
        GGML_ASSERT(!split && ggml_cuda_ds41_mxfp8_hilo_supported(dst, ctx.device));
        ggml_cuda_ds41_mxfp8_hilo(ctx, dst);
        return;
    }
#endif
#if defined(GGML_HIP_DS4V_VISION)
    if (!split && !grouped_src && ggml_cuda_hc_f32_lt(ctx,src0,src1,dst)) return;
    if (!split && !grouped_src && ggml_cuda_f16_lt(ctx,src0,src1,dst)) return;
#endif
    if (src0->type == GGML_TYPE_MXFP8) {
        // Native FP8 dense weights, decoded exactly. Up to 8 columns the register-decode
        // GEMV takes F32 activations (decode and verify); wider batches dequantize the
        // weights to BF16 (exact) and round the activations to BF16 for a BF16 GEMM with
        // F32 accumulation (prefill), or fall back to F32 SGEMM without BF16 support.
        GGML_ASSERT(!split && "MXFP8 does not support split buffers");
        GGML_ASSERT(!grouped_src && "MXFP8 has no grouped-source path");
        if (ggml_cuda_mxfp8_mul_mat_vec_supported(src0, src1, dst)) {
            ggml_cuda_mxfp8_mul_mat_vec(src0, src1, dst, ctx.stream());
        } else {
            ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_cublas, nullptr);
        }
        return;
    }

#if defined(GGML_USE_HIP)
    {
        const void * sh = ggml_cuda_mul_mat_bf16_shadow(src0, src1, dst);
        if (sh) {
            ggml_tensor tmp = *src0;
            tmp.type = GGML_TYPE_BF16;
            tmp.data = const_cast<void *>(sh);
            tmp.nb[0] = sizeof(uint16_t);
            tmp.nb[1] = sizeof(uint16_t) * src0->ne[0];
            tmp.nb[2] = tmp.nb[1] * src0->ne[1];
            tmp.nb[3] = tmp.nb[2] * src0->ne[2];
            // A bf16-only src1 already holds its bf16 form; hand it to cuBLAS as bf16.
            const uint16_t * xb = ggml_cuda_mmb_bf16_src(src1);
            ggml_tensor tmp1 = *src1;
            const ggml_tensor * s1 = src1;
            if (xb) {
                tmp1.type = GGML_TYPE_BF16;
                tmp1.data = const_cast<uint16_t *>(xb);
                tmp1.nb[0] = sizeof(uint16_t);
                tmp1.nb[1] = sizeof(uint16_t) * src1->ne[0];
                tmp1.nb[2] = tmp1.nb[1] * src1->ne[1];
                tmp1.nb[3] = tmp1.nb[2] * src1->ne[2];
                s1 = &tmp1;
            }
            ggml_cuda_op_mul_mat(ctx, &tmp, s1, dst, ggml_cuda_op_mul_mat_cublas, nullptr);
            return;
        }
    }
#endif // defined(GGML_USE_HIP)

    const bool bad_padding_clear = ggml_cuda_src0_bad_padding_clear(src0);

    bool use_mul_mat_vec_f = (src0->type == GGML_TYPE_F32 || src0->type == GGML_TYPE_F16 || src0->type == GGML_TYPE_BF16)
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;
    bool use_mul_mat_f     = !ggml_is_quantized(src0->type)
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;
    // LUCE_MMVQ_MAX_NCOLS: MMVQ ncols ceiling for plain mul_mat; above it MMQ
    // takes small multi-token batches (spec-decode verify widths). Default 3:
    // measured crossover on sm_86 (RTX 3090, Q4_K_M/Q6_K dense GEMVs) — MMVQ
    // wins at ncols<=3, MMQ wins at 4-8 (laguna w6 chain 199->237 tok/s,
    // qwen3.6 chain 127->137). Override via env for other hardware.
    const int luce_mmvq_max_ncols = ggml_cuda_mmvq_max_ncols();
    // The mix qtypes have no generic MMVQ path because their per-expert
    // codebooks live in an out-of-band registry. Decode uses the dedicated
    // fused kernels below. Approximate prefill modes can select their
    // registry-aware MMQ loaders; otherwise should_use_mmq rejects them and
    // they retain the exact dequantize->cuBLAS fallback.
    const bool is_rocmfp3_mix = src0->type == GGML_TYPE_Q3_1_ROCMFP3_MIX;
    const bool is_rocmfp2_mix = src0->type == GGML_TYPE_Q2_1_ROCMFP2_MIX;
    const bool is_mix_qtype    = is_rocmfp3_mix || is_rocmfp2_mix;
    bool use_mul_mat_vec_q = ggml_cuda_mul_mat_vec_q_eligible(src0, src1, dst);
    bool use_mul_mat_q     = ggml_is_quantized(src0->type) && !bad_padding_clear
        && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32;

#ifdef ROCMFP2_AFFINE
    // Both MMVQ and MMQ carry the affine offset correction. Keep ordinary
    // (non-fused) MMQ behind a second A/B switch: it is numerically correct on
    // gfx1100, but the small per-expert down projections regress model prefill
    // throughput. The phase-scoped master switch still enables the qualified
    // paired gate/up fusion independently.
    if (src0->type == GGML_TYPE_Q2_0_ROCMFP2) {
        if (std::getenv("LUCE_CUDA_MMQ_FP2_AFFINE") == nullptr ||
            std::getenv("LUCE_CUDA_MMQ_FP2_AFFINE_GENERAL") == nullptr) {
            use_mul_mat_q = false;
        }
    }
#endif // ROCMFP2_AFFINE

    bool any_gpus_with_slow_fp16 = false;

    if (split) {
        ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *) src0->buffer->buft->context;
        auto & tensor_split = buft_ctx->tensor_split;
        for (int id = 0; id < ggml_backend_cuda_get_device_count(); ++id) {
            // skip devices that are not going to do any work:
            if (tensor_split[id] >= (id + 1 < ggml_backend_cuda_get_device_count() ? tensor_split[id + 1] : 1.0f)) {
                continue;
            }

            const int cc            = ggml_cuda_info().devices[id].cc;
            const int warp_size     = ggml_cuda_info().devices[id].warp_size;
            use_mul_mat_vec_q       = use_mul_mat_vec_q && src1->ne[1] <= get_mmvq_dense_max_batch(src0->type, cc);
            use_mul_mat_q           = use_mul_mat_q             && ggml_cuda_should_use_mmq(dst, cc, src1->ne[1], /*n_experts=*/0);
            use_mul_mat_f           = use_mul_mat_f             && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[1], /*mul_mat_id=*/false);
            use_mul_mat_vec_f       = use_mul_mat_vec_f         && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, src1->ne[1]);
            any_gpus_with_slow_fp16 = any_gpus_with_slow_fp16   || !fast_fp16_hardware_available(cc);
        }
    } else {
        const int cc            = ggml_cuda_info().devices[ctx.device].cc;
        const int warp_size     = ggml_cuda_info().devices[ctx.device].warp_size;
        use_mul_mat_vec_q       = use_mul_mat_vec_q && src1->ne[1] <= get_mmvq_dense_max_batch(src0->type, cc);
        use_mul_mat_q           = use_mul_mat_q             && ggml_cuda_should_use_mmq(dst, cc, src1->ne[1], /*n_experts=*/0);
        use_mul_mat_f           = use_mul_mat_f             && ggml_cuda_should_use_mmf(src0->type, cc, warp_size, src0->ne, src0->nb, src1->ne[1], /*mul_mat_id=*/false);
        use_mul_mat_vec_f       = use_mul_mat_vec_f         && ggml_cuda_should_use_mmvf(src0->type, cc, src0->ne, src0->nb, src1->ne[1]);
        any_gpus_with_slow_fp16 = any_gpus_with_slow_fp16   || !fast_fp16_hardware_available(cc);
        if (use_mul_mat_vec_q && use_mul_mat_q && ggml_cuda_mul_mat_prefers_mmq(src0, src1, cc)) {
            use_mul_mat_vec_q = false;
        }
    }

    // debug helpers
    //printf("src0: %8d %8d %8d %8d\n", src0->ne[0], src0->ne[1], src0->ne[2], src0->ne[3]);
    //printf("      %8d %8d %8d %8d\n", src0->nb[0], src0->nb[1], src0->nb[2], src0->nb[3]);
    //printf("src1: %8d %8d %8d %8d\n", src1->ne[0], src1->ne[1], src1->ne[2], src1->ne[3]);
    //printf("      %8d %8d %8d %8d\n", src1->nb[0], src1->nb[1], src1->nb[2], src1->nb[3]);
    //printf("src0 is contiguous %d, transposed %d, type = %s, name = %s\n", ggml_is_contiguous(src0), ggml_is_transposed(src0), ggml_type_name(src0->type), src0->name);
    //printf("src1 is contiguous %d, transposed %d, type = %s, name = %s\n", ggml_is_contiguous(src1), ggml_is_transposed(src1), ggml_type_name(src1->type), src1->name);

    //TODO update for generic tensor parallelism
    const int cc                 = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    bool use_batched_cublas_f16  = src0->type == GGML_TYPE_F16 && (src1->type == GGML_TYPE_F16 || !any_gpus_with_slow_fp16);
    bool use_batched_cublas_bf16 = src0->type == GGML_TYPE_BF16 && bf16_mma_hardware_available(cc);
    bool use_batched_cublas_f32  = src0->type == GGML_TYPE_F32;

    // qtype-105 fused MMVQ decode path: for batch-1 (decode) matvecs, decode the
    // quantized blocks inline instead of the dequantize->cuBLAS round-trip. This
    // catches the mul_mat_id per-expert slices (which re-enter here with a 105
    // src0 slice + f32 sorted tokens). Larger batches (prefill) fall through to
    // the dequant fallback. Returns false (=> fall through) if unregistered.
    // LUCE_MIX_FUSED=0 forces the dequant->cuBLAS fallback (A/B against the
    // fused path on the same binary). Default on.
    static const bool mix_fused_on = []() {
        const char * e = getenv("LUCE_MIX_FUSED");
        return e ? atoi(e) != 0 : true;
    }();
    if (mix_fused_on && is_rocmfp3_mix && !split
            && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
            && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && src1->ne[2] == 1 && src1->ne[3] == 1
            && src1->ne[1] <= luce_mmvq_max_ncols) {
        if (ggml_cuda_rocmfp3_mix_mul_mat_vec(
                src0->data, (const float *) src1->data, (float *) dst->data,
                (int) src0->ne[0], (int) src0->ne[1], (int) src1->ne[1],
                (int64_t) (src1->nb[1] / sizeof(float)),
                (int64_t) (dst->nb[1] / sizeof(float)), ctx.stream())) {
            return;
        }
    }

    if (mix_fused_on && is_rocmfp2_mix && !split
            && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
            && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && src1->ne[2] == 1 && src1->ne[3] == 1
            && src1->ne[1] <= luce_mmvq_max_ncols) {
        if (ggml_cuda_rocmfp2_mix_mul_mat_vec(
                src0->data, (const float *) src1->data, (float *) dst->data,
                (int) src0->ne[0], (int) src0->ne[1], (int) src1->ne[1],
                (int64_t) (src1->nb[1] / sizeof(float)),
                (int64_t) (dst->nb[1] / sizeof(float)), ctx.stream())) {
            return;
        }
    }

    // 3-D batched slice: the target's attn_output_a is reshaped to
    // [group_dim, n_lora_o, n_out_group] and mul_mat'd against a matching 3-D src1
    // (deepseek4_graph.cpp:2122), so src1->ne[2] > 1 and the two 2-D hooks above
    // reject it on `src1->ne[2] == 1`. Falling through is not neutral: for a mix
    // qtype the generic chain ends at dequant->cuBLAS, which reads the blocks, writes
    // a full f16 copy, then reads that back -- MORE bytes than the f16 weight it
    // replaced. This is ~31% of the attention weight read, so it has to be handled
    // rather than merely allowed.
    //
    // ne[1] is the token count here (not a column batch), so no ncols cap applies:
    // the kernel gives each (row, token, slice) its own warp exactly as the MoE path
    // does. src0->ne[2] must equal src1->ne[2]; anything else is not this pattern.
    if (mix_fused_on && is_mix_qtype && !split
            && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
            && ggml_is_contiguous(src1) && ggml_is_contiguous(dst)
            && src1->ne[3] == 1 && src0->ne[3] == 1
            && src1->ne[2] > 1 && src0->ne[2] == src1->ne[2]) {
        const int    nslices = (int) src0->ne[2];
        const int    ntokens = (int) src1->ne[1];
        // ne[1] is the token dim and ne[2] the slice dim, so nb[1]/nb[2] are the TOKEN
        // and SLICE strides. The callee names its parameters accordingly; do not reorder.
        const int64_t s1_tok = (int64_t) (src1->nb[1] / sizeof(float));
        const int64_t s1_sl  = (int64_t) (src1->nb[2] / sizeof(float));
        const int64_t d_tok  = (int64_t) (dst->nb[1]  / sizeof(float));
        const int64_t d_sl   = (int64_t) (dst->nb[2]  / sizeof(float));
        const bool handled = is_rocmfp3_mix
            ? ggml_cuda_rocmfp3_mix_mul_mat_vec_3d(
                  src0->data, (const float *) src1->data, (float *) dst->data,
                  (int) src0->ne[0], (int) src0->ne[1], nslices, ntokens,
                  s1_tok, s1_sl, d_tok, d_sl, ctx.stream())
            : ggml_cuda_rocmfp2_mix_mul_mat_vec_3d(
                  src0->data, (const float *) src1->data, (float *) dst->data,
                  (int) src0->ne[0], (int) src0->ne[1], nslices, ntokens,
                  s1_tok, s1_sl, d_tok, d_sl, ctx.stream());
        if (handled) {
            return;
        }
    }

    if (grouped_src) {
        // Only MMQ's grouped activation quantizer understands the physical
        // [K/group,N,group] source layout.
        GGML_ASSERT(!split);
        GGML_ASSERT(use_mul_mat_q);
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
    } else if (!split && use_mul_mat_vec_f) {
        // the custom F16 vector kernel can be used over batched cuBLAS GEMM
        // but this is only faster for GPUs without tensor cores or with a thin src0 matrix (particularly KQV in attention)
        ggml_cuda_mul_mat_vec_f(ctx, src0, src1, nullptr, dst);
    } else if (!split && use_mul_mat_f) {
        ggml_cuda_mul_mat_f(ctx, src0, src1, nullptr, dst);
    } else if (!split && use_mul_mat_vec_q) {
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, dst);
#if defined(GGML_USE_HIP)
    } else if (!split && ggml_cuda_mmb_supported_mm(src0, src1, dst)) {
        ggml_cuda_mul_mat_mmb(ctx, src0, src1, dst);
#endif // defined(GGML_USE_HIP)
    } else if (!split && use_mul_mat_q) {
        ggml_cuda_mul_mat_q(ctx, src0, src1, nullptr, dst);
    } else if (!split && (use_batched_cublas_f16 || use_batched_cublas_bf16 || use_batched_cublas_f32)
        && !ggml_is_transposed(src0) && !ggml_is_transposed(src1) && src1->ne[2]*src1->ne[3] > 1) {
        // general KQ + KQV multi-batch without FlashAttention
        ggml_cuda_mul_mat_batched_cublas(ctx, src0, src1, dst);
    } else if (use_mul_mat_vec_f) {
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_vec_f, nullptr);
    } else if (use_mul_mat_vec_q) {
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_vec_q, quantize_row_q8_1_cuda);
    } else if (use_mul_mat_q) {
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_q, quantize_mmq_q8_1_cuda);
    } else {
        ggml_cuda_op_mul_mat(ctx, src0, src1, dst, ggml_cuda_op_mul_mat_cublas, nullptr);
    }
}

static void ggml_cuda_mul_mat_id(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const ggml_tensor * src0 = dst->src[0];
    const ggml_tensor * src1 = dst->src[1];
    const ggml_tensor * ids  = dst->src[2];

    GGML_ASSERT(src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_Q8_1);
    GGML_ASSERT(dst->type  == GGML_TYPE_F32);
    GGML_ASSERT(!ggml_backend_buft_is_cuda_split(src0->buffer->buft) && "mul_mat_id does not support split buffers");

    GGML_TENSOR_BINARY_OP_LOCALS

    const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
    static const bool mmid_telemetry = []() {
        const char * value = std::getenv("LUCE_MMID_TELEMETRY");
        return value != nullptr && std::strcmp(value, "0") != 0;
    }();
    const int mmvq_mmid_max = ggml_is_quantized(src0->type)
        ? get_mmvq_mmid_max_batch(src0->type, cc) : 0;
    const auto log_dispatch = [&](const char * path) {
        if (mmid_telemetry) {
            std::fprintf(stderr,
                "[dflash-mmid] event=dispatch name=%s type=%s ne11=%lld width=%lld pairs=%lld "
                "n_experts=%lld top_k=%lld mmvq_max=%d path=%s\n",
                dst->name, ggml_type_name(src0->type), (long long) ne11, (long long) ne2,
                (long long) (ids->ne[0]*ne2), (long long) ne02, (long long) ids->ne[0],
                mmvq_mmid_max, path);
        }
    };

    if (src1->type == GGML_TYPE_Q8_1) {
        // Activations already quantized into MMVQ's rows (by the main owner).
        GGML_ASSERT(ggml_is_quantized(src0->type) && ne2 <= mmvq_mmid_max);
        log_dispatch("mmvq-q8");
        ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
        return;
    }

    // qtype-105/106 fused routed-expert decode: run the whole
    // mul_mat_id on device with the routing ids read in-kernel, avoiding the
    // generic sort-based fallback below (which needs a host cudaStreamSynchronize
    // + id-sort that serialises decode and disables CUDA-graph capture of the
    // FFN subgraph). The kernel's grid.z is the token dimension, so it handles
    // both ordinary decode and the small speculative verification batch without
    // sorting or expanding the weights. Larger batches remain on the prefill path.
    // Kept in sync with the [TAG_MUL_MAT_ID_CUDA_GRAPHS] usability check below.
    if (src0->type == GGML_TYPE_Q3_1_ROCMFP3_MIX
            && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
            && ne12 <= ggml_cuda_ds4_mix_mmv_max_tokens
            && ggml_cuda_rocmfp3_mix_mul_mat_id(
                src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, (int) ne00, (int) ne01, (int) ids->ne[0],
                (int) ne12, (int) ne11,
                (int64_t) (ids->nb[0] / sizeof(int32_t)), (int64_t) (ids->nb[1] / sizeof(int32_t)),
                (int64_t) (nb11 / sizeof(float)), (int64_t) (nb12 / sizeof(float)),
                (int64_t) (nb1 / sizeof(float)), (int64_t) (nb2 / sizeof(float)),
                ctx.stream())) {
        return;
    }

    if (src0->type == GGML_TYPE_Q2_1_ROCMFP2_MIX
            && src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32
            && ne12 <= ggml_cuda_ds4_mix_mmv_max_tokens
            && ggml_cuda_rocmfp2_mix_mul_mat_id(
                src0->data, (const float *) src1->data, (const int32_t *) ids->data,
                (float *) dst->data, (int) ne00, (int) ne01, (int) ids->ne[0],
                (int) ne12, (int) ne11,
                (int64_t) (ids->nb[0] / sizeof(int32_t)), (int64_t) (ids->nb[1] / sizeof(int32_t)),
                (int64_t) (nb11 / sizeof(float)), (int64_t) (nb12 / sizeof(float)),
                (int64_t) (nb1 / sizeof(float)), (int64_t) (nb2 / sizeof(float)),
                ctx.stream())) {
        return;
    }

    // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
    if (src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32) {
        static_assert(MMVQ_MAX_BATCH_SIZE == MMVF_MAX_BATCH_SIZE);
        if (ne2 <= MMVQ_MAX_MOE_BATCH_SIZE) {
            if (ggml_is_quantized(src0->type)) {
                // Batch-invariant mode (DS4.1 verification) keeps every small batch on MMVQ, whose per-token
                // single-column path reproduces decode exactly; MMQ would reduce in another order. Types with no
                // MMVQ case at all (mmvq_mmid_max == 0, the mix formats) keep their own dispatch below.
                if (ne2 <= mmvq_mmid_max || (ggml_cuda_mmvq_batch_invariant_enabled && mmvq_mmid_max > 0)) {
                    log_dispatch("mmvq");
                    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, ids, dst);
                    return;
                }
            } else {
                if (ne2 <= MMVF_MAX_BATCH_SIZE && GGML_CUDA_CC_IS_AMD(cc)) {
                    log_dispatch("mmvf");
                    ggml_cuda_mul_mat_vec_f(ctx, src0, src1, ids, dst);
                    return;
                }
            }
        }

        if (ggml_cuda_mix_wmma_moe_enabled(src0, src1, ids, ne12, cc)) {
            log_dispatch("mix_wmma");
            ggml_cuda_mix_wmma_moe(ctx, src0, src1, ids, dst);
            return;
        }

#if defined(GGML_USE_HIP)
        if (ggml_cuda_mmb_supported_mmid(src0, src1, ids, dst)) {
            log_dispatch("mmb");
            ggml_cuda_mul_mat_id_mmb(ctx, src0, src1, ids, dst);
            return;
        }
#endif

        if (ggml_cuda_should_use_mmq(dst, cc, ne12, /*n_experts=*/ne02)) {
            log_dispatch("mmq");
            ggml_cuda_mul_mat_q(ctx, src0, src1, ids, dst);
            return;
        }

        if (ggml_cuda_should_use_mmf(src0->type, cc, WARP_SIZE, src0->ne, src0->nb, src1->ne[2], /*mul_mat_id=*/true)) {
            log_dispatch("mmf");
            ggml_cuda_mul_mat_f(ctx, src0, src1, ids, dst);
            return;
        }
    }

    log_dispatch("sync_fallback");

    // note: this path should not be reached when recording CUDA graphs, because it requires stream synchronization
    // TODO: add asserts to verify this. should work with CUDA, HIP, etc.
    cudaStream_t stream = ctx.stream();

    GGML_ASSERT(nb12 % nb11 == 0);
    GGML_ASSERT(nb2  % nb1  == 0);

    const ggml_type type_src1_sorted = (src0->type == GGML_TYPE_F16 && !fast_fp16_hardware_available(cc))
        || ggml_is_quantized(src0->type) ? GGML_TYPE_F32 : src0->type;
    const ggml_type type_dst_sorted  = GGML_TYPE_F32;
    const size_t ts_src1_sorted = ggml_type_size(type_src1_sorted);
    const size_t ts_dst_sorted  = ggml_type_size(type_dst_sorted);

    const int64_t n_expert_used = ids->ne[0];
    const int64_t ne_get_rows = ne12 * n_expert_used;

    std::vector<int32_t> ids_to_sorted_host;
    ids_to_sorted_host.reserve(ne_get_rows);
    std::vector<int32_t> ids_from_sorted_host(ne_get_rows, -1);

    ggml_cuda_pool_alloc<int32_t> ids_buf_dev(ctx.pool(), 2*ne_get_rows);

    std::vector<int32_t> tokens_per_expert(ne02);

    ggml_cuda_pool_alloc<char> src1_sorted(ctx.pool(), ne12*n_expert_used*ne10*ts_src1_sorted);
    ggml_cuda_pool_alloc<char>  dst_sorted(ctx.pool(), ne2 *n_expert_used* ne0*ts_dst_sorted);

    std::vector<char> ids_host(ggml_nbytes(ids));
    CUDA_CHECK(cudaMemcpyAsync(ids_host.data(), ids->data, ggml_nbytes(ids), cudaMemcpyDeviceToHost, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    for (int64_t i02 = 0; i02 < ne02; ++i02) { // expert matrices
        for (int64_t i12 = 0; i12 < ne12; ++i12) { // tokens
            for (int64_t iex = 0; iex < n_expert_used; ++iex) {
                const int32_t expert_to_use = *(const int32_t *)(
                    ids_host.data() + i12*ids->nb[1] + iex*ids->nb[0]);
                if (expert_to_use < 0) {
                    continue;
                }
                assert(expert_to_use < ne02);
                if (expert_to_use == i02) {
                    ids_from_sorted_host[i12*n_expert_used + iex] =
                        (int32_t) ids_to_sorted_host.size();
                    ids_to_sorted_host.push_back(i12*ne11 + iex % ne11);
                    tokens_per_expert[i02]++;
                    // Do not break: one token may route several slots to the
                    // same expert.
                }
            }
        }
    }
    const size_t n_valid_rows = ids_to_sorted_host.size();
    const bool has_masked_rows = n_valid_rows < (size_t) ne_get_rows;
    GGML_ASSERT(n_valid_rows + (has_masked_rows ? 1 : 0) <=
                (size_t) ne_get_rows);
    if (has_masked_rows) {
        const int32_t zero_row = (int32_t) n_valid_rows;
        for (int32_t & row : ids_from_sorted_host) {
            if (row < 0) row = zero_row;
        }
    }

    std::vector<int32_t> sorted_ids_host(2*ne_get_rows, 0);
    std::copy(ids_to_sorted_host.begin(), ids_to_sorted_host.end(),
              sorted_ids_host.begin());
    std::copy(ids_from_sorted_host.begin(), ids_from_sorted_host.end(),
              sorted_ids_host.begin() + ne_get_rows);
    CUDA_CHECK(cudaMemcpyAsync(ids_buf_dev.ptr, sorted_ids_host.data(),
                               2*ne_get_rows*sizeof(int32_t),
                               cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaStreamSynchronize(stream));

    const int32_t * ids_to_sorted   = ids_buf_dev.ptr;
    const int32_t * ids_from_sorted = ids_buf_dev.ptr + ne_get_rows;

    if (n_valid_rows > 0) {
        get_rows_cuda(src1->data, src1->type, ids_to_sorted, src1_sorted.ptr, type_src1_sorted,
            ne10, nb11, nb12, nb13,
            n_valid_rows, 1, 1, sizeof(int32_t), n_valid_rows*sizeof(int32_t), n_valid_rows*sizeof(int32_t),
            ne10*ts_src1_sorted, n_valid_rows*ne10*ts_src1_sorted, n_valid_rows*ne10*ts_src1_sorted, stream);
        CUDA_CHECK(cudaGetLastError());
    }

    char * src1_data_cur = (char *) src1_sorted.ptr;
    char *  dst_data_cur = (char *)  dst_sorted.ptr;
    for (int64_t i02 = 0; i02 < ne02; ++i02) {
        if (tokens_per_expert[i02] == 0) {
            continue;
        }

        ggml_tensor src0_slice = *src0;
        src0_slice.ne[2]    = 1;
        src0_slice.nb[3]    = src0_slice.nb[2];
        src0_slice.op       = GGML_OP_VIEW;
        src0_slice.view_src = dst->src[0]; // non-const pointer to src0
        src0_slice.data     = (char *) src0->data + i02*nb02;

        ggml_tensor src1_slice;
        memset(&src1_slice, 0, sizeof(src1_slice));
        src1_slice.buffer = src1->buffer;
        src1_slice.type   = type_src1_sorted;
        src1_slice.ne[0]  = ne10;
        src1_slice.ne[1]  = tokens_per_expert[i02];
        src1_slice.ne[2]  = 1;
        src1_slice.ne[3]  = 1;
        src1_slice.nb[0]  = ts_src1_sorted;
        src1_slice.nb[1]  = src1_slice.ne[0] * src1_slice.nb[0];
        src1_slice.nb[2]  = src1_slice.ne[1] * src1_slice.nb[1];
        src1_slice.nb[3]  = src1_slice.ne[2] * src1_slice.nb[2];
        src1_slice.data   = src1_data_cur;

        ggml_tensor dst_slice;
        memset(&dst_slice, 0, sizeof(dst_slice));
        dst_slice.buffer = dst->buffer;
        dst_slice.type   = type_dst_sorted;
        dst_slice.ne[0]  = ne0;
        dst_slice.ne[1]  = tokens_per_expert[i02];
        dst_slice.ne[2]  = 1;
        dst_slice.ne[3]  = 1;
        dst_slice.nb[0]  = ts_dst_sorted;
        dst_slice.nb[1]  = dst_slice.ne[0] * dst_slice.nb[0];
        dst_slice.nb[2]  = dst_slice.ne[1] * dst_slice.nb[1];
        dst_slice.nb[3]  = dst_slice.ne[2] * dst_slice.nb[2];
        dst_slice.data   = dst_data_cur;

        // The sorted expert fallback re-enters the ordinary matmul
        // dispatcher. Preserve the parent operation's model-local policy.
        dst_slice.op = GGML_OP_MUL_MAT;
        dst_slice.src[0] = &src0_slice;
        dst_slice.src[1] = &src1_slice;
        ggml_mul_mat_set_mixed_mmq(
            &dst_slice, ggml_mul_mat_get_mixed_mmq(dst));

        ggml_cuda_mul_mat(ctx, &src0_slice, &src1_slice, &dst_slice);
        CUDA_CHECK(cudaGetLastError());

        src1_data_cur += src1_slice.nb[2];
        dst_data_cur  +=  dst_slice.nb[2];
    }
    if (has_masked_rows) {
        CUDA_CHECK(cudaMemsetAsync(
            dst_sorted.ptr + n_valid_rows*ne0*ts_dst_sorted, 0,
            ne0*ts_dst_sorted, stream));
    }

    get_rows_cuda(dst_sorted.ptr, type_dst_sorted, ids_from_sorted, dst->data, dst->type,
        ne0, ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted, ne_get_rows*ne0*ts_dst_sorted,
        ne_get_rows, 1, 1, sizeof(int32_t), ne_get_rows*sizeof(int32_t), ne_get_rows*sizeof(int32_t),
        nb1, nb2, nb3, stream);
}

static bool ggml_cuda_compute_forward(ggml_backend_cuda_context & ctx, struct ggml_tensor * dst) {
#if defined(GGML_USE_HIP)
    // A bf16-only tensor holds only its bf16 form; an unfused op reading it would read garbage.
    if (ggml_cuda_mmb_marks_count() > 0 && dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID && dst->op != GGML_OP_VIEW &&
            dst->op != GGML_OP_RESHAPE && dst->op != GGML_OP_PERMUTE && dst->op != GGML_OP_TRANSPOSE && dst->op != GGML_OP_NONE) {
        for (int s = 0; s < GGML_MAX_SRC && dst->src[s]; ++s) {
            const ggml_tensor * src = dst->src[s];
            if (ggml_cuda_mmb_is_bf16_only(src) || (src->view_src && ggml_cuda_mmb_is_bf16_only(src->view_src))) {
                GGML_ABORT("MMB: %s(%s) reads BF16-only tensor %s through the unfused path", ggml_op_name(dst->op), dst->name, src->name);
            }
            if (ggml_cuda_mmb_is_f16_only(src) && !(dst->op == GGML_OP_HC_COMBINE_NORM && s == 2 &&
                    ggml_get_op_params_i32(dst, 5) == 1)) {
                GGML_ABORT("MMB: %s(%s) reads F16-only tensor %s outside the MoE-mode HC combine", ggml_op_name(dst->op), dst->name, src->name);
            }
        }
    }
    if (ggml_cuda_mmb_marks_count() > 0 && dst->op != GGML_OP_MUL_MAT && dst->op != GGML_OP_MUL_MAT_ID &&
            (ggml_cuda_mmb_is_bf16_only(dst) || ggml_cuda_mmb_is_f16_only(dst))) {
        GGML_ABORT("MMB: %s(%s) writes a BF16/F16-only tensor through the unfused path", ggml_op_name(dst->op), dst->name);
    }
#endif // defined(GGML_USE_HIP)
    switch (dst->op) {
        case GGML_OP_ARGMAX:
            ggml_cuda_argmax(ctx, dst);
            break;
        case GGML_OP_COUNT_EQUAL:
            ggml_cuda_count_equal(ctx, dst);
            break;
        case GGML_OP_REPEAT:
            ggml_cuda_op_repeat(ctx, dst);
            break;
        case GGML_OP_REPEAT_BACK:
            ggml_cuda_op_repeat_back(ctx, dst);
            break;
        case GGML_OP_GET_ROWS:
            ggml_cuda_op_get_rows(ctx, dst);
            break;
        case GGML_OP_GET_ROWS_BACK:
            ggml_cuda_op_get_rows_back(ctx, dst);
            break;
        case GGML_OP_SET_ROWS:
            ggml_cuda_op_set_rows(ctx, dst);
            break;
        case GGML_OP_SET:
            ggml_cuda_op_set(ctx, dst);
            break;
        case GGML_OP_DUP:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_CPY:
            ggml_cuda_cpy(ctx, dst->src[0], dst->src[1]);
            break;
        case GGML_OP_CONT:
            ggml_cuda_dup(ctx, dst);
            break;
        case GGML_OP_ADD:
        case GGML_OP_ADD1: // TODO: more efficient implementation
            ggml_cuda_op_add(ctx, dst);
            break;
        case GGML_OP_ADD_ID:
            ggml_cuda_op_add_id(ctx, dst);
            break;
        case GGML_OP_SUB:
            ggml_cuda_op_sub(ctx, dst);
            break;
        case GGML_OP_ACC:
            ggml_cuda_op_acc(ctx, dst);
            break;
        case GGML_OP_MUL:
            ggml_cuda_op_mul(ctx, dst);
            break;
        case GGML_OP_DIV:
            ggml_cuda_op_div(ctx, dst);
            break;
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(dst)) {
                case GGML_UNARY_OP_ABS:
                    ggml_cuda_op_abs(ctx, dst);
                    break;
                case GGML_UNARY_OP_SGN:
                    ggml_cuda_op_sgn(ctx, dst);
                    break;
                case GGML_UNARY_OP_NEG:
                    ggml_cuda_op_neg(ctx, dst);
                    break;
                case GGML_UNARY_OP_STEP:
                    ggml_cuda_op_step(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU:
                    ggml_cuda_op_gelu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SILU:
                    ggml_cuda_op_silu(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_ERF:
                    ggml_cuda_op_gelu_erf(ctx, dst);
                    break;
                case GGML_UNARY_OP_GELU_QUICK:
                    ggml_cuda_op_gelu_quick(ctx, dst);
                    break;
                case GGML_UNARY_OP_TANH:
                    ggml_cuda_op_tanh(ctx, dst);
                    break;
                case GGML_UNARY_OP_RELU:
                    ggml_cuda_op_relu(ctx, dst);
                    break;
                case GGML_UNARY_OP_SIGMOID:
                    ggml_cuda_op_sigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSIGMOID:
                    ggml_cuda_op_hardsigmoid(ctx, dst);
                    break;
                case GGML_UNARY_OP_HARDSWISH:
                    ggml_cuda_op_hardswish(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXP:
                    ggml_cuda_op_exp(ctx, dst);
                    break;
                case GGML_UNARY_OP_ELU:
                    ggml_cuda_op_elu(ctx, dst);
                    break;
                case GGML_UNARY_OP_XIELU:
                    ggml_cuda_op_xielu(ctx, dst);
                    break;
                case GGML_UNARY_OP_FLOOR:
                    ggml_cuda_op_floor(ctx, dst);
                    break;
                case GGML_UNARY_OP_CEIL:
                    ggml_cuda_op_ceil(ctx, dst);
                    break;
                case GGML_UNARY_OP_ROUND:
                    ggml_cuda_op_round(ctx, dst);
                    break;
                case GGML_UNARY_OP_TRUNC:
                    ggml_cuda_op_trunc(ctx, dst);
                    break;
                case GGML_UNARY_OP_EXPM1:
                    ggml_cuda_op_expm1(ctx, dst);
                    break;
                case GGML_UNARY_OP_SOFTPLUS:
                    ggml_cuda_op_softplus(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(dst)) {
                case GGML_GLU_OP_REGLU:
                    ggml_cuda_op_reglu(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU:
                    ggml_cuda_op_geglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU:
                    ggml_cuda_op_swiglu(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_OAI:
                    ggml_cuda_op_swiglu_oai(ctx, dst);
                    break;
                case GGML_GLU_OP_SWIGLU_DS4:
                    ggml_cuda_op_swiglu_ds4(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_ERF:
                    ggml_cuda_op_geglu_erf(ctx, dst);
                    break;
                case GGML_GLU_OP_GEGLU_QUICK:
                    ggml_cuda_op_geglu_quick(ctx, dst);
                    break;
                default:
                    return false;
            }
            break;
        case GGML_OP_NORM:
            ggml_cuda_op_norm(ctx, dst);
            break;
        case GGML_OP_TURBO_WHT:
            ggml_cuda_op_turbo_wht(ctx, dst);
            break;
        case GGML_OP_MOE_FUSED:
            ggml_cuda_op_moe_fused(ctx, dst);
            break;
        case GGML_OP_DS4_HC:
            ggml_cuda_op_ds4_hc(ctx, dst);
            break;
        case GGML_OP_DS4_INDEXER_QAT:
            ggml_cuda_op_ds4_indexer_qat(ctx, dst);
            break;
        case GGML_OP_DS41_DSPARK_FP8_QAT:
            ggml_cuda_op_ds41_dspark_fp8_qat(ctx,dst);
            break;
        case GGML_OP_DS41_INDEXER_PACK:
            ggml_cuda_op_ds41_indexer_pack(ctx, dst);
            break;
        case GGML_OP_DS41_INDEXER_TOPK:
            ggml_cuda_op_ds41_indexer_topk(ctx, dst);
            break;
        case GGML_OP_DS41_VOCAB_PACK:
            ggml_cuda_op_ds41_vocab_pack(ctx, dst);
            break;
        case GGML_OP_DS41_VOCAB_TOP1:
            ggml_cuda_op_ds41_vocab_top1(ctx, dst);
            break;
        case GGML_OP_DS4_INDEXER_SCORE:
            ggml_cuda_op_ds4_indexer_score(ctx, dst);
            break;
        case GGML_OP_QSA_DECODE_IDS:
            ggml_cuda_op_qsa_decode_ids(ctx, dst);
            break;
        case GGML_OP_DS4_INDEXER_MASK:
            ggml_cuda_op_ds4_indexer_mask(ctx, dst);
            break;
        case GGML_OP_DS41_PREFILL_CAPTURE:
#if defined(GGML_USE_HIP)
            ggml_cuda_op_ds41_prefill_capture(ctx, dst);
            break;
#else
            return false;
#endif
        case GGML_OP_DS41_BULK_FFN:
#if defined(GGML_USE_HIP)
            ggml_cuda_op_ds41_bulk_ffn(ctx, dst);
            break;
#else
            return false;
#endif
        case GGML_OP_DS41_ADAPTIVE_FFN:
#if defined(GGML_USE_HIP)
            ggml_cuda_op_ds41_adaptive_ffn(ctx, dst);
            break;
#else
            return false;
#endif
        case GGML_OP_DS4_MOE_COMBINE:
            ggml_cuda_op_ds4_moe_combine(ctx, dst);
            break;
#if defined(GGML_USE_HIP)
        case GGML_OP_GATED_RMS_NORM_F16:
            ggml_cuda_op_gated_rms_norm_f16(ctx, dst);
            break;
        case GGML_OP_HC_COMBINE_NORM: {
            const int64_t n_embd = dst->ne[0], hc = dst->ne[1], n_tokens = dst->ne[2];
            float * base = (float *) dst->data;
            ggml_cuda_hc_combine_norm_args a{};
            a.inject   = dst->src[0];
            a.residual = dst->src[1];
            a.gamma    = dst->src[3];
            if (ggml_get_op_params_i32(dst, 5) == 1) {
                // MoE mode: src2 = routed down rows, src4 = route weights, src5 = shared expert, src6 = shared gate logit.
                a.moe_down     = dst->src[2];
                a.moe_w        = dst->src[4];
                a.moe_shared   = dst->src[5];
                a.moe_sh_logit = dst->src[6];
                a.moe_down_f16 = ggml_cuda_mmb_is_f16_only(dst->src[2]);
            } else {
                a.block_out = dst->src[2];
            }
            ggml_tensor res_t = *dst;
            res_t.ne[3] = 1; res_t.data = base; res_t.view_src = nullptr;
            ggml_tensor xn_t = res_t;
            xn_t.data = base + (size_t) n_embd * hc * n_tokens;
            a.out_res = &res_t;
            // A marked xn is bf16-only: write that channel in place (consumers read bf16 there) and skip its f32 form.
            auto it = g_hc_marked_xn.find(dst);
            const bool marked = it != g_hc_marked_xn.end();
            a.out_xn       = marked ? const_cast<ggml_tensor *>(it->second) : &xn_t;
            a.out_xn_bf16  = marked ? (uint16_t *) it->second->data : nullptr;
            a.store_xn_f32 = !marked;
            if (marked && g_hc_q8_xn.count(dst)) a.out_q8 = ggml_cuda_mmb_q8_reserve(ctx, it->second, ggml_cuda_mmb_w8a8_tile_bytes((int) n_tokens, (int) (n_embd * hc)));
            a.s1 = ggml_get_op_params_f32(dst, 0);
            a.b1 = ggml_get_op_params_f32(dst, 1);
            a.s2 = ggml_get_op_params_f32(dst, 2);
            a.b2 = ggml_get_op_params_f32(dst, 3);
            a.eps = ggml_get_op_params_f32(dst, 4);
            ggml_cuda_op_hc_combine_norm(ctx, a);
        } break;
#endif // defined(GGML_USE_HIP)
        case GGML_OP_GROUP_NORM:
            ggml_cuda_op_group_norm(ctx, dst);
            break;
        case GGML_OP_L2_NORM:
            ggml_cuda_op_l2_norm(ctx, dst);
            break;
        case GGML_OP_CONCAT:
            ggml_cuda_op_concat(ctx, dst);
            break;
        case GGML_OP_UPSCALE:
            ggml_cuda_op_upscale(ctx, dst);
            break;
        case GGML_OP_PAD:
            ggml_cuda_op_pad(ctx, dst);
            break;
        case GGML_OP_PAD_REFLECT_1D:
            ggml_cuda_op_pad_reflect_1d(ctx, dst);
            break;
        case GGML_OP_ARANGE:
            ggml_cuda_op_arange(ctx, dst);
            break;
        case GGML_OP_TIMESTEP_EMBEDDING:
            ggml_cuda_op_timestep_embedding(ctx, dst);
            break;
        case GGML_OP_LEAKY_RELU:
            ggml_cuda_op_leaky_relu(ctx, dst);
            break;
        case GGML_OP_SILU_BACK:
            ggml_cuda_op_silu_back(ctx, dst);
            break;
        case GGML_OP_RMS_NORM:
            ggml_cuda_op_rms_norm(ctx, dst);
            break;
        case GGML_OP_RMS_NORM_BACK:
            ggml_cuda_op_rms_norm_back(ctx, dst);
            break;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_GROUPED_SRC:
            ggml_cuda_mul_mat(ctx, dst->src[0], dst->src[1], dst);
            break;
        case GGML_OP_MUL_MAT_ID:
            ggml_cuda_mul_mat_id(ctx, dst);
            break;
        case GGML_OP_OUT_PROD:
            ggml_cuda_out_prod(ctx, dst);
            break;
        case GGML_OP_SCALE:
            ggml_cuda_op_scale(ctx, dst);
            break;
        case GGML_OP_SQR:
            ggml_cuda_op_sqr(ctx, dst);
            break;
        case GGML_OP_SQRT:
            ggml_cuda_op_sqrt(ctx, dst);
            break;
        case GGML_OP_SIN:
            ggml_cuda_op_sin(ctx, dst);
            break;
        case GGML_OP_COS:
            ggml_cuda_op_cos(ctx, dst);
            break;
        case GGML_OP_CLAMP:
            ggml_cuda_op_clamp(ctx, dst);
            break;
        case GGML_OP_LOG:
            ggml_cuda_op_log(ctx, dst);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
                break;
        case GGML_OP_DIAG:
            ggml_cuda_op_diag(ctx, dst);
            break;
        case GGML_OP_DIAG_MASK_INF:
            ggml_cuda_op_diag_mask_inf(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX:
            ggml_cuda_op_soft_max(ctx, dst);
            break;
        case GGML_OP_SOFT_MAX_BACK:
            ggml_cuda_op_soft_max_back(ctx, dst);
            break;
        case GGML_OP_ROPE:
            ggml_cuda_op_rope(ctx, dst);
            break;
        case GGML_OP_ROPE_BACK:
            ggml_cuda_op_rope_back(ctx, dst);
            break;
        case GGML_OP_ROLL:
            ggml_cuda_op_roll(ctx, dst);
            break;
        case GGML_OP_IM2COL:
            ggml_cuda_op_im2col(ctx, dst);
            break;
        case GGML_OP_IM2COL_3D:
            ggml_cuda_op_im2col_3d(ctx, dst);
            break;
        case GGML_OP_CONV_2D:
            ggml_cuda_op_conv2d(ctx, dst);
            break;
        case GGML_OP_CONV_2D_DW:
            ggml_cuda_op_conv2d_dw(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_2D:
            ggml_cuda_conv_2d_transpose_p0(ctx, dst);
            break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            ggml_cuda_op_conv_transpose_1d(ctx,dst);
            break;
        case GGML_OP_POOL_2D:
            ggml_cuda_op_pool2d(ctx, dst);
            break;
        case GGML_OP_SUM:
            ggml_cuda_op_sum(ctx, dst);
            break;
        case GGML_OP_CUMSUM:
            ggml_cuda_op_cumsum(ctx, dst);
            break;
        case GGML_OP_SUM_ROWS:
            ggml_cuda_op_sum_rows(ctx, dst);
            break;
        case GGML_OP_MEAN:
            ggml_cuda_op_mean(ctx, dst);
            break;
        case GGML_OP_SSM_CONV:
            ggml_cuda_op_ssm_conv(ctx, dst);
            break;
        case GGML_OP_SSM_SCAN:
            ggml_cuda_op_ssm_scan(ctx, dst);
            break;
        case GGML_OP_TOP_K:
            ggml_cuda_op_top_k(ctx, dst);
            break;
        case GGML_OP_ARGSORT:
            ggml_cuda_op_argsort(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_EXT:
            ggml_cuda_flash_attn_ext(ctx, dst);
            break;
        case GGML_OP_FLASH_ATTN_SPARSE:
            ggml_cuda_flash_attn_sparse(ctx, dst);
            break;
        case GGML_OP_MUL_MAT_BIAS_BF16:
#if defined(GGML_HIP_DS4V_VISION)
            ggml_hip_vision_bias(ctx, dst);
            break;
#else
            return false;
#endif
        case GGML_OP_RMS_NORM_VISION_F32:
#if defined(GGML_HIP_DS4V_VISION)
            ggml_hip_vision_norm(ctx, dst);
            break;
#else
            return false;
#endif
        case GGML_OP_SOFT_MAX_VISION_F32:
#if defined(GGML_HIP_DS4V_VISION)
            ggml_cuda_op_soft_max_vision_f32(ctx, dst);
            break;
#else
            return false;
#endif
        case GGML_OP_MUL_MAT_VISION_AV_F32:
#if defined(GGML_HIP_DS4V_VISION)
            ggml_hip_vision_av_f32(ctx, dst);
            break;
#else
            return false;
#endif
        case GGML_OP_PAGED_ATTN:
            ggml_cuda_paged_attn(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS:
            ggml_cuda_cross_entropy_loss(ctx, dst);
            break;
        case GGML_OP_TRI:
            ggml_cuda_op_tri(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV6:
            ggml_cuda_op_rwkv_wkv6(ctx, dst);
            break;
        case GGML_OP_GATED_LINEAR_ATTN:
            ggml_cuda_op_gated_linear_attn(ctx, dst);
            break;
        case GGML_OP_GATED_DELTA_NET:
            ggml_cuda_op_gated_delta_net(ctx, dst);
            break;
        case GGML_OP_RWKV_WKV7:
            ggml_cuda_op_rwkv_wkv7(ctx, dst);
            break;
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
            ggml_cuda_cross_entropy_loss_back(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_ADAMW:
            ggml_cuda_opt_step_adamw(ctx, dst);
            break;
        case GGML_OP_OPT_STEP_SGD:
            ggml_cuda_opt_step_sgd(ctx, dst);
            break;
        case GGML_OP_SOLVE_TRI:
            ggml_cuda_op_solve_tri(ctx, dst);
            break;
        case GGML_OP_FILL:
            ggml_cuda_op_fill(ctx, dst);
            break;
        default:
            return false;
    }

    cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        GGML_LOG_ERROR("%s: %s failed: node='%s' [%ld,%ld] src0='%s' t=%d [%ld,%ld] src1='%s' [%ld,%ld]\n",
            __func__, ggml_op_desc(dst), dst->name, (long)dst->ne[0], (long)dst->ne[1],
            dst->src[0] ? dst->src[0]->name : "-", dst->src[0] ? (int)dst->src[0]->type : -1,
            dst->src[0] ? (long)dst->src[0]->ne[0] : 0, dst->src[0] ? (long)dst->src[0]->ne[1] : 0,
            dst->src[1] ? dst->src[1]->name : "-",
            dst->src[1] ? (long)dst->src[1]->ne[0] : 0, dst->src[1] ? (long)dst->src[1]->ne[1] : 0);
        CUDA_CHECK(err);
    }

    return true;
}

////////////////////////////////////////////////////////////////////////////////

// backend

static const char * ggml_backend_cuda_get_name(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    return cuda_ctx->name.c_str();
}

static void ggml_backend_cuda_free(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

#if defined(GGML_USE_HIP)
    // release cached BF16 conversions before the pool is destroyed (pool leak assert)
    ggml_cuda_mmb_release_all();
#endif

    delete cuda_ctx;
    delete backend;
}

static void ggml_backend_cuda_set_tensor_async(ggml_backend_t backend, ggml_tensor * tensor, const void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync((char *) tensor->data + offset, data, size, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_async(ggml_backend_t backend, const ggml_tensor * tensor, void * data, size_t offset, size_t size) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpyAsync(data, (const char *) tensor->data + offset, size, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

static void ggml_backend_cuda_set_tensor_2d_async(ggml_backend_t backend, struct ggml_tensor * tensor, const void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        (char *) tensor->data + offset, stride_tensor, data, stride_data, size, n_copies, cudaMemcpyHostToDevice, cuda_ctx->stream()));
}

static void ggml_backend_cuda_get_tensor_2d_async(ggml_backend_t backend, const struct ggml_tensor * tensor, void * data,
        size_t offset, size_t size, size_t n_copies, size_t stride_tensor, size_t stride_data) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    ggml_backend_buffer_t buf = tensor->view_src ? tensor->view_src->buffer : tensor->buffer;

    GGML_ASSERT(buf->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) && "unsupported buffer type");

    CUDA_CHECK(cudaMemcpy2DAsync(
        data, stride_data, (const char *) tensor->data + offset, stride_tensor, size, n_copies, cudaMemcpyDeviceToHost, cuda_ctx->stream()));
}

#if defined(GGML_USE_HIP)
// A scheduler split can have several inputs produced by the same peer GPU.
// hipMemcpyPeerAsync is already ordered on the producer stream, so publishing
// and waiting after every individual tensor only adds redundant cross-device
// dependencies.  Keep the copies ordered on that stream and publish one event
// immediately before the consumer graph is submitted.
//
// This is deliberately opt-in while the heterogeneous path is qualified.  It
// changes synchronization granularity only: tensor placement, copy direction,
// and the bytes copied remain identical.
struct ggml_cuda_pending_peer_copy_batch {
    ggml_backend_cuda_context * src = nullptr;
    ggml_backend_cuda_context * dst = nullptr;
    size_t bytes = 0;
    int copies = 0;
    // GGML_CUDA_PEER_COPY_KERNEL=1: the copies are collected here and leave
    // as one kernel on the producer stream at the flush (one launch instead
    // of a runtime blit per tensor, the per-layer MoE handoff carries three).
    int n_descs = 0;
    ggml_cuda_copy_desc descs[ggml_cuda_copy_batch_max];
};

static bool ggml_cuda_peer_copy_kernel_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("GGML_CUDA_PEER_COPY_KERNEL");
        return value && *value && strcmp(value, "0") != 0;
    }();
    return enabled;
}

static thread_local ggml_cuda_pending_peer_copy_batch
    ggml_cuda_pending_peer_copies;

static bool ggml_cuda_batch_peer_copies_enabled() {
    static const bool enabled = [] {
        const char * value = getenv("GGML_BATCH_PEER_COPIES");
        if (!value || !*value) {
            // Compatibility with profiles created before the policy became
            // runtime-neutral.
            value = getenv("GGML_CUDA_BATCH_PEER_COPIES");
        }
        return value && *value && strcmp(value, "0") != 0;
    }();
    return enabled;
}

static void ggml_cuda_flush_peer_copy_batch(const char * reason) {
    auto & batch = ggml_cuda_pending_peer_copies;
    if (batch.copies == 0) {
        return;
    }

    GGML_ASSERT(batch.src && batch.dst);
    ggml_cuda_set_device(batch.src->device);
    if (batch.n_descs > 0) {
        // Peer access is enabled, so a kernel on the producer writes the
        // consumer's memory directly; one launch for every collected copy.
        ggml_cuda_copy_batch(batch.descs, batch.n_descs, batch.src->stream());
        batch.n_descs = 0;
    }
    if (!batch.src->copy_event) {
        CUDA_CHECK(cudaEventCreateWithFlags(
            &batch.src->copy_event, cudaEventDisableTiming));
    }
    CUDA_CHECK(cudaEventRecord(
        batch.src->copy_event, batch.src->stream()));

    ggml_cuda_set_device(batch.dst->device);
    CUDA_CHECK(cudaStreamWaitEvent(
        batch.dst->stream(), batch.src->copy_event, 0));

    static const bool trace = [] {
        const char * value = getenv("GGML_CUDA_BATCH_PEER_COPY_TRACE");
        return value && *value && strcmp(value, "0") != 0;
    }();
    static thread_local int reports = 0;
    if (trace && reports++ < 256) {
        GGML_LOG_INFO(
            "[ds4-peer-batch] src=%d dst=%d copies=%d bytes=%zu reason=%s\n",
            batch.src->device, batch.dst->device, batch.copies, batch.bytes,
            reason);
    }

    batch = {};
}
#endif

// A peer copy on the source context's side stream instead of its compute
// stream: it starts where the compute stream is when the copy is queued, the
// destination stream waits for it, and later work on the source's compute
// stream does not. The caller keeps src unchanged until the destination has
// consumed it. False when the backends or buffers do not qualify; the caller
// then copies the usual way.
// A contiguous same-size copy between two CUDA backends on different devices,
// each tensor in a CUDA buffer on its backend's device: the copies below
// qualify only then, as ggml_backend_cuda_cpy_tensor_async's peer path does.
static bool ggml_cuda_peer_copy_qualifies(ggml_backend_t backend_src, ggml_backend_t backend_dst,
                                          const ggml_tensor * src, const ggml_tensor * dst) {
#ifdef GGML_CUDA_NO_PEER_COPY
    GGML_UNUSED_VARS(backend_src, backend_dst, src, dst);
    return false;
#else
    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;
    if (!buf_src || !buf_dst || !ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst) ||
        !ggml_is_contiguous(src) || !ggml_is_contiguous(dst) || ggml_nbytes(src) != ggml_nbytes(dst)) {
        return false;
    }
    const ggml_backend_cuda_context * ctx_src = (const ggml_backend_cuda_context *) backend_src->context;
    const ggml_backend_cuda_context * ctx_dst = (const ggml_backend_cuda_context *) backend_dst->context;
    const ggml_backend_cuda_buffer_context * bctx_src = (const ggml_backend_cuda_buffer_context *) buf_src->context;
    const ggml_backend_cuda_buffer_context * bctx_dst = (const ggml_backend_cuda_buffer_context *) buf_dst->context;
    return ctx_src->device != ctx_dst->device && bctx_src->device == ctx_src->device &&
           bctx_dst->device == ctx_dst->device;
#endif
}

bool ggml_backend_cuda_copy_tensor_async_side(ggml_backend_t backend_src, ggml_backend_t backend_dst,
                                              const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_cuda_peer_copy_qualifies(backend_src, backend_dst, src, dst)) {
        return false;
    }
    ggml_backend_cuda_context * ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;
#if defined(GGML_USE_HIP)
    // Batched peer copies record their completion later on the source
    // stream; settle them before ordering against that stream.
    ggml_cuda_flush_peer_copy_batch("side-copy");
#endif
    ggml_cuda_set_device(ctx_src->device);
    if (!ctx_src->side_copy_stream) {
        CUDA_CHECK(cudaStreamCreateWithFlags(&ctx_src->side_copy_stream, cudaStreamNonBlocking));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx_src->side_copy_ready, cudaEventDisableTiming));
        CUDA_CHECK(cudaEventCreateWithFlags(&ctx_src->side_copy_done, cudaEventDisableTiming));
    }
    cudaStream_t side = ctx_src->side_copy_stream;
    CUDA_CHECK(cudaEventRecord(ctx_src->side_copy_ready, ctx_src->stream()));
    CUDA_CHECK(cudaStreamWaitEvent(side, ctx_src->side_copy_ready, 0));
    CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, ctx_dst->device, src->data, ctx_src->device,
                                   ggml_nbytes(dst), side));
    CUDA_CHECK(cudaEventRecord(ctx_src->side_copy_done, side));
    ggml_cuda_set_device(ctx_dst->device);
    CUDA_CHECK(cudaStreamWaitEvent(ctx_dst->stream(), ctx_src->side_copy_done, 0));
    return true;
}

// A peer copy queued on the source's compute stream with no wait on the
// destination: the caller records an event on the source backend after it
// and has the destination wait for that event when it needs the data.
bool ggml_backend_cuda_copy_tensor_async_nowait(ggml_backend_t backend_src, ggml_backend_t backend_dst,
                                                const ggml_tensor * src, ggml_tensor * dst) {
    if (!ggml_cuda_peer_copy_qualifies(backend_src, backend_dst, src, dst)) {
        return false;
    }
    ggml_backend_cuda_context * ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;
#if defined(GGML_USE_HIP)
    ggml_cuda_flush_peer_copy_batch("nowait-copy");
#endif
    ggml_cuda_set_device(ctx_src->device);
    CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, ctx_dst->device, src->data, ctx_src->device,
                                   ggml_nbytes(dst), ctx_src->stream()));
    return true;
}

// Order the compute stream after every side-stream copy queued so far, so
// it may overwrite their sources.
void ggml_backend_cuda_join_side_copies(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return;
    }
    ggml_backend_cuda_context * ctx = (ggml_backend_cuda_context *) backend->context;
    if (!ctx->side_copy_stream) {
        return;
    }
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaStreamWaitEvent(ctx->stream(), ctx->side_copy_done, 0));
}

static bool ggml_backend_cuda_cpy_tensor_async(ggml_backend_t backend_src, ggml_backend_t backend_dst, const ggml_tensor * src, ggml_tensor * dst) {
    ggml_backend_buffer_t buf_src = src->view_src ? src->view_src->buffer : src->buffer;
    ggml_backend_buffer_t buf_dst = dst->view_src ? dst->view_src->buffer : dst->buffer;

    if (!ggml_backend_is_cuda(backend_src) || !ggml_backend_is_cuda(backend_dst)) {
        return false;
    }

    if (!ggml_backend_buffer_is_cuda(buf_src) || !ggml_backend_buffer_is_cuda(buf_dst)) {
        return false;
    }

    // device -> device copy
    ggml_backend_cuda_context * cuda_ctx_src = (ggml_backend_cuda_context *) backend_src->context;
    ggml_backend_cuda_context * cuda_ctx_dst = (ggml_backend_cuda_context *) backend_dst->context;

    ggml_backend_cuda_buffer_context * buf_ctx_src = (ggml_backend_cuda_buffer_context *) buf_src->context;
    ggml_backend_cuda_buffer_context * buf_ctx_dst = (ggml_backend_cuda_buffer_context *) buf_dst->context;

    if (cuda_ctx_src->device != buf_ctx_src->device || cuda_ctx_dst->device != buf_ctx_dst->device) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: backend and buffer devices do not match\n", __func__);
#endif // NDEBUG
        return false;
    }

    if (backend_src != backend_dst) {
        // copy on src stream
        if (cuda_ctx_src->device == cuda_ctx_dst->device) {
#if defined(GGML_USE_HIP)
            ggml_cuda_flush_peer_copy_batch("same-device-copy");
            // Flushing an unrelated A->B batch leaves B selected. Restore the
            // source device before submitting work to this backend's stream.
            ggml_cuda_set_device(cuda_ctx_src->device);
#endif
            CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
        } else {
#ifdef GGML_CUDA_NO_PEER_COPY
            return false;
#else
#if defined(GGML_USE_HIP)
            if (ggml_cuda_batch_peer_copies_enabled()) {
                auto & batch = ggml_cuda_pending_peer_copies;
                if (batch.copies != 0 &&
                    (batch.src != cuda_ctx_src || batch.dst != cuda_ctx_dst)) {
                    ggml_cuda_flush_peer_copy_batch("peer-pair-change");
                }
                ggml_cuda_set_device(cuda_ctx_src->device);
                if (ggml_cuda_peer_copy_kernel_enabled() &&
                    ggml_is_contiguous(src) && ggml_is_contiguous(dst)) {
                    if (batch.n_descs == ggml_cuda_copy_batch_max) {
                        ggml_cuda_copy_batch(batch.descs, batch.n_descs, cuda_ctx_src->stream());
                        batch.n_descs = 0;
                    }
                    batch.descs[batch.n_descs++] = {src->data, dst->data, ggml_nbytes(dst)};
                } else {
                    if (batch.n_descs > 0) {
                        // Keep the producer-stream order of earlier copies.
                        ggml_cuda_copy_batch(batch.descs, batch.n_descs, cuda_ctx_src->stream());
                        batch.n_descs = 0;
                    }
                    CUDA_CHECK(cudaMemcpyPeerAsync(
                        dst->data, cuda_ctx_dst->device,
                        src->data, cuda_ctx_src->device,
                        ggml_nbytes(dst), cuda_ctx_src->stream()));
                }
                batch.src = cuda_ctx_src;
                batch.dst = cuda_ctx_dst;
                batch.bytes += ggml_nbytes(dst);
                batch.copies++;
                return true;
            }
#endif
            CUDA_CHECK(cudaMemcpyPeerAsync(dst->data, cuda_ctx_dst->device, src->data, cuda_ctx_src->device, ggml_nbytes(dst), cuda_ctx_src->stream()));
#endif // GGML_CUDA_NO_PEER_COPY
        }

        ggml_cuda_set_device(cuda_ctx_src->device);
        if (!cuda_ctx_src->copy_event) {
            CUDA_CHECK(cudaEventCreateWithFlags(
                &cuda_ctx_src->copy_event, cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventRecord(
            cuda_ctx_src->copy_event, cuda_ctx_src->stream()));

        // wait on dst stream for the copy to complete
        CUDA_CHECK(cudaStreamWaitEvent(
            cuda_ctx_dst->stream(), cuda_ctx_src->copy_event, 0));
    } else {
        // src and dst are on the same backend
#if defined(GGML_USE_HIP)
        ggml_cuda_flush_peer_copy_batch("same-backend-copy");
        ggml_cuda_set_device(cuda_ctx_src->device);
#endif
        CUDA_CHECK(cudaMemcpyAsync(dst->data, src->data, ggml_nbytes(dst), cudaMemcpyDeviceToDevice, cuda_ctx_src->stream()));
    }
    return true;
}

static void ggml_backend_cuda_synchronize(ggml_backend_t backend) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

#if defined(GGML_USE_HIP)
    ggml_cuda_flush_peer_copy_batch("backend-synchronize");
    ggml_cuda_set_device(cuda_ctx->device);
#endif
    CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
    if (cuda_ctx->side_copy_stream) {
        CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->side_copy_stream));
    }

    GGML_UNUSED(backend);
}

// View-like and empty nodes: the evaluation loops launch nothing for them.
// Used by graph capture and by the copy-run batching, so it must stay outside
// USE_CUDA_GRAPH.
static bool ggml_cuda_node_launches_nothing(const ggml_tensor * node) {
    return ggml_is_empty(node) || node->op == GGML_OP_RESHAPE || node->op == GGML_OP_TRANSPOSE ||
        node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE || node->op == GGML_OP_NONE;
}

#ifdef USE_CUDA_GRAPH

// GGML_CUDA_COLLECTIVE_GRAPH_CAPTURE=1: allow graph capture of a graph that
// contains a GGML_MOE_FUSED_CLUSTER_ALLREDUCE node. Off by default; see the
// note at the call site for why.
static bool ggml_cuda_cluster_capture_allowed() {
    static const bool allowed = [] {
        const char * v = getenv("GGML_CUDA_COLLECTIVE_GRAPH_CAPTURE");
        return v && v[0] && strcmp(v, "0") != 0;
    }();
    return allowed;
}

static bool ggml_cuda_graph_check_compability(ggml_cgraph * cgraph) {
    if (ggml_cuda_ds41_dense_capture_enabled()) return false;

    bool use_cuda_graph = true;
    static const bool mmid_telemetry = []() {
        const char * value = std::getenv("LUCE_MMID_TELEMETRY");
        return value != nullptr && std::strcmp(value, "0") != 0;
    }();
    // Loop over nodes in GGML graph to obtain info needed for CUDA graph

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_tensor * node = cgraph->nodes[i];
        // These explicit vision operations are qualified through direct
        // execution only; the linear also retains a workspace and event.
        if (node->op == GGML_OP_MUL_MAT_BIAS_BF16 || node->op == GGML_OP_RMS_NORM_VISION_F32 ||
            node->op == GGML_OP_SOFT_MAX_VISION_F32 || node->op == GGML_OP_MUL_MAT_VISION_AV_F32) return false;

        if (ggml_cuda_node_launches_nothing(node)) {
            continue;
        }

        if (node->src[0] && node->src[0]->buffer && ggml_backend_buft_is_cuda_split(node->src[0]->buffer->buft)) {
            use_cuda_graph = false; // Split buffers are not supported by CUDA graph capture
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graphs due to split buffer\n", __func__);
#endif
        }

        // A collective node calls into a library on this stream. Whether such
        // a collective may be captured and replayed is runtime- and
        // library-specific, so a graph containing one is executed eagerly.
        // Measured on gfx1151 with RCCL 2.30.4: capture IS bit-exact there,
        // and replaying a 5.4k-node graph that holds 43 collectives is 11 %
        // SLOWER than launching it eagerly, so allowing capture is opt-in.
        // This costs nothing where no such node exists.
        if (node->op == GGML_OP_MOE_FUSED &&
            ggml_get_op_params_i32(node, 0) == GGML_MOE_FUSED_CLUSTER_ALLREDUCE &&
            !ggml_cuda_cluster_capture_allowed()) {
            use_cuda_graph = false;
#ifndef NDEBUG
            GGML_LOG_DEBUG("%s: disabling CUDA graphs due to a collective node\n", __func__);
#endif
        }

        // A host mailbox wait enqueues a stream wait on the step it reads
        // from host memory at launch, so its graph runs eagerly.
        if (node->op == GGML_OP_MOE_FUSED &&
            ggml_get_op_params_i32(node, 0) == GGML_MOE_FUSED_HOST_WAIT) {
            use_cuda_graph = false;
        }

        // [TAG_MUL_MAT_ID_CUDA_GRAPHS]
        if (node->op == GGML_OP_MUL_MAT_ID) {
            const int cc = ggml_cuda_info().devices[ggml_cuda_get_device()].cc;
            // Non-quantized nodes never take the MMVQ path, so report a 0 ceiling
            // instead of the type-independent value get_mmvq_mmid_max_batch returns.
            const int mmvq_mmid_max = ggml_is_quantized(node->src[0]->type)
                ? get_mmvq_mmid_max_batch(node->src[0]->type, cc) : 0;
            // Mirror ggml_cuda_mul_mat_id: the MMVQ and MMQ mul_mat_id paths
            // are stream-sync-free and safe to capture; only the sort-based
            // fallback requires a stream synchronize.
            const bool mmid_mmvq_ok = ggml_is_quantized(node->src[0]->type) &&
                node->ne[2] <= MMVQ_MAX_MOE_BATCH_SIZE &&
                node->ne[2] <= mmvq_mmid_max;
            const bool mmid_mmq_ok = ggml_is_quantized(node->src[0]->type) &&
                ggml_cuda_should_use_mmq(node, cc,
                                         node->src[1]->ne[2], node->src[0]->ne[2]);
            // qtype-105 takes the stream-sync-free MoE path above (no host
            // synchronize), so it is safe to capture. Mirror that path's gate
            // exactly, incl. the registry check, so we never skip-disable while
            // the runtime actually falls back to the sync path.
            // Each mix qtype has its OWN registry; querying the 105 one for a 106
            // node always answers false, which would mark every qtype-106 node
            // graph-ineligible and silently disable capture for the whole FFN
            // subgraph -- forfeiting the win b21583c bought. Dispatch on the type,
            // matching the runtime gate exactly, as the comment above requires.
            const bool is_mmid_105 = node->src[0]->type == GGML_TYPE_Q3_1_ROCMFP3_MIX;
            const bool is_mmid_106 = node->src[0]->type == GGML_TYPE_Q2_1_ROCMFP2_MIX;
            const bool mmid_rocmfp3_ok =
                (is_mmid_105 || is_mmid_106) &&
                node->src[1]->type == GGML_TYPE_F32 && node->type == GGML_TYPE_F32 &&
                node->src[1]->ne[2] <= ggml_cuda_ds4_mix_mmv_max_tokens &&
                (is_mmid_105 ? ggml_cuda_rocmfp3_mix_registered(node->src[0]->data)
                             : ggml_cuda_rocmfp2_mix_registered(node->src[0]->data));
            if (mmid_telemetry) {
                std::fprintf(stderr,
                    "[dflash-mmid] event=graph name=%s type=%s ne11=%lld width=%lld "
                    "mmvq_max=%d mmvq_ok=%d mmq_ok=%d rocmfp3_ok=%d node_eligible=%d\n",
                    node->name, ggml_type_name(node->src[0]->type),
                    (long long) node->src[1]->ne[1], (long long) node->ne[2],
                    mmvq_mmid_max, mmid_mmvq_ok, mmid_mmq_ok, mmid_rocmfp3_ok,
                    mmid_mmvq_ok || mmid_mmq_ok || mmid_rocmfp3_ok);
            }
            if (!mmid_mmvq_ok && !mmid_mmq_ok && !mmid_rocmfp3_ok) {
                // under these conditions, the mul_mat_id operation will need to synchronize the stream, so we cannot use CUDA graphs
                // TODO: figure out a way to enable for larger batch sizes, without hurting performance
                // ref: https://github.com/ggml-org/llama.cpp/pull/18958
                use_cuda_graph = false;
#ifndef NDEBUG
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to unsupported node type\n", __func__);
#endif
            }
        }

        // With telemetry on, keep scanning so event=graph is emitted for every
        // MUL_MAT_ID node; the early exit is only a performance shortcut.
        if (!use_cuda_graph && !mmid_telemetry) {
            break;
        }
    }

    return use_cuda_graph;
}

static const void * ggml_cuda_graph_get_key(ggml_cgraph * cgraph) {
    return cgraph->nodes[0];
}

static bool ggml_cuda_graph_update_required(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph) {
    bool res = false;

    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (cgraph->uid != 0 &&
        cgraph->uid == graph->uid) {
        GGML_ASSERT((int)graph->node_props.size() == cgraph->n_nodes);
        return false;
    }

    graph->uid = cgraph->uid;

    // Check if the graph size has changed
    if ((int)graph->node_props.size() != cgraph->n_nodes) {
        res = true;
        graph->node_props.resize(cgraph->n_nodes);
    }

    for (int i = 0; i < cgraph->n_nodes; i++) {
        ggml_cuda_graph::node_properties prop = {};
        memcpy(&prop.node, cgraph->nodes[i], sizeof(ggml_tensor));

        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            if (cgraph->nodes[i]->src[j]) {
                prop.node_src_data_ptrs[j] = cgraph->nodes[i]->src[j]->data;
                memcpy(prop.node_src_ne[j], cgraph->nodes[i]->src[j]->ne, sizeof(prop.node_src_ne[j]));
                memcpy(prop.node_src_nb[j], cgraph->nodes[i]->src[j]->nb, sizeof(prop.node_src_nb[j]));
            }
        }

        const bool prop_changed =
            memcmp(&graph->node_props[i], &prop, sizeof(prop)) != 0;
        if (!res && prop_changed && getenv("GGML_CUDA_GRAPH_DIFF_STATS")) {
            const ggml_cuda_graph::node_properties & old =
                graph->node_props[i];
            ggml_tensor old_node = old.node;
            ggml_tensor new_node = prop.node;
            const bool extra_changed = old_node.extra != new_node.extra;
            old_node.extra = nullptr;
            new_node.extra = nullptr;
            const bool node_without_extra_changed =
                memcmp(&old_node, &new_node, sizeof(ggml_tensor)) != 0;
            const bool src_data_changed =
                memcmp(old.node_src_data_ptrs, prop.node_src_data_ptrs,
                       sizeof(prop.node_src_data_ptrs)) != 0;
            const bool src_ne_changed =
                memcmp(old.node_src_ne, prop.node_src_ne,
                       sizeof(prop.node_src_ne)) != 0;
            const bool src_nb_changed =
                memcmp(old.node_src_nb, prop.node_src_nb,
                       sizeof(prop.node_src_nb)) != 0;
            GGML_LOG_INFO(
                "[cuda-graph-diff] key=%p node=%d/%d name=%s op=%s "
                "extra=%d node_no_extra=%d src_data=%d src_ne=%d src_nb=%d "
                "old_extra=%p new_extra=%p old_data=%p new_data=%p\n",
                graph_key, i, cgraph->n_nodes, prop.node.name,
                ggml_op_name(prop.node.op), (int) extra_changed,
                (int) node_without_extra_changed, (int) src_data_changed,
                (int) src_ne_changed, (int) src_nb_changed,
                old.node.extra, prop.node.extra,
                old.node.data, prop.node.data);
        }
        if (res || prop_changed) {
            graph->node_props[i] = prop;
            res = true;
        }
    }

    return res;
}

static void ggml_cuda_graph_update_executable(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

#if CUDART_VERSION >= 12000
    cudaGraphExecUpdateResultInfo result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &result_info);
#else
    cudaGraphNode_t errorNode;
    cudaGraphExecUpdateResult result_info;
    cudaError_t stat = cudaGraphExecUpdate(graph->instance, graph->graph, &errorNode, &result_info);
#endif // CUDART_VERSION >= 12000

    if (stat == cudaErrorGraphExecUpdateFailure) {
#ifndef NDEBUG
        GGML_LOG_DEBUG("%s: CUDA graph update failed\n", __func__);
#endif

        // The pre-existing graph exec cannot be updated due to violated constraints
        // so instead clear error and re-instantiate
        (void)cudaGetLastError();
        CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
        graph->instance = nullptr;
        CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
    } else {
        GGML_ASSERT(stat == cudaSuccess);
    }
}
#endif // USE_CUDA_GRAPH

static bool ggml_cuda_should_fuse_rope_set_rows(const ggml_tensor * rope,
                                                const ggml_tensor * view,
                                                const ggml_tensor * set_rows) {

    if (rope->op != GGML_OP_ROPE || view->op != GGML_OP_VIEW || set_rows->op != GGML_OP_SET_ROWS) {
        return false;
    }
    if (ggml_get_op_params_i32(set_rows, 0) != 0) {
        return false;
    }
    // ne3 not tested
    if (rope->src[0]->ne[3] != 1) {
        return false;
    }

    if (set_rows->type != GGML_TYPE_F32 && set_rows->type != GGML_TYPE_F16) {
        return false;
    }

    if (set_rows->src[1]->type != GGML_TYPE_I64) {
        return false;
    }

    // The view should flatten two dims of rope into one dim
    if (!ggml_is_contiguous(view) || view->ne[0] != rope->ne[0] * rope->ne[1]) {
        return false;
    }

    // Only norm/neox shaders have the fusion code
    const int mode = ((const int32_t *) rope->op_params)[2];
    if (mode != GGML_ROPE_TYPE_NORMAL && mode != GGML_ROPE_TYPE_NEOX) {
        return false;
    }

    return true;
}

static bool ggml_cuda_topk_moe_fusion(const struct ggml_cgraph * cgraph, int node_idx, ggml_cuda_topk_moe_args & args) {
    args.sigmoid         = false;
    args.softmax         = false;
    args.delayed_softmax = false;
    args.prob_bias       = false;
    args.norm            = false;

    const int      n_nodes = cgraph->n_nodes;
    ggml_tensor ** nodes   = cgraph->nodes;

    if (nodes[node_idx]->op == GGML_OP_SOFT_MAX) {
        args.softmax = true;
    }

    if (nodes[node_idx]->op == GGML_OP_UNARY) {
        if (ggml_get_unary_op(nodes[node_idx]) != GGML_UNARY_OP_SIGMOID) {
            return false;
        }
        args.sigmoid = true;
    }

    if (nodes[node_idx]->op == GGML_OP_ARGSORT) {
        args.delayed_softmax = true;
    }

    node_idx++;

    if (args.sigmoid || args.softmax) {
        // SOFTMAX -> RESHAPE
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_RESHAPE ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx];
        node_idx++;

        if (node_idx >= n_nodes) {
            return false;
        }

        // src of bias add is the unreshaped probs (-2 instead of -1)
        if (nodes[node_idx]->op == GGML_OP_ADD && nodes[node_idx]->src[0] == nodes[node_idx - 2]) {
            args.prob_bias = true;
            node_idx++;
        }
        // RESHAPE/ADD -> ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_ARGSORT) {
            return false;
        }

        if (args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        } else if (!args.prob_bias && nodes[node_idx]->src[0] != nodes[node_idx - 2]) {
            return false;
        }

        node_idx++;

        // ARGSORT-> VIEW
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
                nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_GET_ROWS) {
            return false;
        }

        // GET_ROWS
        if (nodes[node_idx]->src[0] != probs_reshaped || nodes[node_idx]->src[1] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;
    } else if (args.delayed_softmax) {
        if (node_idx - 2 < 0) {
            return false;
        }
        ggml_tensor * probs_reshaped = nodes[node_idx - 2];

        // VIEW->ARGSORT
        if (node_idx >= n_nodes || nodes[node_idx]->op != GGML_OP_VIEW ||
            nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            return false;
        }
        node_idx++;

        // GET_ROWS
        if (node_idx >= n_nodes || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
                nodes[node_idx]->src[0] != probs_reshaped) {
            return false;
        }
        node_idx++;

        static const std::vector<ggml_op> remaining_ops = { GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE };

        for (const ggml_op op : remaining_ops) {
            if (node_idx >= n_nodes || nodes[node_idx]->op != op || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
                return false;
            }
            node_idx++;
        }
    }

    // At this point we can check for norm + scale. Everything is now at least valid till the norm
    if (node_idx >= n_nodes) {
        return true;
    }

    if (nodes[node_idx]->op == GGML_OP_RESHAPE) {
        //check RESHAPE->SUM_ROWS->CLAMP->DIV->RESHAPE
        static const std::vector<ggml_op> norm_ops = { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP };

        args.norm = true;
        for (const ggml_op op : norm_ops) {
            if (nodes[node_idx]->op == op && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
                node_idx++;
            } else {
                args.norm = false;
                return true;
            }
        }

        // DIV <- CLAMP, RESHAPE
        if (nodes[node_idx]->op != GGML_OP_DIV || nodes[node_idx]->src[1] != nodes[node_idx - 1] ||
            nodes[node_idx]->src[0] != nodes[node_idx - 3]) {
            args.norm = false;
            return true;
        }
        node_idx++;

        if (nodes[node_idx]->op != GGML_OP_RESHAPE || nodes[node_idx]->src[0] != nodes[node_idx - 1]) {
            args.norm = false;
            return true;
        }

        node_idx++;
    }

    if (nodes[node_idx]->op == GGML_OP_SCALE && nodes[node_idx]->src[0] == nodes[node_idx - 1]) {
        args.scale = true;
    }

    return true;
}

// returns whether the write (out) nodes overwrite the read nodes in operation
static bool ggml_cuda_check_fusion_memory_ranges(const ggml_cgraph * cgraph,
                                                 const int           node_idx,
                                                 const int           node_count,
                                                 const int *         out_nodes,
                                                 const int           out_count,
                                                 const bool          is_topk_moe = false) {
    auto nodes_overlap = [&](const ggml_tensor * a, const ggml_tensor * b) {
        const int64_t a_start = (int64_t) a->data;
        const int64_t a_end   = a_start + ggml_backend_buft_get_alloc_size(a->buffer->buft, a);

        const int64_t b_start = (int64_t) b->data;
        const int64_t b_end   = b_start + ggml_backend_buft_get_alloc_size(b->buffer->buft, b);

        if ((b_start <= a_start && a_start < b_end) || (a_start <= b_start && b_start < a_end)) {
            return true;
        }

        return false;
    };

    bool is_ok = true;
    // exception for topk-moe, as each row is read entirely before writing
    if (ggml_nrows(cgraph->nodes[node_idx]) == 1 && is_topk_moe) {
        return true;
    }

    for (int i = 0; i < out_count; ++i) {
        const ggml_tensor * dst = cgraph->nodes[out_nodes[i]];

        for (int j = node_idx; j < node_idx + node_count; ++j) {
            // Loop over all srcs of all nodes in the fusion. If the src overlaps
            // the destination and the src is not an intermediate node that's being
            // elided, then disable fusion.

            for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
                const ggml_tensor * src = cgraph->nodes[j]->src[src_idx];

                // qwen4exp graphs also check leaf inputs: they can be recycled after
                // their unfused last use (e.g. RoPE positions reused by the following CONT).
                if (!src || (src->op == GGML_OP_NONE && !ggml_cuda_qwen4exp_graph())) {
                    continue;
                }

                if (nodes_overlap(dst, src)) {
                    bool found = false;

                    for (int k = node_idx; k < j; ++k) {
                        if (cgraph->nodes[k] == src) {
                            found = true;
                            break;
                        }
                    }

                    if (!found) {
                        is_ok = false;
                        break;
                    }
                }
            }
        }
    }

    return is_ok;
}


#include "hc-match.inc"

static bool ggml_cuda_can_fuse(const struct ggml_cgraph *                cgraph,
                               int                                       node_idx,
                               std::initializer_list<enum ggml_op>       ops,
                               std::initializer_list<enum ggml_unary_op> unary_ops) {
#ifndef NDEBUG
    const size_t num_unary = std::count(ops.begin(), ops.end(), GGML_OP_UNARY);
    GGML_ASSERT(unary_ops.size() == num_unary);
#endif

    const auto is_equal = [](const std::initializer_list<enum ggml_op> & list1,
                             const std::initializer_list<enum ggml_op> & list2) {
        return std::equal(list1.begin(), list1.end(), list2.begin(), list2.end());
    };

    std::initializer_list<enum ggml_op> mul_mat_bias_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_MUL_MAT,    GGML_OP_ADD,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_bias_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_MUL_MAT_ID, GGML_OP_ADD_ID, GGML_OP_GLU };

    std::initializer_list<enum ggml_op> mul_mat_id_glu_ops = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_glu_ops    = { GGML_OP_MUL_MAT,    GGML_OP_MUL_MAT,    GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_id_reshape_glu_ops = {
        GGML_OP_MUL_MAT_ID, GGML_OP_RESHAPE,
        GGML_OP_MUL_MAT_ID, GGML_OP_RESHAPE, GGML_OP_GLU };
    std::initializer_list<enum ggml_op> mul_mat_reshape_glu_ops = {
        GGML_OP_MUL_MAT, GGML_OP_RESHAPE,
        GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_GLU };

    if ((is_equal(mul_mat_bias_glu_ops, ops) || is_equal(mul_mat_id_bias_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate      = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_bias = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up        = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_bias   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu           = cgraph->nodes[node_idx + 4];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu, ffn_up_bias, ffn_gate_bias)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_glu_ops, ops) || is_equal(mul_mat_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * ffn_gate = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_up   = cgraph->nodes[node_idx + 1];
        const ggml_tensor * glu      = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_mul_mat(ffn_up, ffn_gate, glu)) {
            int out_nodes[] = { node_idx + 2 };
            return ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, (int)ops.size(), out_nodes, 1);
        }
    }

    if ((is_equal(mul_mat_id_reshape_glu_ops, ops) || is_equal(mul_mat_reshape_glu_ops, ops)) &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 4 })) {
        const ggml_tensor * ffn_gate     = cgraph->nodes[node_idx];
        const ggml_tensor * ffn_gate_glu = cgraph->nodes[node_idx + 1];
        const ggml_tensor * ffn_up       = cgraph->nodes[node_idx + 2];
        const ggml_tensor * ffn_up_glu   = cgraph->nodes[node_idx + 3];
        const ggml_tensor * glu          = cgraph->nodes[node_idx + 4];

        if (ffn_gate_glu->src[0] == ffn_gate &&
            ffn_up_glu->src[0] == ffn_up &&
            ggml_cuda_should_fuse_mul_mat(
                ffn_up, ffn_gate, glu, nullptr, nullptr,
                ffn_up_glu, ffn_gate_glu)) {
            int out_nodes[] = { node_idx + 4 };
            return ggml_cuda_check_fusion_memory_ranges(
                cgraph, node_idx, (int) ops.size(), out_nodes, 1);
        }
    }

    std::initializer_list<enum ggml_op> rope_set_rows_ops = { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS };

    if (is_equal(rope_set_rows_ops, ops) && ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope     = cgraph->nodes[node_idx];
        const ggml_tensor * view     = cgraph->nodes[node_idx + 1];
        const ggml_tensor * set_rows = cgraph->nodes[node_idx + 2];

        if (ggml_cuda_should_fuse_rope_set_rows(rope, view, set_rows)) {
            return true;
        }
    }

    // ROPE (multi-section, F32) -> PERMUTE -> CONT: the rope writes its rows straight into the CONT layout (qwen4exp Q
    // for flash attention). Addresses change, values do not. qwen4exp graphs only.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_ROPE && ops.begin()[1] == GGML_OP_PERMUTE && ops.begin()[2] == GGML_OP_CONT &&
        ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx + 2 })) {
        const ggml_tensor * rope = cgraph->nodes[node_idx];
        const ggml_tensor * perm = cgraph->nodes[node_idx + 1];
        const ggml_tensor * cont = cgraph->nodes[node_idx + 2];
        const int mode = ggml_get_op_params_i32(rope, 2);
        const int outputs[] = { node_idx + 2 };
        return ggml_cuda_qwen4exp_graph() && (mode & GGML_ROPE_TYPE_MROPE) && mode != GGML_ROPE_TYPE_VISION && !(mode & GGML_ROPE_TYPE_TAIL) &&
            rope->type == GGML_TYPE_F32 && rope->src[0]->type == GGML_TYPE_F32 && rope->src[0]->ne[3] == 1 &&
            perm->src[0] == rope && ggml_get_op_params_i32(perm, 0) == 0 &&
            cont->src[0] == perm && cont->type == GGML_TYPE_F32 && ggml_is_contiguous(cont) &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, 3, outputs, 1);
    }

    // dflash: residual ADD + RMS_NORM + MUL. The add output stays live (it is
    // the next residual), so this is a subgraph fusion with two outputs.
    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_ADD && ops.begin()[1] == GGML_OP_RMS_NORM &&
        ops.begin()[2] == GGML_OP_MUL) {
        if (!ggml_can_fuse_subgraph(cgraph, node_idx, ops, { node_idx, node_idx + 2 })) {
            return false;
        }
        const ggml_tensor * add = cgraph->nodes[node_idx];
        const ggml_tensor * rms = cgraph->nodes[node_idx + 1];
        const ggml_tensor * mul = cgraph->nodes[node_idx + 2];
        if (rms->src[0] != add) {
            return false;
        }
        const ggml_tensor * w = nullptr;
        if (mul->src[0] == rms) {
            w = mul->src[1];
        } else if (mul->src[1] == rms) {
            w = mul->src[0];
        } else {
            return false;
        }
        const ggml_tensor * a = add->src[0];
        const ggml_tensor * b = add->src[1];
        if (a->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || w->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32 || rms->type != GGML_TYPE_F32 || mul->type != GGML_TYPE_F32) {
            return false;
        }
        if (!ggml_is_contiguous(a) || !ggml_is_contiguous(b) || !ggml_is_contiguous(w) ||
            !ggml_is_contiguous(add) || !ggml_is_contiguous(mul)) {
            return false;
        }
        if (!ggml_are_same_shape(a, b) || !ggml_are_same_shape(a, add) || !ggml_are_same_shape(a, mul)) {
            return false;
        }
        if (w->ne[0] != a->ne[0] || ggml_nelements(w) != a->ne[0]) {
            return false;
        }
        if (ggml_backend_buft_is_cuda_split(a->buffer->buft) || ggml_backend_buft_is_cuda_split(b->buffer->buft)) {
            return false;
        }
        return true;
    }

    if (!ggml_can_fuse(cgraph, node_idx, ops)) {
        return false;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_SCALE) {
        const ggml_tensor * norm = cgraph->nodes[node_idx];
        const ggml_tensor * scale = cgraph->nodes[node_idx + 1];
        const ggml_tensor * x = norm->src[0];
        int outputs[] = { node_idx + 1 };
        return x->type == GGML_TYPE_F32 && norm->type == GGML_TYPE_F32 && scale->type == GGML_TYPE_F32 &&
            x->ne[0] == 128 && ggml_is_contiguous_rows(x) && ggml_is_contiguous(scale) &&
            ggml_are_same_shape(norm, scale) && scale->src[0] == norm &&
            ggml_cuda_check_fusion_memory_ranges(cgraph, node_idx, 2, outputs, 1);
    }

    if ((ops.size() == 2 || ops.size() == 3) && ops.begin()[0] == GGML_OP_RMS_NORM && ops.begin()[1] == GGML_OP_MUL) {
        const ggml_tensor *rms_norm = cgraph->nodes[node_idx];
        const ggml_tensor *mul      = cgraph->nodes[node_idx+1];
        const ggml_tensor *add      = nullptr;

        if (ops.size() == 3 && ops.begin()[2] == GGML_OP_ADD) {
            add = cgraph->nodes[node_idx+2];
        }

        GGML_ASSERT(rms_norm->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(rms_norm->type == GGML_TYPE_F32);

        //rms norm only supports F32
        if (mul->src[0]->type != GGML_TYPE_F32 ||
            mul->src[1]->type != GGML_TYPE_F32 ||
            mul->type != GGML_TYPE_F32) {
            return false;
        }

        if (add && (add->src[0]->type != GGML_TYPE_F32 ||
            add->src[1]->type != GGML_TYPE_F32 ||
            add->type != GGML_TYPE_F32) ) {
            return false;
        }

        //if rms norm is the B operand, then we don't handle broadcast
        if (rms_norm == mul->src[1] && !ggml_are_same_shape(mul->src[0], rms_norm)) {
            return false;
        }

        //rms_norm kernel assumes contiguous rows
        if (!ggml_is_contiguous_rows(mul->src[0]) || !ggml_is_contiguous_rows(mul->src[1])) {
            return false;
        }

        if (add && (!ggml_is_contiguous(add->src[0]) || !ggml_is_contiguous_rows(add->src[1]))) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_SSM_CONV && ops.begin()[1] == GGML_OP_UNARY
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_SILU) {
        const ggml_tensor * ssm_conv = cgraph->nodes[node_idx];
        const ggml_tensor * silu     = cgraph->nodes[node_idx+1];

        if (ggml_get_op_params_i32(ssm_conv, 0) != 0) {
            // the Specla (1) and dflash step (2, 4) ssm_conv kernels apply SiLU themselves
            return false;
        }

        if (ssm_conv->type != GGML_TYPE_F32 || silu->type != GGML_TYPE_F32) {
            return false;
        }

        return true;
    }

    if (ops.size() == 2 && ops.begin()[0] == GGML_OP_UNARY && ops.begin()[1] == GGML_OP_MUL
     && unary_ops.size() == 1 && (unary_ops.begin()[0] == GGML_UNARY_OP_SILU || unary_ops.begin()[0] == GGML_UNARY_OP_SIGMOID || unary_ops.begin()[0] == GGML_UNARY_OP_SOFTPLUS)) {
        const ggml_tensor * unary = cgraph->nodes[node_idx];
        const ggml_tensor * mul   = cgraph->nodes[node_idx+1];

        if (ggml_get_unary_op(unary) != unary_ops.begin()[0]) {
            return false;
        }

        if (unary->type != GGML_TYPE_F32 && unary->type != GGML_TYPE_F16) {
            return false;
        }

        if (unary->type != mul->type) {
            return false;
        }

        const ggml_tensor * other = (mul->src[0] == unary) ? mul->src[1] : mul->src[0];
        if (other->type != unary->type) {
            return false;
        }
        if (!ggml_is_contiguous_1(other) || !ggml_is_contiguous_1(unary->src[0]) || !ggml_are_same_shape(other, unary)) {
            return false;
        }

        return true;
    }

    if (ops.size() == 3 && ops.begin()[0] == GGML_OP_SCALE && ops.begin()[1] == GGML_OP_UNARY && ops.begin()[2] == GGML_OP_SCALE
     && unary_ops.size() == 1 && unary_ops.begin()[0] == GGML_UNARY_OP_TANH) {
        const ggml_tensor *scale  = cgraph->nodes[node_idx];
        const ggml_tensor *tanh   = cgraph->nodes[node_idx+1];
        const ggml_tensor *scale2 = cgraph->nodes[node_idx+2];

        GGML_ASSERT(scale->src[0]->type == GGML_TYPE_F32);
        GGML_ASSERT(scale->type == GGML_TYPE_F32);

        if (ggml_get_unary_op(tanh) != GGML_UNARY_OP_TANH) {
            return false;
        }

        // Check for bias
        if (ggml_get_op_params_f32(scale, 1) != 0.0f || ggml_get_op_params_f32(scale2, 1) != 0.0f) {
            return false;
        }

        return true;
    }

    return false;
}

// A CPY node that ggml_cuda_cpy lowers to one device memcpy: same type and
// both ends contiguous.
// The batched kernel treats both operands as one contiguous range in this
// device's memory, so split and host buffers keep the per-node path.
static bool ggml_cuda_tensor_on_device_buffer(const ggml_tensor * t, int device) {
    return t->buffer && t->buffer->buft == ggml_backend_cuda_buffer_type(device);
}

static bool ggml_cuda_cpy_is_plain_copy(const ggml_tensor * node, int device) {
    if (node->op != GGML_OP_CPY) {
        return false;
    }
    const ggml_tensor * src = node->src[0];
    const ggml_tensor * dst = node->src[1];
    return src && dst && src->type == dst->type &&
        ggml_cuda_tensor_on_device_buffer(src, device) &&
        ggml_cuda_tensor_on_device_buffer(dst, device) &&
        ggml_is_contiguous(src) && ggml_is_contiguous(dst) &&
        ggml_nbytes(src) == ggml_nbytes(dst) && ggml_nbytes(src) > 0;
}

// Integer addresses: relational comparison of pointers into different
// allocations is unspecified in C++.
static bool ggml_cuda_byte_ranges_overlap(const void * a, size_t an, const void * b, size_t bn) {
    const uintptr_t pa = (uintptr_t) a;
    const uintptr_t pb = (uintptr_t) b;
    return pa < pb + bn && pb < pa + an;
}

// Nodes the evaluation loops skip; a copy run may step over them.
static bool ggml_cuda_node_is_noop(const ggml_tensor * node) {
    return ggml_cuda_node_launches_nothing(node) || (node->flags & GGML_TENSOR_FLAG_COMPUTE) == 0;
}

// ── DS4 HC sub-block boundary in one launch ──────────────────────────────
// Matches, at node i, the six launches the graph builds between a staggered
// HC sub-block and the next one (views between them launch nothing):
//   n1 = RMS_NORM(R)          mm = MUL_MAT(fn F16, n1)       pre = DS4_HC pre(mm, base, R)
//   post = DS4_HC post(R, block_out, split = pre[n_embd:])   coll = DS4_HC collapse(post, pre[n_embd:n_embd+n_hc])
//   n2 = RMS_NORM(coll)       out = MUL(n2, w)
// and runs ggml_cuda_ds4_hc_boundary, which writes post and out (and pre
// when anything outside the group reads it) bit-identically. n1, mm, coll
// and n2 must have no reader outside the group.

static int32_t ggml_cuda_graph_use_count(const ggml_cgraph * cgraph, const ggml_tensor * t) {
    const size_t pos = ggml_hash_find(&cgraph->visited_hash_set, t);
    if (pos == GGML_HASHSET_FULL || !ggml_bitset_get(cgraph->visited_hash_set.used, pos) ||
        cgraph->visited_hash_set.keys[pos] != t) {
        return -1;
    }
    return cgraph->use_counts[pos];
}

// A node computed inside a fused group whose value nothing else reads.
static bool ggml_cuda_elidable(const ggml_cgraph * cgraph, const ggml_tensor * t, int32_t uses) {
    return t && !t->view_src && (t->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
           ggml_cuda_graph_use_count(cgraph, t) == uses;
}

// Row stride in floats of a [ne0, T] F32 tensor whose rows are dense.
static int64_t ggml_cuda_f32_row_stride(const ggml_tensor * t) {
    return t->ne[1] > 1 ? (int64_t) (t->nb[1] / sizeof(float)) : t->ne[0];
}

// Whether ggml_cuda_mul_mat runs this MUL_MAT node on its plain single-device
// MMVQ branch, by the same tests it dispatches with. A fusion that runs MMVQ
// in the node's place, or hands MMVQ a q8_1 activation, must decline
// otherwise: another kernel would give other bits than the unfused graph.
static bool ggml_cuda_mul_mat_takes_mmvq(const ggml_backend_cuda_context & ctx, const ggml_tensor * mm) {
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    if (mm->op != GGML_OP_MUL_MAT || ggml_backend_buft_is_cuda_split(src0->buffer->buft) ||
        !ggml_cuda_mul_mat_vec_q_eligible(src0, src1, mm)) {
        return false;
    }
#if defined(GGML_USE_HIP)
    if (ggml_cuda_mul_mat_bf16_shadow(src0, src1, mm) != nullptr) {
        return false;
    }
#endif // defined(GGML_USE_HIP)
    // MMQ's own conditions reduce to this one for an MMVQ-eligible product.
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    return !(ggml_cuda_mul_mat_prefers_mmq(src0, src1, cc) &&
             ggml_cuda_should_use_mmq(mm, cc, src1->ne[1], /*n_experts=*/0));
}

// When the node at `idx` (contiguous F32 rows) is read next by a quantized
// matmul, its producer can write the q8_1 form MMVQ would quantize it to:
// this registers a memo entry under MMVQ's key and returns its buffer (null
// when not worthwhile). Rows are padded to MATRIX_ROW_PADDING as MMVQ pads them.
static void ggml_cuda_q8_memo_for_producer(ggml_backend_cuda_context & ctx, const ggml_cgraph * cgraph,
                                           int idx, void ** q8_out, int * ncols_q8) {
    *q8_out = nullptr;
    *ncols_q8 = 0;
    const ggml_tensor * t = cgraph->nodes[idx];
    if (!ggml_cuda_luce_q8_memo_on() || !ctx.stream_context().concurrent_events.empty() ||
        t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) || t->buffer == nullptr ||
        t->ne[0] % QK8_1 != 0) {
        return;
    }
    int j = idx + 1;
    while (j < cgraph->n_nodes && ggml_cuda_node_is_noop(cgraph->nodes[j])) ++j;
    if (j >= cgraph->n_nodes) return;
    const ggml_tensor * c = cgraph->nodes[j];
    if ((c->op != GGML_OP_MUL_MAT && c->op != GGML_OP_MUL_MAT_ID) || !ggml_is_quantized(c->src[0]->type)) return;
    // MXFP8's native and BF16 fallback paths read the original F32 producer
    // output, never MMVQ's q8 memo. Emitting one is both wasted work and an
    // undeclared retained owner (the MXFP8 sizing branch correctly has M=0).
    if (c->src[0]->type == GGML_TYPE_MXFP8) return;
    const ggml_tensor * src1 = c->src[1];
    while (src1 && src1->op == GGML_OP_RESHAPE && src1 != t) src1 = src1->src[0];
    if (src1 != t) return;
    const int64_t padded = GGML_PAD(t->ne[0], MATRIX_ROW_PADDING);
    const int64_t nrows = ggml_nrows(t);
    ggml_backend_cuda_context::luce_q8_memo_entry ent;
    ent.src1_node = (const void *) t;
    ent.src1_data = t->data;
    ent.src0_type = -1;
    ent.ne[0] = t->ne[0]; ent.ne[1] = nrows; ent.ne[2] = 1; ent.ne[3] = 1;
    ent.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), (size_t) nrows * padded / QK8_1 * sizeof(block_q8_1), ggml_cuda_pool_alloc<char>::lifetime::retained);
    *q8_out = ent.buf->ptr;
    *ncols_q8 = (int) padded;
    ctx.luce_q8_memo.push_back(std::move(ent));
}

// RMS_NORM, MUL (one F32 weight row), a forward NORMAL/TAIL ROPE of that and
// an F16 copy of the ROPE result (the per-token K/V latent the flash lanes
// read) in one launch; the ROPE output is still written for its other readers.
static int ggml_cuda_try_rms_norm_rope_f16(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    auto next = [&](int j) {
        while (j < n && ggml_cuda_node_is_noop(cgraph->nodes[j])) ++j;
        return j;
    };
    ggml_tensor * norm = cgraph->nodes[i];
    if (i + 1 >= n) return -1;
    ggml_tensor * mul = cgraph->nodes[i + 1];
    if (mul->op != GGML_OP_MUL || mul->src[0] != norm) return -1;
    const int i_rope = next(i + 2); if (i_rope >= n) return -1;
    ggml_tensor * rope = cgraph->nodes[i_rope];
    const int i_cpy = next(i_rope + 1); if (i_cpy >= n) return -1;
    ggml_tensor * cpy = cgraph->nodes[i_cpy];
    if (rope->op != GGML_OP_ROPE || cpy->op != GGML_OP_CPY) return -1;
    if (((const int32_t *) rope->op_params)[15] != 0) return -1;

    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mul->src[1];
    const int64_t ncols = x->ne[0];
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1 ||
        !ggml_is_contiguous(norm) || !ggml_is_contiguous(mul) ||
        w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != ncols || ggml_nrows(w) != 1 ||
        !ggml_cuda_rms_norm_rope_f16_supported((int) ncols)) return -1;
    // rope reads mul (directly or through one reshape) and copies to F16.
    const ggml_tensor * rope_src = rope->src[0];
    if (rope_src != mul && !(rope_src->op == GGML_OP_RESHAPE && rope_src->src[0] == mul &&
                             ggml_cuda_graph_use_count(cgraph, rope_src) == 1)) return -1;
    const int mode = ((const int32_t *) rope->op_params)[2];
    if ((mode & ~GGML_ROPE_TYPE_TAIL) != GGML_ROPE_TYPE_NORMAL || rope->src[2] != nullptr ||
        rope->type != GGML_TYPE_F32 || rope_src->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope) ||
        rope_src->ne[0] != ncols || ggml_nrows(rope_src) != ggml_nrows(x) || rope_src->ne[3] != 1 ||
        rope->src[1]->type != GGML_TYPE_I32) return -1;
    const ggml_tensor * cpy_src = cpy->src[0];
    if (cpy_src != rope && !(cpy_src->op == GGML_OP_RESHAPE && cpy_src->src[0] == rope)) return -1;
    if (cpy->type != GGML_TYPE_F16 || !ggml_is_contiguous(cpy) || ggml_nelements(cpy) != ggml_nelements(rope)) return -1;
    // The CPY node writes into its src[1] (ggml_cpy's destination); ggml_cast's
    // is the node itself.
    if (cpy->src[1] && cpy->src[1]->data != cpy->data) return -1;
    if (!ggml_cuda_elidable(cgraph, norm, 1) || !ggml_cuda_elidable(cgraph, mul, 1)) return -1;

    ggml_cuda_rms_norm_rope_f16(ctx, norm, mul, rope, cpy);
    return i_cpy;
}

// Read once before graph sizing/capture. Changing this qualification policy
// after backend initialization is unsupported; cached graph identity stays stable.
static bool ggml_cuda_hc_f32_rms_dot_enabled() {
    static const bool enabled = [] {
        const char * value = std::getenv("LUCE_DS41_HC_F32_RMS_DOT");
        return value && std::strcmp(value, "1") == 0;
    }();
    return enabled;
}

static bool ggml_cuda_hc_f32_fn_name(const char * name) {
    if (std::strncmp(name, "blk.", 4) != 0) return false;
    const char * p = name + 4;
    if (*p < '0' || *p > '9') return false;
    do { ++p; } while (*p >= '0' && *p <= '9');
    return std::strcmp(p, ".hc_attn_fn.weight") == 0 ||
           std::strcmp(p, ".hc_ffn_fn.weight") == 0;
}

// Metadata-only predicate shared by execution and conservative pool sizing.
// Never inspect payload addresses here: metadata producers have no allocation.
static int ggml_cuda_hc_f32_rms_dot_match(const ggml_cgraph * graph, int i, int device) {
    if (!ggml_cuda_hc_f32_rms_dot_enabled() ||
        ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_OFFSET_AMD + 0x1151) return -1;
    const ggml_tensor * norm = graph->nodes[i];
    if (norm->op != GGML_OP_RMS_NORM || !norm->src[0] ||
        !ggml_cuda_elidable(graph, norm, 1)) return -1;
    int j = i + 1;
    while (j < graph->n_nodes && ggml_cuda_node_is_noop(graph->nodes[j])) ++j;
    if (j >= graph->n_nodes) return -1;
    const ggml_tensor * mm = graph->nodes[j];
    const ggml_tensor * x = norm->src[0];
    const ggml_tensor * w = mm->src[0];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != norm || !w ||
        ggml_get_op_params_i32(mm, 0) != GGML_PREC_DEFAULT ||
        x->type != GGML_TYPE_F32 || norm->type != GGML_TYPE_F32 ||
        w->type != GGML_TYPE_F32 || mm->type != GGML_TYPE_F32 ||
        x->view_src || w->view_src || mm->view_src ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(norm) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(mm) ||
        !ggml_cuda_hc_f32_fn_name(w->name)) return -1;
    float eps;
    memcpy(&eps, norm->op_params, sizeof(eps));
    if (!std::isfinite(eps) || eps <= 0.0f) return -1;
    const int64_t nx[] = {20480, 2048, 1, 1}, nw[] = {20480, 24, 1, 1}, nm[] = {24, 2048, 1, 1};
    for (int d = 0; d < 4; ++d) {
        if (x->ne[d] != nx[d] || norm->ne[d] != nx[d] ||
            w->ne[d] != nw[d] || mm->ne[d] != nm[d]) return -1;
    }
    return j;
}

static bool ggml_cuda_hc_f32_local(const ggml_tensor * t, int device) {
    return t && t->data && t->buffer && ggml_backend_buft_is_cuda(t->buffer->buft) &&
        static_cast<const ggml_backend_cuda_buffer_context *>(t->buffer->context)->device == device;
}

static bool ggml_cuda_hc_f32_overlap(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t ap = reinterpret_cast<uintptr_t>(a->data), bp = reinterpret_cast<uintptr_t>(b->data);
    const size_t an = ggml_nbytes(a), bn = ggml_nbytes(b);
    if (an > UINTPTR_MAX - ap || bn > UINTPTR_MAX - bp) return true;
    return ap < bp + bn && bp < ap + an;
}

static int ggml_cuda_try_hc_f32_rms_dot(ggml_backend_cuda_context & ctx, ggml_cgraph * graph, int i) {
    const int j = ggml_cuda_hc_f32_rms_dot_match(graph, i, ctx.device);
    if (j < 0) return -1;
    ggml_tensor * norm = graph->nodes[i], * mm = graph->nodes[j];
    const ggml_tensor * tensors[] = {norm->src[0], mm->src[0], norm, mm};
    for (int a = 0; a < 4; ++a) {
        if (!ggml_cuda_hc_f32_local(tensors[a], ctx.device)) return -1;
        for (int b = 0; b < a; ++b) if (ggml_cuda_hc_f32_overlap(tensors[a], tensors[b])) return -1;
    }
    float eps;
    memcpy(&eps, norm->op_params, sizeof(eps));
    ggml_cuda_ds4_hc_f32_rms_dot(ctx, static_cast<const float *>(norm->src[0]->data),
        static_cast<const float *>(mm->src[0]->data), static_cast<float *>(mm->data), eps);
    return j;
}

// A prefill band's HC mix: RMS_NORM read only by a MUL_MAT against the 24
// F16 mix rows, in one pass over the residual (ggml_cuda_ds4_rms_norm_mix)
// instead of a norm, an F16 copy and a GEMM of 24 rows. Only for bands of 64
// tokens or more: decode and verify keep their batch-invariant products.
static int ggml_cuda_try_ds4_rms_norm_mix(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * norm = cgraph->nodes[i];
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_node_is_noop(cgraph->nodes[j])) ++j;
    if (j >= cgraph->n_nodes) return -1;
    ggml_tensor * mm = cgraph->nodes[j];
    const ggml_tensor * x = norm->src[0];
    if (mm->op != GGML_OP_MUL_MAT || mm->src[1] != norm || mm->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(mm)) return -1;
    const ggml_tensor * w = mm->src[0];
    if (x->type != GGML_TYPE_F32 || x->nb[0] != sizeof(float) || x->ne[2] != 1 || x->ne[3] != 1 ||
        x->ne[1] < 64 || !ggml_is_contiguous(norm) ||
        w->type != GGML_TYPE_F16 || w->nb[0] != sizeof(half) || w->ne[0] != x->ne[0] ||
        w->ne[2] != 1 || w->ne[3] != 1 || mm->ne[1] != x->ne[1] ||
        !ggml_cuda_ds4_rms_norm_mix_supported(x->ne[0], w->ne[1]) ||
        !ggml_cuda_elidable(cgraph, norm, 1)) return -1;
    float eps = 0.0f;
    memcpy(&eps, norm->op_params, sizeof(float));
    ggml_cuda_ds4_rms_norm_mix(ctx, (const float *) x->data, (int64_t) (x->nb[1] / sizeof(float)),
                               (const half *) w->data, (int64_t) (w->nb[1] / sizeof(half)),
                               (float *) mm->data, (int64_t) (mm->nb[1] / sizeof(float)),
                               x->ne[0], w->ne[1], x->ne[1], eps);
    return j;
}

// A CONT of a strided F32 view read only by a quantized matmul that takes
// MMVQ: MMVQ would quantize the contiguous copy, so quantize the view itself
// into its memo entry (the same q8_1 bytes: rows of whole, unpadded blocks in
// the same flattened order) and run the matmul on it, without the copy
// launch. The copy's output is never materialized, so it must have no other
// reader.
static int ggml_cuda_try_cont_into_mmvq(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    ggml_tensor * c = cgraph->nodes[i];
    if (c->op != GGML_OP_CONT) return -1;
    const ggml_tensor * v = c->src[0];
    if (c->type != GGML_TYPE_F32 || v->type != GGML_TYPE_F32 || !ggml_is_contiguous(c) ||
        v->nb[0] != sizeof(float) || ggml_is_contiguous(v)) return -1;
    if (!ggml_cuda_luce_q8_memo_on() || !ctx.stream_context().concurrent_events.empty() ||
        c->buffer == nullptr) return -1;
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_node_is_noop(cgraph->nodes[j])) ++j;
    if (j >= cgraph->n_nodes) return -1;
    ggml_tensor * mm = cgraph->nodes[j];
    if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32) return -1;
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    // src1 is c or a chain of single-reader reshapes of it.
    const ggml_tensor * walk = src1;
    while (walk != c && walk->op == GGML_OP_RESHAPE && walk->src[0] &&
           ggml_cuda_graph_use_count(cgraph, walk) == 1) {
        walk = walk->src[0];
    }
    if (walk != c || !ggml_is_contiguous(src1) || !ggml_cuda_elidable(cgraph, c, 1)) return -1;
    if (!ggml_cuda_mul_mat_takes_mmvq(ctx, mm)) return -1;
    // Whole unpadded q8_1 rows on both sides.
    if (v->ne[0] % MATRIX_ROW_PADDING != 0 || src1->ne[0] % MATRIX_ROW_PADDING != 0 ||
        src1->ne[0] % v->ne[0] != 0) return -1;

    ggml_backend_cuda_context::luce_q8_memo_entry ent;
    ent.src1_node = (const void *) c;
    ent.src1_data = c->data;
    ent.src0_type = -1;
    ent.ne[0] = src1->ne[0]; ent.ne[1] = ggml_nrows(src1); ent.ne[2] = 1; ent.ne[3] = 1;
    ent.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(
        ctx.pool(), (size_t) ggml_nelements(c) / QK8_1 * sizeof(block_q8_1), ggml_cuda_pool_alloc<char>::lifetime::retained);
    char * q8 = ent.buf->ptr;
    ctx.luce_q8_memo.push_back(std::move(ent));
    quantize_row_q8_1_cuda((const float *) v->data, nullptr, q8, src0->type, v->ne[0],
                           v->nb[1] / sizeof(float), v->nb[2] / sizeof(float), v->nb[3] / sizeof(float),
                           v->ne[0], v->ne[1], v->ne[2], v->ne[3], ctx.stream());
    ggml_cuda_mul_mat_vec_q(ctx, src0, src1, nullptr, mm, nullptr);
    return j;
}

// A forward NORMAL/TAIL ROPE whose output [D, H, T] is read next by an MMVQ
// matmul through a grouped view [D * hpg, T, H / hpg] (the DS4 grouped output
// projection): the rope writes the q8_1 form MMVQ would quantize that view to,
// under MMVQ's memo key, so the matmul skips its quantize launch.
static bool ggml_cuda_try_rope_q8(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const ggml_tensor * rope = cgraph->nodes[i];
    const ggml_tensor * x = rope->src[0];
    if (((const int32_t *) rope->op_params)[15] != 0) return false;
    const int mode = ((const int32_t *) rope->op_params)[2];
    if ((mode & ~GGML_ROPE_TYPE_TAIL) != GGML_ROPE_TYPE_NORMAL || rope->src[2] != nullptr ||
        rope->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(rope) ||
        x->nb[0] != sizeof(float) || rope->ne[3] != 1 || rope->ne[0] % QK8_1 != 0 ||
        rope->src[1]->type != GGML_TYPE_I32 || rope->buffer == nullptr) return false;
    if (!ggml_cuda_luce_q8_memo_on() || !ctx.stream_context().concurrent_events.empty()) return false;
    int j = i + 1;
    while (j < cgraph->n_nodes && ggml_cuda_node_is_noop(cgraph->nodes[j])) ++j;
    if (j >= cgraph->n_nodes) return false;
    const ggml_tensor * mm = cgraph->nodes[j];
    if (mm->op != GGML_OP_MUL_MAT || mm->type != GGML_TYPE_F32) return false;
    const ggml_tensor * src0 = mm->src[0];
    const ggml_tensor * src1 = mm->src[1];
    const int64_t D = rope->ne[0], H = rope->ne[1], T = rope->ne[2];
    const int64_t G = src1->ne[0];
    if (src1->type != GGML_TYPE_F32 || src1->data != rope->data || ggml_is_contiguous(src1) ||
        G % D != 0 || G % MATRIX_ROW_PADDING != 0 || H % (G / D) != 0 ||
        src1->ne[1] != T || src1->ne[2] != H / (G / D) || src1->ne[3] != 1 ||
        src1->nb[0] != sizeof(float) || src1->nb[1] != (size_t) (D * H) * sizeof(float) ||
        src1->nb[2] != (size_t) G * sizeof(float)) return false;
    if (!ggml_cuda_mul_mat_takes_mmvq(ctx, mm)) return false;

    ggml_backend_cuda_context::luce_q8_memo_entry ent;
    ent.src1_node = (const void *) src1;
    ent.src1_data = src1->data;
    ent.src0_type = (int) src0->type;
    ent.ne[0] = src1->ne[0]; ent.ne[1] = src1->ne[1]; ent.ne[2] = src1->ne[2]; ent.ne[3] = src1->ne[3];
    ent.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(
        ctx.pool(), (size_t) ggml_nelements(src1) / QK8_1 * sizeof(block_q8_1), ggml_cuda_pool_alloc<char>::lifetime::retained);
    void * q8 = ent.buf->ptr;
    ctx.luce_q8_memo.push_back(std::move(ent));
    ggml_cuda_rope_q8(ctx, rope, q8, (int) (G / D));
    return true;
}

static int ggml_cuda_try_ds4_hc_boundary(ggml_backend_cuda_context & ctx, ggml_cgraph * cgraph, int i) {
    const int n = cgraph->n_nodes;
    // The next node at or after j that launches something.
    auto next = [&](int j) {
        while (j < n && ggml_cuda_node_is_noop(cgraph->nodes[j])) ++j;
        return j;
    };
    const auto is_hc = [](const ggml_tensor * t, int mode) {
        return t->op == GGML_OP_DS4_HC && ggml_get_op_params_i32(t, 0) == mode;
    };

    ggml_tensor * n1 = cgraph->nodes[i];
    if (n1->op != GGML_OP_RMS_NORM) return -1;
    const int i_mm = next(i + 1);   if (i_mm >= n) return -1;
    ggml_tensor * mm = cgraph->nodes[i_mm];
    const int i_pre = next(i_mm + 1);  if (i_pre >= n) return -1;
    ggml_tensor * pre = cgraph->nodes[i_pre];
    const int i_post = next(i_pre + 1); if (i_post >= n) return -1;
    ggml_tensor * post = cgraph->nodes[i_post];
    const int i_coll = next(i_post + 1); if (i_coll >= n) return -1;
    ggml_tensor * coll = cgraph->nodes[i_coll];
    const int i_n2 = next(i_coll + 1); if (i_n2 >= n) return -1;
    ggml_tensor * n2 = cgraph->nodes[i_n2];
    const int i_out = next(i_n2 + 1); if (i_out >= n) return -1;
    ggml_tensor * out = cgraph->nodes[i_out];

    if (mm->op != GGML_OP_MUL_MAT || !is_hc(pre, 0) || !is_hc(post, 1) || !is_hc(coll, 6) ||
        n2->op != GGML_OP_RMS_NORM || out->op != GGML_OP_MUL) {
        return -1;
    }
    const int n_embd = ggml_get_op_params_i32(pre, 1);
    const int n_hc   = ggml_get_op_params_i32(pre, 2);
    const int64_t T  = post->ne[1];
    const int64_t ncols_hc = (int64_t) n_embd * n_hc;
    const int mix_dim = 2 * n_hc + n_hc * n_hc;

    // R: the streams n1 normalizes, pre mixes and post carries.
    const ggml_tensor * R = n1->src[0];
    const ggml_tensor * fn = mm->src[0];
    if (R->type != GGML_TYPE_F32 || R->nb[0] != sizeof(float) || R->ne[0] != ncols_hc ||
        R->ne[1] != T || R->ne[2] != 1 || R->ne[3] != 1) return -1;
    if (n1->ne[1] != T || !ggml_is_contiguous(n1)) return -1;
    const ggml_tensor * pre_R  = pre->src[2];
    const ggml_tensor * post_R = post->src[0];
    const int64_t R_stride = ggml_cuda_f32_row_stride(R);
    for (const ggml_tensor * r : {pre_R, post_R}) {
        if (r->data != R->data || r->nb[0] != sizeof(float) || ggml_cuda_f32_row_stride(r) != R_stride) return -1;
    }
    // mm: the F16 fn product MMVF would run with half accumulation.
    if (fn->type != GGML_TYPE_F16 || mm->src[1] != n1 || mm->type != GGML_TYPE_F32 ||
        fn->ne[0] != ncols_hc || fn->ne[1] != mix_dim || fn->ne[2] != 1 || fn->ne[3] != 1 ||
        mm->ne[1] != T || T > MMVF_MAX_BATCH_SIZE || !ggml_is_contiguous(mm) ||
        ggml_backend_buft_is_cuda_split(fn->buffer->buft) || ggml_mul_mat_is_grouped_src(mm)) return -1;
    const int cc = ggml_cuda_info().devices[ctx.device].cc;
    if (!ggml_cuda_should_use_mmvf(fn->type, cc, fn->ne, fn->nb, T) ||
        !fast_fp16_available(cc) || ggml_prec(mm->op_params[0]) != GGML_PREC_DEFAULT) return -1;
    const int mmv_block = ggml_cuda_mmvf_block_size(ctx.device, ncols_hc, mix_dim, T, /*f16_half_acc=*/true);
    if (!ggml_cuda_ds4_hc_boundary_supported(n_hc, n_embd, mmv_block)) return -1;
    // pre reads mm (directly or through one reshape).
    const ggml_tensor * mix = pre->src[0];
    if (mix != mm) {
        if (mix->op != GGML_OP_RESHAPE || mix->src[0] != mm || ggml_cuda_graph_use_count(cgraph, mix) != 1) return -1;
    }
    const ggml_tensor * base = pre->src[1];
    if (base->type != GGML_TYPE_F32 || !ggml_is_contiguous(base) || base->ne[0] < mix_dim) return -1;
    if (pre->ne[0] != n_embd + mix_dim || (T > 1 && pre->ne[1] != T) || !ggml_is_contiguous(pre) || T > 64) return -1;
    const int64_t pre_stride = (int64_t) (n_embd + mix_dim);
    // post: block_out and pre's split.
    const ggml_tensor * block_out = post->src[1];
    const ggml_tensor * split = post->src[2];
    if (block_out->type != GGML_TYPE_F32 || block_out->nb[0] != sizeof(float) || block_out->ne[0] != n_embd) return -1;
    if (ggml_get_op_params_i32(post, 1) != n_embd || ggml_get_op_params_i32(post, 2) != n_hc ||
        !ggml_is_contiguous(post)) return -1;
    const char * pre_split = (const char *) pre->data + (size_t) n_embd * sizeof(float);
    if (split->data != pre_split || (T > 1 && split->nb[1] != pre->nb[1])) return -1;
    // coll: the collapse of post with pre's own pre coefficients.
    const ggml_tensor * coll_pre = coll->src[1];
    if (coll->src[0] != post || coll_pre->data != pre_split || coll_pre->ne[0] != n_hc ||
        (T > 1 && coll_pre->nb[1] != pre->nb[1]) || ggml_get_op_params_i32(coll, 1) != n_embd ||
        ggml_get_op_params_i32(coll, 2) != n_hc || !ggml_is_contiguous(coll)) return -1;
    // n2, out: rms_norm(coll) * w with w one F32 row.
    const ggml_tensor * w = out->src[1];
    if (n2->src[0] != coll || out->src[0] != n2 || !ggml_is_contiguous(out) || out->ne[0] != n_embd ||
        w->type != GGML_TYPE_F32 || !ggml_is_contiguous(w) || w->ne[0] != n_embd || ggml_nrows(w) != 1) return -1;
    // Elided intermediates have no reader outside the group.
    if (!ggml_cuda_elidable(cgraph, n1, 1) || !ggml_cuda_elidable(cgraph, mm, 1) ||
        !ggml_cuda_elidable(cgraph, coll, 1) || !ggml_cuda_elidable(cgraph, n2, 1)) return -1;
    // pre is written unless its only reader is the split view, read only by
    // post and by the view of its pre coefficients that only coll reads.
    const bool write_pre = !(
        ggml_cuda_graph_use_count(cgraph, pre) == 1 && (pre->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        split->op == GGML_OP_VIEW && split->src[0] == pre && (split->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 &&
        ggml_cuda_graph_use_count(cgraph, split) == 2 &&
        coll_pre->op == GGML_OP_VIEW && coll_pre->src[0] == split &&
        (coll_pre->flags & GGML_TENSOR_FLAG_OUTPUT) == 0 && ggml_cuda_graph_use_count(cgraph, coll_pre) == 1);

    float eps_hc = 0.0f, eps_out = 0.0f;
    memcpy(&eps_hc, n1->op_params, sizeof(float));
    memcpy(&eps_out, n2->op_params, sizeof(float));
    // out feeds the next sub-block's quantized projections: hand MMVQ its
    // q8_1 form, written by the same launch, under MMVQ's memo key.
    void * q8_out = nullptr;
    if (ggml_cuda_luce_q8_memo_on() && ctx.stream_context().concurrent_events.empty() &&
        n_embd % MATRIX_ROW_PADDING == 0 && out->buffer != nullptr) {
        ggml_backend_cuda_context::luce_q8_memo_entry ent;
        ent.src1_node = (const void *) out;
        ent.src1_data = out->data;
        ent.src0_type = -1;
        ent.ne[0] = n_embd; ent.ne[1] = T; ent.ne[2] = 1; ent.ne[3] = 1;
        const size_t q8_bytes = (size_t) T * n_embd * sizeof(block_q8_1) / QK8_1;
        ent.buf = std::make_unique<ggml_cuda_pool_alloc<char>>(ctx.pool(), q8_bytes, ggml_cuda_pool_alloc<char>::lifetime::retained);
        q8_out = ent.buf->ptr;
        ctx.luce_q8_memo.push_back(std::move(ent));
    }
    ggml_cuda_ds4_hc_boundary(
        ctx, (int) T, n_hc, mmv_block,
        (const float *) R->data, R_stride,
        (const half *) fn->data, (int64_t) (fn->nb[1] / sizeof(half)),
        (const float *) base->data,
        (const float *) block_out->data, ggml_cuda_f32_row_stride(block_out),
        (const float *) w->data,
        (float *) pre->data, pre_stride,
        (float *) post->data, ggml_cuda_f32_row_stride(post),
        (float *) out->data, ggml_cuda_f32_row_stride(out),
        n_embd, eps_hc, eps_out, ggml_get_op_params_i32(pre, 3),
        ggml_get_op_params_f32(pre, 4), ggml_get_op_params_f32(pre, 5), ggml_get_op_params_f32(pre, 6),
        write_pre, q8_out);
    return i_out;
}

static thread_local size_t g_copy_batch_run_count = 0;

size_t ggml_backend_cuda_get_copy_batch_run_count(void) {
    return g_copy_batch_run_count;
}

// Starting at plain copy node i, gather the following plain copies whose byte
// ranges are independent of every copy already gathered (no destination
// overlaps another destination or any source), and issue them as one batched
// launch. Returns the index of the last node consumed, or -1 when the run has
// a single copy and the normal path should handle it.
static int ggml_cuda_try_batch_copies(ggml_cgraph * cgraph, int i, int device, cudaStream_t stream) {
    constexpr int kMaxRun = ggml_cuda_copy_batch_max;  // one run, one launch
    ggml_cuda_copy_desc descs[kMaxRun];
    int n = 0;
    int last = -1;
    for (int j = i; j < cgraph->n_nodes && n < kMaxRun; ++j) {
        const ggml_tensor * node = cgraph->nodes[j];
        if (j > i && ggml_cuda_node_is_noop(node)) {
            continue;
        }
        if (!ggml_cuda_cpy_is_plain_copy(node, device)) {
            break;
        }
        const void * src = node->src[0]->data;
        void * dst = node->src[1]->data;
        const size_t nbytes = ggml_nbytes(node->src[0]);
        bool independent = !ggml_cuda_byte_ranges_overlap(src, nbytes, dst, nbytes);
        for (int k = 0; k < n && independent; ++k) {
            independent =
                !ggml_cuda_byte_ranges_overlap(dst, nbytes, descs[k].dst, descs[k].nbytes) &&
                !ggml_cuda_byte_ranges_overlap(dst, nbytes, descs[k].src, descs[k].nbytes) &&
                !ggml_cuda_byte_ranges_overlap(src, nbytes, descs[k].dst, descs[k].nbytes);
        }
        if (!independent) {
            break;
        }
        descs[n++] = {src, dst, nbytes};
        last = j;
    }
    if (n < 2) {
        return -1;
    }
    ggml_cuda_copy_batch(descs, n, stream);
    ++g_copy_batch_run_count;
    return last;
}

// Scope includes direct dispatch and optimizer fusions. Miss-path leases
// remain live until GPU completion; fully resident operations never fence.
struct ggml_cuda_demand_scope {
    cudaStream_t stream;
    std::shared_ptr<void> lease;
    ggml_cuda_demand_scope(ggml_backend_cuda_context &ctx, const ggml_tensor *node)
        : stream(ctx.stream()) {
        if (!ctx.expert_demand) return;
        if (node->op == GGML_OP_MUL_MAT_ID)
            lease = ctx.expert_demand->acquire(node->src[0]->data,
                node->src[2], reinterpret_cast<void *>(stream));
        else if (node->op == GGML_OP_DS41_ADAPTIVE_FFN || node->op == GGML_OP_DS41_BULK_FFN)
            lease = ctx.expert_demand->acquire(node->src[3]->data,
                node->src[1], reinterpret_cast<void *>(stream));
    }
    ~ggml_cuda_demand_scope() {
        if (lease) CUDA_CHECK(cudaStreamSynchronize(stream));
    }
};

static ggml_cuda_trace_state ggml_cuda_trace;

bool ggml_backend_cuda_trace_install_callbacks(ggml_cuda_trace_callbacks callbacks) {
    return ggml_cuda_trace.install(callbacks);
}

static void ggml_cuda_graph_evaluate_and_capture(ggml_backend_cuda_context * cuda_ctx, ggml_cgraph * cgraph, const bool use_cuda_graph, const bool cuda_graph_update_required, const void * graph_key) {
    bool graph_evaluated_or_captured = false;

    // flag used to determine whether it is an integrated_gpu
    const bool integrated            = ggml_cuda_info().devices[cuda_ctx->device].integrated;

    ggml_cuda_stream_context & stream_ctx = cuda_ctx->stream_context();
    bool                         is_concurrent_event_active = false;
    ggml_cuda_concurrent_event * concurrent_event           = nullptr;
    bool                         should_launch_concurrent_events = false;

    const auto try_launch_concurrent_event = [&](const ggml_tensor * node) {
        if (stream_ctx.concurrent_events.find(node) != stream_ctx.concurrent_events.end()) {
            concurrent_event = &stream_ctx.concurrent_events[node];

            is_concurrent_event_active = true;

            GGML_LOG_DEBUG("Launching %d streams at %s\n", concurrent_event->n_streams, node->name);

            cudaStream_t main_stream = cuda_ctx->stream();  // this should be stream 0
            GGML_ASSERT(cuda_ctx->curr_stream_no == 0);
            CUDA_CHECK(cudaEventRecord(concurrent_event->fork_event, main_stream));

            for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                cudaStream_t stream = cuda_ctx->stream(cuda_ctx->device, i);
                CUDA_CHECK(cudaStreamWaitEvent(stream, concurrent_event->fork_event));
            }
        }
    };

    while (!graph_evaluated_or_captured) {
        // Only perform the graph execution if CUDA graphs are not enabled, or we are capturing the graph.
        // With the use of CUDA graphs, the execution will be performed by the graph launch.
        if (!use_cuda_graph || cuda_graph_update_required) {
            [[maybe_unused]] int prev_i = 0;

            if (stream_ctx.concurrent_events.size() > 0) {
                should_launch_concurrent_events = true;
                for (const auto & [tensor, event] : stream_ctx.concurrent_events) {
                    should_launch_concurrent_events = should_launch_concurrent_events && event.is_valid();
                }
            }

            if (should_launch_concurrent_events) {
                // Restore original node order within each concurrent region to enable fusion within streams

                std::unordered_map<const ggml_tensor *, int> node_to_idx;
                node_to_idx.reserve(cgraph->n_nodes);
                for (int i = 0; i < cgraph->n_nodes; ++i) {
                    node_to_idx[cgraph->nodes[i]] = i;
                }

                for (auto & [fork_node, event] : stream_ctx.concurrent_events) {
                    // Find positions of all nodes from this event in the current graph
                    std::vector<int> positions;
                    positions.reserve(event.original_order.size());

                    bool all_found = true;
                    for (const ggml_tensor * orig_node : event.original_order) {
                        auto it = node_to_idx.find(orig_node);
                        if (it != node_to_idx.end()) {
                            positions.push_back(it->second);
                        } else {
                            all_found = false;
                            break;
                        }
                    }

                    if (!all_found || positions.size() != event.original_order.size()) {
                        continue;
                    }

                    // Sort positions to get contiguous range
                    std::vector<int> sorted_positions = positions;
                    std::sort(sorted_positions.begin(), sorted_positions.end());

                    bool is_contiguous = true;
                    for (size_t i = 1; i < sorted_positions.size(); ++i) {
                        if (sorted_positions[i] != sorted_positions[i-1] + 1) {
                            is_contiguous = false;
                            break;
                        }
                    }

                    if (!is_contiguous) {
                        continue;
                    }

                    // Restore original order at the sorted positions
                    int start_pos = sorted_positions[0];
                    for (size_t i = 0; i < event.original_order.size(); ++i) {
                        cgraph->nodes[start_pos + i] = const_cast<ggml_tensor *>(event.original_order[i]);
                    }
                }
            } else {
                stream_ctx.concurrent_events.clear();
            }

            for (int i = 0; i < cgraph->n_nodes; i++) {
                ggml_tensor * node = cgraph->nodes[i];
                if (is_concurrent_event_active) {
                    GGML_ASSERT(concurrent_event);

                    if (node == concurrent_event->join_node) {
                        cuda_ctx->curr_stream_no = 0;
                        for (int i = 1; i <= concurrent_event->n_streams; ++i) {
                            // Wait on join events of forked streams in the main stream
                            CUDA_CHECK(cudaEventRecord(concurrent_event->join_events[i - 1],
                                                       cuda_ctx->stream(cuda_ctx->device, i)));
                            CUDA_CHECK(cudaStreamWaitEvent(cuda_ctx->stream(), concurrent_event->join_events[i - 1]));
                        }

                        is_concurrent_event_active = false;
                        concurrent_event           = nullptr;
                    } else {
                        GGML_ASSERT (concurrent_event->stream_mapping.find(node) != concurrent_event->stream_mapping.end());
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                } else if (i - prev_i > 1) {
                    //the previous node was fused
                    const ggml_tensor * prev_node = cgraph->nodes[i - 1];
                    try_launch_concurrent_event(prev_node);

                    if (is_concurrent_event_active) {
                        cuda_ctx->curr_stream_no = concurrent_event->stream_mapping[node];
                        GGML_LOG_DEBUG("Setting stream no to %d for node %s\n", cuda_ctx->curr_stream_no, node->name);
                    }
                }

#ifdef GGML_CUDA_DEBUG
                const int nodes_fused = i - prev_i - 1;
                if (nodes_fused > 0) {
                    GGML_LOG_INFO("nodes_fused: %d\n", nodes_fused);
                }
#endif
                prev_i = i;

                ggml_cuda_demand_scope demand_scope(*cuda_ctx, node);

                // Same predicate the copy-run gather uses to step over nodes.
                if (ggml_cuda_node_is_noop(node)) {
                    continue;
                }

                // A dispatch can fuse/consume subsequent nodes. This identifies its
                // starting node, not an independently executed ggml operation.
                ggml_cuda_trace_scope dispatch_trace(ggml_cuda_trace, graph_key ? graph_key : cgraph,
                    cuda_ctx->device, cuda_ctx->curr_stream_no,
                    use_cuda_graph ? "capture" : "eager", i, node);

#if !defined(GGML_USE_MUSA)
                // Consecutive plain device copies (each otherwise one memcpy
                // blit with its own dispatch) become one batched launch.
                // GGML_CUDA_DISABLE_COPY_BATCH restores one memcpy per node.
                static const bool batch_copies = getenv("GGML_CUDA_DISABLE_COPY_BATCH") == nullptr;
                if (batch_copies && !should_launch_concurrent_events && ggml_cuda_cpy_is_plain_copy(node, cuda_ctx->device)) {
                    const int last = ggml_cuda_try_batch_copies(cgraph, i, cuda_ctx->device, cuda_ctx->stream());
                    if (last >= 0) {
#ifdef GGML_CUDA_DEBUG
                        GGML_LOG_INFO("copy run batched: nodes %d-%d\n", i, last);
#endif
                        // A batched run is not a fused region: keep the
                        // fusion accounting from counting its nodes.
                        i = last;
                        prev_i = last;
                        continue;
                    }
                }
#endif // !defined(GGML_USE_MUSA)

                // start of fusion operations
                static bool disable_fusion = (getenv("GGML_CUDA_DISABLE_FUSION") != nullptr);
                if (!disable_fusion) {
                    if (node->op == GGML_OP_GLU && ggml_get_glu_op(node) == GGML_GLU_OP_SWIGLU_DS4 &&
                        node->src[1] != nullptr && node->type == GGML_TYPE_F32) {
                        // A down projection reads it next: emit its q8_1 form too.
                        void * q8_out = nullptr;
                        int ncols_q8 = 0;
                        ggml_cuda_q8_memo_for_producer(*cuda_ctx, cgraph, i, &q8_out, &ncols_q8);
                        if (q8_out) {
                            ggml_cuda_op_swiglu_ds4(*cuda_ctx, node, q8_out, ncols_q8);
                            continue;
                        }
                    }
                    if (node->op == GGML_OP_ROPE && ggml_cuda_try_rope_q8(*cuda_ctx, cgraph, i)) {
                        continue;
                    }
                    if (node->op == GGML_OP_CONT) {
                        const int last = ggml_cuda_try_cont_into_mmvq(*cuda_ctx, cgraph, i);
                        if (last > i) {
                            i = last;
                            continue;
                        }
                    }
                    if (node->op == GGML_OP_DS4_HC && ggml_get_op_params_i32(node, 0) == 4) {
                        // The router's select then weights over the same logits.
                        int j = i + 1;
                        while (j < cgraph->n_nodes && ggml_cuda_node_is_noop(cgraph->nodes[j])) ++j;
                        ggml_tensor * wnode = j < cgraph->n_nodes ? cgraph->nodes[j] : nullptr;
                        if (wnode && wnode->op == GGML_OP_DS4_HC && ggml_get_op_params_i32(wnode, 0) == 5 &&
                            wnode->src[0] == node->src[0] && wnode->src[1] == node &&
                            ggml_is_contiguous(node) && ggml_is_contiguous(wnode) &&
                            node->ne[0] == wnode->ne[0] && node->ne[0] <= 32) {
                            ggml_cuda_op_ds4_router_fused(*cuda_ctx, node, wnode);
                            i = j;
                            continue;
                        }
                    }
                    if (node->op == GGML_OP_RMS_NORM) {
                        int last = ggml_cuda_try_hc_f32_rms_dot(*cuda_ctx, cgraph, i);
                        if (last < 0) last = ggml_cuda_try_ds4_hc_boundary(*cuda_ctx, cgraph, i);
                        if (last < 0) last = ggml_cuda_try_rms_norm_rope_f16(*cuda_ctx, cgraph, i);
                        if (last < 0) last = ggml_cuda_try_ds4_rms_norm_mix(*cuda_ctx, cgraph, i);
                        if (last > i) {
                            i = last;
                            continue;
                        }
                    }

                    const bool qwen4exp_graph = ggml_cuda_qwen4exp_graph();
                    const bool qwen4exp_rdna35 = ggml_cuda_qwen4exp_enabled();
                    if (qwen4exp_graph) {
                        if (node->op == GGML_OP_CONCAT) {
                            ggml_cuda_ple_conv_match pm;
                            if (ggml_cuda_ple_conv_match_at_concat(cgraph, i, pm)) {
                                ggml_cuda_ple_conv_write_tail(*cuda_ctx, pm);
                                i += 1;
                                continue;
                            }
                            ggml_cuda_gdn_conv_match gm;
                            if (ggml_cuda_gdn_conv_match_at_concat(cgraph, i, gm)) {
                                ggml_cuda_gdn_conv_write_tail(*cuda_ctx, gm);
                                i += 1;
                                continue;
                            }
                        }
                        if (node->op == GGML_OP_CONT) {
                            ggml_cuda_ple_conv_match pm;
                            if (ggml_cuda_ple_conv_match_at_tap(cgraph, i, pm)) {
                                ggml_cuda_ple_conv_direct(*cuda_ctx, pm);
                                i += pm.silu_idx - i;
                                continue;
                            }
                        }
                        if (node->op == GGML_OP_SSM_CONV) {
                            ggml_cuda_gdn_conv_match gm;
                            if (ggml_cuda_gdn_conv_match_at_conv(cgraph, i, gm)) {
                                ggml_cuda_gdn_conv_direct(*cuda_ctx, gm);
                                i += 1;
                                continue;
                            }
                        }
                    }

#if defined(GGML_USE_HIP)
                    // HC gate GEMM + mix reduce fold (the GEMM is gfx1151's), else the mix reduce
                    // alone; must precede the generic SIGMOID fusion below.
                    if (qwen4exp_graph) {
                        ggml_cuda_hc_mix_args hma;
                        if (qwen4exp_rdna35 && node->op == GGML_OP_MUL_MAT && i + 1 < cgraph->n_nodes) {
                            const ggml_tensor * w  = node->src[0];
                            const ggml_tensor * lo = node->src[1];
                            if (ggml_is_quantized(w->type) && ggml_node_has_n_uses(cgraph, i, 1) &&
                                ggml_cuda_mmb_supported_mm(w, lo, node)) {
                                const int cnt = ggml_cuda_hc_mix_closed(cgraph, i + 1, hma);
                                if (cnt > 0 && hma.gate == node &&
                                    ggml_cuda_hc_gate_mix(*cuda_ctx, w, lo, hma.xn, hma.dst, hma.hc, hma.scale, hma.bias)) {
                                    i += cnt;
                                    continue;
                                }
                            }
                        }
                        const int cnt = ggml_cuda_hc_mix_closed(cgraph, i, hma);
                        if (cnt > 0) {
                            ggml_cuda_op_hc_mix_reduce(*cuda_ctx, hma);
                            i += cnt - 1;
                            continue;
                        }
                    }
#endif // defined(GGML_USE_HIP)

                    ggml_cuda_topk_moe_args args;

                    if (cgraph->nodes[i]->op == GGML_OP_UNARY || cgraph->nodes[i]->op == GGML_OP_SOFT_MAX ||
                        cgraph->nodes[i]->op == GGML_OP_ARGSORT) {
                        const bool can_fuse = ggml_cuda_topk_moe_fusion(cgraph, i, args);

                        std::vector<ggml_op> ops;

                        if (can_fuse) {
                            const ggml_tensor * logits  = node->src[0];
                            ggml_tensor *       weights = nullptr;
                            ggml_tensor *       ids     = nullptr;
                            const ggml_tensor * bias    = nullptr;
                            const ggml_tensor * clamp   = nullptr;
                            const ggml_tensor * scale   = nullptr;

                            if (!args.delayed_softmax) {
                                ggml_op gating_op = args.sigmoid ? GGML_OP_UNARY : GGML_OP_SOFT_MAX;
                                int     out_nodes[2];  // nodes which can't be elided

                                if (args.prob_bias) {
                                    bias = cgraph->nodes[i + 2]->src[1];
                                    ops.insert(ops.end(), { gating_op, GGML_OP_RESHAPE, GGML_OP_ADD, GGML_OP_ARGSORT,
                                                            GGML_OP_VIEW, GGML_OP_GET_ROWS });
                                    out_nodes[0] = i + 4;
                                    ids          = cgraph->nodes[i + 4];
                                } else {
                                    ops.insert(ops.end(), { gating_op, GGML_OP_RESHAPE, GGML_OP_ARGSORT, GGML_OP_VIEW,
                                                            GGML_OP_GET_ROWS });
                                    out_nodes[0] = i + 3;
                                    ids          = cgraph->nodes[i + 3];
                                }

                                if (args.norm) {
                                    ops.insert(ops.end(), { GGML_OP_RESHAPE, GGML_OP_SUM_ROWS, GGML_OP_CLAMP,
                                                            GGML_OP_DIV, GGML_OP_RESHAPE });
                                    clamp = cgraph->nodes[i + ops.size() - 3];
                                }
                                if (args.scale) {
                                    ops.insert(ops.end(), { GGML_OP_SCALE });
                                    scale = cgraph->nodes[i + ops.size() - 1];
                                }

                                weights      = cgraph->nodes[i + ops.size() - 1];
                                out_nodes[1] = i + ops.size() - 1;

                                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                    ggml_cuda_should_use_topk_moe(node, logits, weights, ids) &&
                                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/ true)) {
                                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                                    i += ops.size() - 1;
                                    continue;
                                }
                            } else if (!args.norm && !args.prob_bias) {
                                //special case gpt-oss, no norm, no bias.
                                ops.insert(ops.end(), { GGML_OP_ARGSORT, GGML_OP_VIEW, GGML_OP_GET_ROWS,
                                                        GGML_OP_RESHAPE, GGML_OP_SOFT_MAX, GGML_OP_RESHAPE });
                                weights                     = cgraph->nodes[i + 5];
                                ids                         = cgraph->nodes[i + 1];
                                const ggml_tensor * softmax = cgraph->nodes[i + 4];

                                int out_nodes[2] = { i + 1, i + 5 };
                                if (ggml_can_fuse_subgraph(cgraph, i, ops.size(), ops.data(), out_nodes, 2) &&
                                    ggml_cuda_should_use_topk_moe(softmax, logits, weights, ids) &&
                                    ggml_cuda_check_fusion_memory_ranges(cgraph, i, ops.size(), out_nodes, 2, /*is_topk_moe=*/ true)) {
                                    ggml_cuda_op_topk_moe(*cuda_ctx, logits, weights, ids, clamp, scale, bias, args);
                                    i += ops.size() - 1;
                                    continue;
                                }
                            }
                        }
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_PERMUTE, GGML_OP_CONT }, {})) {
                        ggml_cuda_op_rope_permuted(*cuda_ctx, cgraph->nodes[i], cgraph->nodes[i + 2]);
                        i += 2;
                        continue;
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ROPE, GGML_OP_VIEW, GGML_OP_SET_ROWS }, {})) {
                        ggml_tensor * rope = cgraph->nodes[i];
                        ggml_tensor * set_rows = cgraph->nodes[i + 2];

                        ggml_cuda_op_rope_fused(*cuda_ctx, rope, set_rows);
                        i += 2;
                        continue;
                    }

                    if (node->op == GGML_OP_SET_ROWS) {
                        // Per-layer K/V cache appends arrive as two independent
                        // quantized SET_ROWS, usually separated only by the
                        // elidable view that feeds the second one. Fuse the pair
                        // into a single launch (bit-identical per element).
                        int j = i + 1;
                        if (j < cgraph->n_nodes &&
                            (cgraph->nodes[j]->op == GGML_OP_VIEW ||
                             cgraph->nodes[j]->op == GGML_OP_RESHAPE ||
                             cgraph->nodes[j]->op == GGML_OP_PERMUTE)) {
                            j++;
                        }
                        if (j < cgraph->n_nodes && cgraph->nodes[j]->op == GGML_OP_SET_ROWS) {
                            ggml_tensor * other = cgraph->nodes[j];
                            const bool independent =
                                other->src[0] != node && other->src[1] != node &&
                                (other->src[0]->view_src == nullptr || other->src[0]->view_src != node);
                            if (independent && ggml_cuda_set_rows_dual_supported(node, other)) {
                                ggml_cuda_op_set_rows_dual(*cuda_ctx, node, other);
                                i = j;
                                continue;
                            }
                        }
                    }

                    if (node->op == GGML_OP_ADD || node->op == GGML_OP_MUL) {
                        int n_fuse = 0;
                        ggml_op ops[8];
                        std::fill(ops, ops + 8, node->op);

                        for (; n_fuse <= 6; ++n_fuse){
                            if (!ggml_can_fuse(cgraph, i + n_fuse, ops + n_fuse, 2)) {
                                break;
                            }
                            if (cgraph->nodes[i + n_fuse] != cgraph->nodes[i + n_fuse + 1]->src[0]) {
                                break;
                            }
                            if (!ggml_are_same_layout(cgraph->nodes[i + n_fuse]->src[1], cgraph->nodes[i + n_fuse + 1]->src[1])) {
                                break;
                            }
                        }

                        n_fuse++;

                        if (n_fuse > 1) {
                            ggml_tensor fused_node;
                            memcpy(&fused_node, node, sizeof(ggml_tensor));
                            for (int j = 0; j < n_fuse - 1; ++j) {
                                fused_node.src[j + 2] = cgraph->nodes[i + j + 1]->src[1];
                            }
                            fused_node.data = cgraph->nodes[i + n_fuse - 1]->data;
                            if (node->op == GGML_OP_ADD) {
                                ggml_cuda_op_fused_add(*cuda_ctx, &fused_node, n_fuse);
                            } else {
                                ggml_cuda_op_fused_mul(*cuda_ctx, &fused_node, n_fuse);
                            }
                            i += n_fuse - 1;

                            continue;
                        }
                    }

                    bool fused_mul_mat_vec = false;
                    int fused_node_count = 0;

                    // An RDNA4 Q8_0 gate/up pair whose weights are views (the cluster
                    // shared expert's row slices): the views launch nothing, so the
                    // pair and its GLU are the next three nodes that launch something.
                    if (node->op == GGML_OP_MUL_MAT) {
                        int j = i + 1;
                        while (j < cgraph->n_nodes && ggml_cuda_node_is_noop(cgraph->nodes[j])) ++j;
                        int k = j + 1;
                        while (k < cgraph->n_nodes && ggml_cuda_node_is_noop(cgraph->nodes[k])) ++k;
                        if (k < cgraph->n_nodes && j > i + 1 && cgraph->nodes[j]->op == GGML_OP_MUL_MAT &&
                            cgraph->nodes[k]->op == GGML_OP_GLU &&
                            cgraph->nodes[k]->src[0] == node && cgraph->nodes[k]->src[1] == cgraph->nodes[j]) {
                            ggml_tensor * up_n  = cgraph->nodes[j];
                            ggml_tensor * glu_n = cgraph->nodes[k];
                            const int idxs[3] = { i, j, k };
                            const enum ggml_op ops3[3] = { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT, GGML_OP_GLU };
                            const int outs[1] = { k };
                            if (ggml_can_fuse_subgraph_ext(cgraph, idxs, 3, ops3, outs, 1) &&
                                up_n->src[1]->ne[1] <= ggml_cuda_mmvq_max_ncols() &&
                                !ggml_backend_buft_is_cuda_split(up_n->src[0]->buffer->buft) &&
                                !ggml_backend_buft_is_cuda_split(node->src[0]->buffer->buft) &&
                                ggml_cuda_mmvq_rdna4_glu_pair(node, up_n, glu_n)) {
                                ggml_cuda_mm_fusion_args_host fusion_data{};
                                fusion_data.gate = node->src[0];
                                ggml_cuda_set_fusion_glu_params(fusion_data, glu_n);
                                ggml_cuda_mul_mat_vec_q(*cuda_ctx, up_n->src[0], up_n->src[1], nullptr, glu_n, &fusion_data);
                                i = k;
                                continue;
                            }
                        }
                    }

                    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
                        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

                        if (ggml_cuda_can_fuse(cgraph, i, { op, bias_op, op, bias_op, GGML_OP_GLU }, {})) {
                            ggml_tensor * glu         = cgraph->nodes[i + 4];
                            ggml_tensor * gate_bias_n = glu->src[0];
                            ggml_tensor * up_bias_n   = glu->src[1];

                            //we don't assume the order for {gate, up}. Instead infer it from the bias tensor
                            ggml_tensor * gate_n      = nullptr;
                            ggml_tensor * up_n        = nullptr;

                            if (gate_bias_n->src[0] == cgraph->nodes[i] || gate_bias_n->src[1] == cgraph->nodes[i]) {
                                gate_n = cgraph->nodes[i];
                                up_n   = cgraph->nodes[i + 2];
                            } else if (gate_bias_n->src[0] == cgraph->nodes[i + 2] || gate_bias_n->src[1] == cgraph->nodes[i + 2]) {
                                gate_n = cgraph->nodes[i + 2];
                                up_n   = cgraph->nodes[i];
                            } else {
                                continue;
                            }

                            auto get_bias_tensor = [](const ggml_tensor * bias_node, const ggml_tensor * mul_node, ggml_op op_bias) {
                                if (op_bias == GGML_OP_ADD) {
                                    if (bias_node->src[0] == mul_node) {
                                        return bias_node->src[1];
                                    }
                                    if (bias_node->src[1] == mul_node) {
                                        return bias_node->src[0];
                                    }
                                    return (ggml_tensor *) nullptr;
                                }
                                GGML_ASSERT(op_bias == GGML_OP_ADD_ID);
                                GGML_ASSERT(bias_node->src[0] == mul_node);
                                return bias_node->src[1];
                            };

                            ggml_tensor * up_bias_tensor   = get_bias_tensor(up_bias_n, up_n, bias_op);
                            ggml_tensor * gate_bias_tensor = get_bias_tensor(gate_bias_n, gate_n, bias_op);

                            if (!up_bias_tensor || !gate_bias_tensor) {
                                continue;
                            }

                            // we don't support repeating adds
                            if (bias_op == GGML_OP_ADD &&
                                (!ggml_are_same_shape(gate_bias_n->src[0], gate_bias_n->src[1]) ||
                                 !ggml_are_same_shape(up_bias_n->src[0], up_bias_n->src[1]))) {
                                continue;
                            }

                            const ggml_tensor * src0 = up_n->src[0];
                            const ggml_tensor * src1 = up_n->src[1];
                            const ggml_tensor * ids  = up_n->src[2];

                            if (ggml_cuda_should_fuse_mul_mat_vec_f(up_n)) {
                                ggml_cuda_mm_fusion_args_host fusion_data{};
                                fusion_data.gate      = gate_n->src[0];
                                fusion_data.x_bias    = up_bias_tensor;
                                fusion_data.gate_bias = gate_bias_tensor;
                                ggml_cuda_set_fusion_glu_params(fusion_data, glu);

                                ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                                fused_mul_mat_vec = true;
                                fused_node_count = 5;
                                break;
                            }

                            if (ggml_cuda_should_fuse_mul_mat_vec_q(up_n)) {
                                ggml_cuda_mm_fusion_args_host fusion_data{};
                                fusion_data.gate      = gate_n->src[0];
                                fusion_data.x_bias    = up_bias_tensor;
                                fusion_data.gate_bias = gate_bias_tensor;
                                ggml_cuda_set_fusion_glu_params(fusion_data, glu);

                                ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, glu, &fusion_data);
                                fused_mul_mat_vec = true;
                                fused_node_count = 5;
                                break;
                            }
                        } else if (ggml_cuda_can_fuse(
                                cgraph, i,
                                { op, GGML_OP_RESHAPE, op, GGML_OP_RESHAPE, GGML_OP_GLU }, {})) {
                            ggml_tensor * glu       = cgraph->nodes[i + 4];
                            ggml_tensor * gate_view = glu->src[0];
                            ggml_tensor * up_view   = glu->src[1];
                            ggml_tensor * gate      = nullptr;
                            ggml_tensor * up        = nullptr;

                            if (gate_view == cgraph->nodes[i + 1] &&
                                up_view == cgraph->nodes[i + 3]) {
                                gate = cgraph->nodes[i];
                                up   = cgraph->nodes[i + 2];
                            } else if (gate_view == cgraph->nodes[i + 3] &&
                                       up_view == cgraph->nodes[i + 1]) {
                                gate = cgraph->nodes[i + 2];
                                up   = cgraph->nodes[i];
                            } else {
                                continue;
                            }

                            if (ggml_cuda_try_fuse_mul_mat_glu(*cuda_ctx, gate, up, glu)) {
                                fused_mul_mat_vec = true;
                                fused_node_count = 5;
                                break;
                            }
                        } else if (ggml_cuda_can_fuse(cgraph, i, { op, op, GGML_OP_GLU }, {})) {
                            ggml_tensor * glu  = cgraph->nodes[i + 2];
                            ggml_tensor * gate = glu->src[0];
                            ggml_tensor * up   = glu->src[1];

                            bool ok = (gate == cgraph->nodes[i] && up == cgraph->nodes[i + 1])
                                || (gate == cgraph->nodes[i + 1] && up == cgraph->nodes[i]);

                            if (!ok) continue;

                            if (ggml_cuda_try_fuse_mul_mat_glu(*cuda_ctx, gate, up, glu)) {
                                fused_mul_mat_vec = true;
                                fused_node_count = 3;
                                break;
                            }
                        }
                    }

                    if (fused_mul_mat_vec) {
                        i += fused_node_count - 1;
                        continue;
                    }

                    fused_mul_mat_vec = false;
                    fused_node_count = 0;

                    for (ggml_op op : { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT_ID }) {
                        const ggml_op bias_op = op == GGML_OP_MUL_MAT ? GGML_OP_ADD : GGML_OP_ADD_ID;

                        if (!ggml_can_fuse(cgraph, i, { op, bias_op })) {
                            continue;
                        }

                        ggml_tensor * mm_node   = cgraph->nodes[i];
                        ggml_tensor * bias_node = cgraph->nodes[i + 1];

                        ggml_tensor * bias_tensor = nullptr;
                        if (bias_op == GGML_OP_ADD) {
                            if (bias_node->src[0] == mm_node) {
                                bias_tensor = bias_node->src[1];
                            } else if (bias_node->src[1] == mm_node) {
                                bias_tensor = bias_node->src[0];
                            } else {
                                continue;
                            }
                        } else {
                            if (bias_node->src[0] != mm_node) {
                                continue;
                            }
                            bias_tensor = bias_node->src[1];
                        }

                        const ggml_tensor * src0 = mm_node->src[0];
                        const ggml_tensor * src1 = mm_node->src[1];
                        const ggml_tensor * ids  = mm_node->src[2];

                        if (bias_op == GGML_OP_ADD_ID && bias_node->src[2] != ids) {
                            continue;
                        }

                        if (bias_op == GGML_OP_ADD && !ggml_are_same_shape(bias_node->src[0], bias_node->src[1])) {
                            continue;
                        }

                        ggml_cuda_mm_fusion_args_host fusion_data{};
                        fusion_data.x_bias = bias_tensor;

                        if (ggml_cuda_should_fuse_mul_mat_vec_f(mm_node)) {
                            ggml_cuda_mul_mat_vec_f(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
                            fused_mul_mat_vec = true;
                            fused_node_count = 2;
                            break;
                        }

                        if (ggml_cuda_should_fuse_mul_mat_vec_q(mm_node)) {
                            ggml_cuda_mul_mat_vec_q(*cuda_ctx, src0, src1, ids, bias_node, &fusion_data);
                            fused_mul_mat_vec = true;
                            fused_node_count = 2;
                            break;
                        }
                    }

                    if (fused_mul_mat_vec) {
                        i += fused_node_count - 1;
                        continue;
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL }, {})) {
                        ggml_cuda_op_add_rms_norm_mul_fused(*cuda_ctx, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
                        i += 2;
                        continue;
                    }

                    // Bit-exact replacement for the two-kernel GDN normalization.
                    // Qualified for qwen4exp on RDNA3.5 and 128-wide rows.
                    if (qwen4exp_rdna35 &&
                        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_SCALE }, {})) {
                        ggml_cuda_op_rms_norm_scale(*cuda_ctx, node, cgraph->nodes[i+1]);
                        i++;
                        continue;
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD}, {})) {
                        ggml_cuda_op_rms_norm_fused_add(*cuda_ctx, node, cgraph->nodes[i+1], cgraph->nodes[i+2]);
                        i += 2;
                        continue;
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_RMS_NORM, GGML_OP_MUL}, {})) {
                        void * q8_out = nullptr;
                        int ncols_q8 = 0;
                        ggml_cuda_q8_memo_for_producer(*cuda_ctx, cgraph, i + 1, &q8_out, &ncols_q8);
                        ggml_cuda_op_rms_norm_fused(*cuda_ctx, node, cgraph->nodes[i+1], q8_out, ncols_q8);
                        i++;
                        continue;
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SSM_CONV, GGML_OP_UNARY }, { GGML_UNARY_OP_SILU })) {
                        ggml_cuda_op_ssm_conv(*cuda_ctx, node, cgraph->nodes[i+1]);
                        i++;
                        continue;
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SILU }) ||
                        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SIGMOID }) ||
                        ggml_cuda_can_fuse(cgraph, i, { GGML_OP_UNARY, GGML_OP_MUL }, { GGML_UNARY_OP_SOFTPLUS })) {
                        ggml_cuda_op_unary_mul(*cuda_ctx, node, cgraph->nodes[i+1]);
                        i++;
                        continue;
                    }

                    if (ggml_cuda_can_fuse(cgraph, i, { GGML_OP_SCALE, GGML_OP_UNARY, GGML_OP_SCALE }, { GGML_UNARY_OP_TANH })) {
                        i += 2;
                        ggml_cuda_op_softcap(*cuda_ctx, cgraph->nodes[i], node);
                        continue;
                    }
                }
#ifndef NDEBUG
                assert(node->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device));
                for (int j = 0; j < GGML_MAX_SRC; j++) {
                    if (node->src[j] != nullptr) {
                        assert(node->src[j]->buffer);
                        assert(node->src[j]->buffer->buft == ggml_backend_cuda_buffer_type(cuda_ctx->device) ||
                               ggml_backend_buft_is_cuda_split(node->src[j]->buffer->buft) ||
                               ((integrated || ggml_cuda_qwen4exp_enabled()) && ggml_backend_buft_is_cuda_host(node->src[j]->buffer->buft)));
                    }
                }
#else
                GGML_UNUSED(integrated);
#endif  // NDEBUG

                bool ok = ggml_cuda_compute_forward(*cuda_ctx, node);
                if (!ok) {
                    GGML_LOG_ERROR("%s: op not supported %s (%s)\n", __func__, node->name, ggml_op_name(node->op));
                }
                GGML_ASSERT(ok);
                ggml_cuda_ds41_dense_capture(*cuda_ctx, node);

                if (!is_concurrent_event_active) {
                    try_launch_concurrent_event(node);
               }
            }

        }

#ifdef USE_CUDA_GRAPH
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (use_cuda_graph && cuda_graph_update_required) { // End CUDA graph capture
            if (graph->graph != nullptr) {
                CUDA_CHECK(cudaGraphDestroy(graph->graph));
                graph->graph = nullptr;
            }

            CUDA_CHECK(cudaStreamEndCapture(cuda_ctx->stream(), &graph->graph));
            graph_evaluated_or_captured = true; // CUDA graph has been captured

            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            if (ggml_cuda_lock_counter.fetch_sub(1, std::memory_order_relaxed) == 1) {
                ggml_cuda_lock_cv.notify_all();
            }
        } else {
            graph_evaluated_or_captured = true; // ggml graph has been directly evaluated
        }
    }

    if (use_cuda_graph) {
        ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
        if (graph->instance == nullptr) { // Create executable graph from captured graph.
            CUDA_CHECK(cudaGraphInstantiate(&graph->instance, graph->graph, NULL, NULL, 0));
        }
        if (cuda_graph_update_required) { // Update graph executable
            ggml_cuda_graph_update_executable(cuda_ctx, graph_key);
        }
        // Capture-time host ranges are not replayed. This range intentionally
        // identifies only the graph launch, never individual replayed nodes.
        ggml_cuda_trace_scope launch_trace(ggml_cuda_trace, graph_key ? graph_key : cgraph,
            cuda_ctx->device, cuda_ctx->curr_stream_no,
            cuda_graph_update_required ? "capture_launch" : "replay");
        // Launch graph
        CUDA_CHECK(cudaGraphLaunch(graph->instance, cuda_ctx->stream()));
#else
        GGML_UNUSED(graph_key);
        graph_evaluated_or_captured = true;
#endif  // USE_CUDA_GRAPH
    }
}

#ifdef USE_CUDA_GRAPH
static bool ggml_cuda_graph_set_enabled(ggml_backend_cuda_context * cuda_ctx, const void * graph_key) {
    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);

    if (graph->graph == nullptr) {
        if (ggml_cuda_info().devices[cuda_ctx->device].cc < GGML_CUDA_CC_AMPERE) {
            if (!graph->disable_due_to_gpu_arch) {
                GGML_LOG_DEBUG("%s: disabling CUDA graphs due to GPU architecture\n", __func__);
            }
            graph->disable_due_to_gpu_arch = true;
        }
    }

    return graph->is_enabled();
}
#endif // USE_CUDA_GRAPH

static thread_local bool ggml_cuda_skip_props_check = false;

extern "C" bool ggml_backend_cuda_set_skip_props_check(bool skip) {
    const bool previous = ggml_cuda_skip_props_check;
    ggml_cuda_skip_props_check = skip;
    return previous;
}

extern "C" size_t ggml_backend_cuda_graph_invalidate_range(
        ggml_backend_t backend,
        const void * begin,
        size_t size) {
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    if(!backend || !begin || !size || !ggml_backend_is_cuda(backend)) return 0;
    auto *ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    if(!ctx->eager_replay || ctx->eager_replay->empty()) return 0;
    ggml_backend_synchronize(backend);
    const size_t erased=ctx->eager_replay->clear(ggml_cuda_eager_replay_state::Eviction::range); // Conservative bounded-cache invalidation.
    ctx->eager_replay->stats.last_eviction="range_invalidated";
    return erased;
#elif defined(USE_CUDA_GRAPH)
    if (backend == nullptr || begin == nullptr || size == 0 ||
        !ggml_backend_is_cuda(backend)) {
        return 0;
    }

    // Graph instances may still be queued even when their owning ggml graph
    // is no longer reachable. Retiring one is only safe after all work on the
    // backend has completed.
    ggml_backend_synchronize(backend);
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(cuda_ctx->device);

    const uintptr_t first = reinterpret_cast<uintptr_t>(begin);
    const uintptr_t last = size > std::numeric_limits<uintptr_t>::max() - first
        ? std::numeric_limits<uintptr_t>::max()
        : first + size;
    size_t erased = 0;
    for (auto it = cuda_ctx->cuda_graphs.begin();
         it != cuda_ctx->cuda_graphs.end();) {
        const uintptr_t key = reinterpret_cast<uintptr_t>(it->first);
        if (key >= first && key < last) {
            it = cuda_ctx->cuda_graphs.erase(it);
            ++erased;
        } else {
            ++it;
        }
    }
    return erased;
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(begin);
    GGML_UNUSED(size);
    return 0;
#endif
}

static bool ggml_cuda_has_legacy_pool(const ggml_backend_cuda_context * cuda_ctx) {
    for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device) {
        for (int stream = 0; stream < GGML_CUDA_MAX_STREAMS; ++stream) {
            const auto & pool = cuda_ctx->pools[device][stream];
            if (pool != nullptr && pool->is_legacy()) {
                return true;
            }
        }
    }
    return false;
}

extern "C" bool ggml_backend_cuda_has_legacy_pool(ggml_backend_t backend) {
    if (backend == nullptr) {
        return false;
    }

    if (ggml_backend_is_meta(backend)) {
        const size_t n_backends = ggml_backend_meta_n_backends(backend);
        for (size_t i = 0; i < n_backends; ++i) {
            if (ggml_backend_cuda_has_legacy_pool(
                    ggml_backend_meta_simple_backend(backend, i))) {
                return true;
            }
        }
        return false;
    }

    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }

    const auto * cuda_ctx = static_cast<const ggml_backend_cuda_context *>(backend->context);
    return ggml_cuda_has_legacy_pool(cuda_ctx);
}

std::unique_ptr<ggml_cuda_workspace_reservation> ggml_backend_cuda_reserve_workspace(ggml_backend_t backend,size_t bytes,ggml_cuda_workspace_kind kind) {
    if(!backend||!ggml_backend_is_cuda(backend))return {};
    auto*ctx=static_cast<ggml_backend_cuda_context*>(backend->context);
    return ggml_cuda_workspace_devices[ctx->device].reserve(ggml_cuda_workspace_page_charge(bytes),kind);
}

bool ggml_backend_cuda_set_expert_demand_provider(ggml_backend_t backend,
        std::shared_ptr<ggml_cuda_expert_demand_provider> provider) {
    if (!backend || !ggml_backend_is_cuda(backend)) return false;
    auto *ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_backend_synchronize(backend);
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    if(ctx->eager_replay) ctx->eager_replay->clear(ggml_cuda_eager_replay_state::Eviction::provider);
#endif
    ctx->expert_demand = std::move(provider);
    return true;
}

bool ggml_backend_cuda_set_workspace_provider(ggml_backend_t backend,
        std::shared_ptr<ggml_cuda_workspace_provider> provider) {
    if(!backend || !ggml_backend_is_cuda(backend))return false;
    auto *ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
#if defined(GGML_USE_HIP)
    if(!std::getenv("LUCE_HIP_NO_AUTO_UMA")||std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY"))return false;
    cudaDeviceProp prop{};CUDA_CHECK(cudaGetDeviceProperties(&prop,ctx->device));
    if(std::strncmp(prop.gcnArchName,"gfx1151",7)!=0)return false;
#else
    return false;
#endif
    ggml_backend_synchronize(backend);
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    // Release executable, opaque subdivision, signature capacity and the old
    // provider owner before changing the device-wide metadata allocator.
    std::atomic_store(&ctx->eager_replay,std::shared_ptr<ggml_cuda_eager_replay_state>{});
#endif
    ggml_cuda_thread_staging.clear();
    if(ggml_cuda_device_scratch[ctx->device].snapshot().physical!=0||ggml_cuda_staging_live[ctx->device].load()!=0)return false;
    auto previous=ggml_cuda_workspace_devices[ctx->device].provider_snapshot();
    if(previous && previous->eager_replay_opaque_live())return false;
    return ggml_cuda_workspace_devices[ctx->device].set(std::move(provider));
}

bool ggml_backend_cuda_clear_workspace_provider(int device,
        const std::shared_ptr<ggml_cuda_workspace_provider>&expected) {
    if(device<0||device>=GGML_CUDA_MAX_DEVICES || !expected)return false;
    // A device-wide detach cannot find/synchronize arbitrary backend contexts.
    // Require their executable owners to retire first, as for physical tickets.
    if(expected->eager_replay_opaque_live())return false;
    const auto scratch=ggml_cuda_device_scratch[device].snapshot().physical;
    const auto live=ggml_cuda_workspace_devices[device].live_reservations();
    if(scratch || !ggml_cuda_workspace_devices[device].clear_if(expected)) {
        std::fprintf(stderr,"[ggml-workspace] detach owners: device=%d scratch=%zu staging=%zu PoolPhysical=%zu/%zuB GraphBuffer=%zu/%zuB HostPhysical=%zu/%zuB HostGraphBuffer=%zu/%zuB\n",
            device,scratch,ggml_cuda_staging_live[device].load(),
            live.counts[0],live.bytes[0],live.counts[1],live.bytes[1],
            live.counts[2],live.bytes[2],live.counts[3],live.bytes[3]);
        return false;
    }
    return true;
}

extern "C" bool ggml_backend_cuda_get_scratch_stats(ggml_backend_t backend, struct ggml_cuda_scratch_stats *out) {
    if(!backend || !out || !ggml_backend_is_cuda(backend))return false;
    auto *ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    *out=ggml_cuda_device_scratch[ctx->device].snapshot();return true;
}
extern "C" bool ggml_backend_cuda_scratch_set_limit(ggml_backend_t backend,size_t limit) {
    if(!backend || !ggml_backend_is_cuda(backend))return false;
    return ggml_cuda_device_scratch[static_cast<ggml_backend_cuda_context *>(backend->context)->device].set_limit(limit);
}

extern "C" size_t ggml_backend_cuda_trim_pool(ggml_backend_t backend) {
    if (backend == nullptr) {
        return 0;
    }

    if (ggml_backend_is_meta(backend)) {
        size_t freed = 0;
        const size_t n_backends = ggml_backend_meta_n_backends(backend);
        for (size_t i = 0; i < n_backends; ++i) {
            freed += ggml_backend_cuda_trim_pool(
                ggml_backend_meta_simple_backend(backend, i));
        }
        return freed;
    }

    if (!ggml_backend_is_cuda(backend)) {
        return 0;
    }

    ggml_backend_synchronize(backend);
    ggml_cuda_thread_staging.clear();
    auto * cuda_ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    const bool has_legacy_pool = ggml_cuda_has_legacy_pool(cuda_ctx);

#ifdef USE_CUDA_GRAPH
    if (has_legacy_pool) {
        // Captured kernels retain internal temporary addresses that are not
        // represented in node_props. Retire every executable before any of
        // those cached blocks can be returned to the driver.
        ggml_cuda_set_device(cuda_ctx->device);
        cuda_ctx->cuda_graphs.clear();
    }
#endif

    // Per-evaluation activation memos own allocations from these pools.
    // Release them before destroying cached free blocks.
    while (!cuda_ctx->luce_q8_memo.empty()) {
        cuda_ctx->luce_q8_memo.pop_back();
    }
#if defined(GGML_USE_HIP)
    ggml_cuda_mmb_release_all(); // MMB caches and the bf16 weight shadows keyed by weight address
#endif

    size_t freed = 0;
    for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device) {
        for (int stream = 0; stream < GGML_CUDA_MAX_STREAMS; ++stream) {
            if (cuda_ctx->pools[device][stream] != nullptr) {
                freed += cuda_ctx->pools[device][stream]->trim();
            }
        }
    }
    return freed;
}

// Shared cold-charge helpers also drive the real allocating call sites. The
// conservative branch unions below cover local eager placement only; any path
// with retained opaque MMB owners remains explicitly unsupported.
static ggml_cuda_pool_fragment ggml_cuda_size_matrix_pool(const ggml_tensor *dst, int device) {
    ggml_cuda_pool_fragment out;
    const auto *a = dst->src[0];
    const auto *b = dst->src[1];
    if (!a || !b || b->ne[0] != a->ne[0] || dst->type != GGML_TYPE_F32 ||
        b->ne[1] < 1 || b->ne[1] > 8192 || b->ne[2] < 1 || b->ne[3] < 1) {
        out.reason = "unsupported matrix shape/type";
        return out;
    }
    const auto cc = ggml_cuda_info().devices[device].cc;
    const size_t k = size_t(a->ne[0]), n = size_t(a->ne[1]), cols = size_t(b->ne[1]);
#if defined(GGML_USE_HIP)
    if (dst->op_params[GGML_DS41_MXFP8_HILO_PARAM]) {
        if (!ggml_cuda_ds41_mxfp8_hilo_supported(dst, device)) {
            out.reason = "invalid scoped MXFP8 HILO request";
            return out;
        }
        out.add(ggml_ds41_mxfp8_hilo_scratch_bytes(
            dst->op_params[GGML_DS41_MXFP8_HILO_ROLE_PARAM], a->ne[0], a->ne[1], b->ne[1]));
        out.supported = true;
        out.reason = nullptr;
        return out;
    }
#endif
    if (a->type == GGML_TYPE_MXFP8) {
        if (!ggml_is_contiguous(a) || b->type != GGML_TYPE_F32) {
            out.reason = "unqualified MXFP8 layout/activation";
            return out;
        }
        // Default backend roots are >=16-byte aligned; preserve view offsets
        // rather than treating null metadata pointers as alignment evidence.
        const bool aligned_views = (a->view_offs % 8 == 0 && b->view_offs % 16 == 0);
        if (aligned_views && ggml_cuda_mxfp8_mul_mat_vec_supported(a, b, dst)) {
            out.supported = true;
            out.reason = nullptr;
            return out;
        }
        if (!ggml_is_contiguous(b))
            out.add(ggml_cuda_pool_checked_mul(ggml_cuda_matrix_pack_elements(
                true, k, cols, size_t(ggml_nelements(b))), sizeof(float)));
        const auto request = ggml_cuda_bf16_blas_sizes(k, n, cols, true, true,
            cols > MXFP8_MMV_MAX_NCOLS && dst->op_params[0] == GGML_PREC_DEFAULT);
        out.add(ggml_cuda_pool_checked_mul(request.weights_elements, sizeof(uint16_t)));
        out.add(ggml_cuda_pool_checked_mul(request.activation_elements, sizeof(uint16_t)));
        out.add(ggml_cuda_pool_checked_mul(request.output_elements, sizeof(uint16_t)));
        out.supported = true;
        out.reason = nullptr;
        return out;
    }
    if (ggml_is_quantized(a->type)) {
        if (!ggml_is_contiguous(a) || b->type != GGML_TYPE_F32 ||
            a->type == GGML_TYPE_Q3_1_ROCMFP3_MIX ||
            a->type == GGML_TYPE_Q2_1_ROCMFP2_MIX) {
            out.reason = "unqualified quantized matrix layout/codebook";
            return out;
        }
        const bool routed = dst->op == GGML_OP_MUL_MAT_ID;
        const auto *ids = routed ? dst->src[2] : nullptr;
        if ((routed && (!ids || b->ne[2] > 5 || ids->extra)) ||
            (!routed && ggml_mul_mat_is_grouped_src(dst))) {
            out.reason = "unqualified routed/grouped quantized profile";
            return out;
        }
        const size_t padded_k = ggml_cuda_pool_checked_add(k, MATRIX_ROW_PADDING - 1) /
                                MATRIX_ROW_PADDING * MATRIX_ROW_PADDING;
        const size_t activation_rows = size_t(ggml_nrows(b));
        const int width = int(routed ? b->ne[2] : b->ne[1]);
        const int max_mmvq = routed ? get_mmvq_mmid_max_batch(a->type, cc)
                                    : get_mmvq_dense_max_batch(a->type, cc);
        if (width <= max_mmvq && (!routed ||
            !ggml_cuda_mmvq_mmid_grouped_enabled(a->type, cc, width,
                int(ggml_cuda_pool_checked_mul(size_t(ids->ne[0]), size_t(width)))))) {
            // A distinct allocation per node is conservative for memo keys
            // shared by gate/up/reshape nodes. These owners survive until the
            // next evaluation begins, so they are NOT a max-per-node cost.
            out.add(ggml_cuda_mmq_activation_bytes(padded_k, activation_rows, 0,
                sizeof(block_q8_1), QK8_1, sizeof(block_q8_1_mmq)), true);
            // Normal paged execution fixes batch-invariant dispatch. Keep a
            // safe union for a smaller external MMVQ ceiling too, rather than
            // depending on startup's current thread-local override state.
            if (!routed && width > ggml_cuda_mmvq_max_ncols()) {
                if (!ggml_cuda_should_use_mmq(dst, cc, width, 0)) {
                    out.reason = "alternate small-width quantized fallback not covered";
                    return out;
                }
                out.add(ggml_cuda_mmq_activation_bytes(padded_k, activation_rows,
                    get_mmq_x_max_host(cc), sizeof(block_q8_1), QK8_1, sizeof(block_q8_1_mmq)));
            }
            out.supported = true;
            out.reason = nullptr;
            return out;
        }
        if ((!routed && ggml_cuda_mmb_supported_mm(a, b, dst)) ||
            (routed && ggml_cuda_mmb_supported_mmid(a, b, ids, dst))) {
            out.reason = "retained MMB quantized owners not covered";
            return out;
        }
        if (!ggml_cuda_should_use_mmq(dst, cc, width, routed ? int(a->ne[2]) : 0)) {
            out.reason = "quantized BLAS/sorted fallback not covered";
            return out;
        }
        const size_t tile_x = size_t(get_mmq_x_max_host(cc));
        if (routed) {
            const auto routes = ggml_cuda_mmq_route_sizes(size_t(b->ne[2]),
                size_t(ids->ne[0]), size_t(a->ne[2]), tile_x);
            out.add(ggml_cuda_pool_checked_mul(routes.src_ids, sizeof(int32_t)));
            out.add(ggml_cuda_pool_checked_mul(routes.dst_ids, sizeof(int32_t)));
            out.add(ggml_cuda_pool_checked_mul(routes.expert_bounds, sizeof(int32_t)));
            out.add(ggml_cuda_mmq_activation_bytes(padded_k, routes.src_ids, tile_x,
                sizeof(block_q8_1), QK8_1, sizeof(block_q8_1_mmq)));
            // Optional persistent compact-MMQ queue is nested inside those
            // live parent buffers. Its upper capacity is one task per route.
            out.add(ggml_cuda_pool_checked_mul(routes.src_ids, 2 * sizeof(int32_t)));
            out.add(sizeof(int32_t));
        } else {
            out.add(ggml_cuda_mmq_activation_bytes(padded_k, activation_rows, tile_x,
                sizeof(block_q8_1), QK8_1, sizeof(block_q8_1_mmq)));
        }
        out.supported = true;
        out.reason = nullptr;
        return out;
    }
    if (dst->op == GGML_OP_MUL_MAT_ID) {
        out.reason = "float routed matrix not qualified";
        return out;
    }
    // The typed cohort HC mix is a thin, plain F16 matrix. Its existing
    // gfx1151 MMVF route precedes MMF/MMB/BLAS and allocates no pool storage.
    // Qualify only that geometry and the live dispatcher decision: disabling
    // narrow-F16 admission must not silently certify a BLAS fallback. F16_LT
    // cannot intercept this F32 activation (it requires F16 and >=512 columns).
    if (dst->op == GGML_OP_MUL_MAT && GGML_CUDA_CC_IS_RDNA3_5(cc) &&
        a->type == GGML_TYPE_F16 && a->ne[0] == 20480 && a->ne[1] == 24 &&
        a->ne[2] == 1 && a->ne[3] == 1 && b->type == GGML_TYPE_F32 &&
        b->ne[1] <= 8 && b->ne[2] == 1 && b->ne[3] == 1 &&
        dst->ne[0] == 24 && dst->ne[1] == b->ne[1] &&
        dst->ne[2] == 1 && dst->ne[3] == 1 &&
        !ggml_mul_mat_is_grouped_src(dst) &&
        ggml_is_contiguous(a) && ggml_is_contiguous(b) && ggml_is_contiguous(dst) &&
        ggml_cuda_should_use_mmvf(a->type, cc, a->ne, a->nb, b->ne[1])) {
        out.supported = true;
        out.reason = nullptr;
        return out;
    }
    if ((a->type != GGML_TYPE_F32 && a->type != GGML_TYPE_BF16) ||
        b->type != GGML_TYPE_F32 || !ggml_is_contiguous(a)) {
        out.reason = "unqualified dense matrix branch";
        return out;
    }
    if (ggml_cuda_should_use_mmvf(a->type, cc, a->ne, a->nb, b->ne[1]) ||
        ggml_cuda_should_use_mmf(a->type, cc, ggml_cuda_info().devices[device].warp_size,
                                a->ne, a->nb, b->ne[1], false)) {
        out.supported = true; // Dense custom float kernels have no pool owner.
        out.reason = nullptr;
        return out;
    }
    if (ggml_cuda_mmb_supported_mm(a, b, dst)) {
        out.reason = "retained MMB activation/shadow owners not covered";
        return out;
    }
    if (!ggml_is_contiguous(b))
        out.add(ggml_cuda_pool_checked_mul(size_t(ggml_nelements(b)), sizeof(float)));
    if (a->type == GGML_TYPE_BF16) {
        // The direct and batched BLAS paths are mutually exclusive. Including
        // the full batched conversion/output plus the outer pack is a safe
        // union without assigning chunk width to unrelated tied-head nodes.
        out.add(ggml_cuda_pool_checked_mul(size_t(ggml_nelements(b)), sizeof(uint16_t)));
        out.add(ggml_cuda_pool_checked_mul(size_t(ggml_nelements(dst)), sizeof(uint16_t)));
    }
    if (b->ne[2] * b->ne[3] > 1) {
        const size_t batches = ggml_cuda_pool_checked_mul(size_t(b->ne[2]), size_t(b->ne[3]));
        out.add(ggml_cuda_pool_checked_mul(ggml_cuda_pool_checked_mul(batches, 2), sizeof(void *)));
        out.add(ggml_cuda_pool_checked_mul(batches, sizeof(void *)));
    }
    out.supported = true;
    out.reason = nullptr;
    return out;
}

static ggml_cuda_pool_fragment ggml_cuda_size_node_pool(const ggml_tensor *node, int device) {
    ggml_cuda_pool_fragment out;
    switch (node->op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            return ggml_cuda_size_matrix_pool(node, device);
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_size_flash_attn_pool(node, device);
        case GGML_OP_TOP_K:
            return ggml_cuda_size_top_k_pool(node, device);
        case GGML_OP_MEAN:
            if (ggml_nrows(node->src[0]) == 1 && node->src[0]->ne[0] > 65536) {
                out.reason = "generic CUB mean workspace not covered";
                return out;
            }
            out.supported = true;
            out.reason = nullptr;
            return out;
        case GGML_OP_SOFT_MAX:
            if (node->src[0]->ne[0] / ggml_nrows(node->src[0]) > 8192) {
                const auto bytes = ggml_cuda_pool_checked_mul(
                    ggml_cuda_softmax_scratch_elements(ggml_cuda_info().devices[device].nsm),
                    sizeof(float));
                out.add(bytes);
                out.add(bytes);
            }
            out.supported = true;
            out.reason = nullptr;
            return out;
        // Audited direct-kernel operations: no ctx.pool allocation. Fusions
        // spanning these nodes require separate qualification, not a zero-cost
        // assumption for every arbitrary backend graph.
        case GGML_OP_NONE: case GGML_OP_RESHAPE: case GGML_OP_VIEW:
        case GGML_OP_PERMUTE: case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS: case GGML_OP_SET_ROWS: case GGML_OP_DUP:
        case GGML_OP_GET_ROWS_BACK: case GGML_OP_ADD_ID: case GGML_OP_ACC:
        case GGML_OP_SUM_ROWS: case GGML_OP_GATED_RMS_NORM_F16:
        case GGML_OP_SQRT: case GGML_OP_ARANGE: case GGML_OP_POOL_2D:
        case GGML_OP_DS41_DSPARK_FP8_QAT:
        case GGML_OP_DS41_INDEXER_PACK: case GGML_OP_DS41_INDEXER_TOPK:
        case GGML_OP_DS41_VOCAB_PACK: case GGML_OP_DS41_VOCAB_TOP1:
        case GGML_OP_DS4_HC: case GGML_OP_DS4_INDEXER_QAT:
        case GGML_OP_DS4_INDEXER_SCORE: case GGML_OP_DS4_INDEXER_MASK:
        case GGML_OP_DS41_ADAPTIVE_FFN: case GGML_OP_DS41_BULK_FFN:
        case GGML_OP_DS41_PREFILL_CAPTURE: case GGML_OP_DS4_MOE_COMBINE:
        case GGML_OP_CONT: case GGML_OP_CPY: case GGML_OP_SET:
        case GGML_OP_ADD: case GGML_OP_ADD1: case GGML_OP_SUB:
        case GGML_OP_MUL: case GGML_OP_DIV: case GGML_OP_SCALE:
        case GGML_OP_UNARY: case GGML_OP_GLU: case GGML_OP_CLAMP:
        case GGML_OP_RMS_NORM: case GGML_OP_NORM: case GGML_OP_CONCAT:
        case GGML_OP_REPEAT: case GGML_OP_PAD: case GGML_OP_ARGMAX:
        case GGML_OP_ROPE: case GGML_OP_DIAG_MASK_INF:
            out.supported = true;
            out.reason = nullptr;
            return out;
        default:
            out.reason = ggml_op_name(node->op);
            return out;
    }
}

bool ggml_backend_cuda_size_graph_pool(ggml_backend_buffer_type_t type,
        ggml_cgraph *graph, ggml_cuda_graph_pool_estimate *result) {
    if (!result) return false;
    *result = {};
    if (!type || !graph || !ggml_backend_buft_is_cuda(type) ||
        ggml_backend_buft_get_alignment(type) < 16) {
        result->reason = "requires aligned local HIP buffer type";
        return false;
    }
    const auto *ctx = static_cast<const ggml_backend_cuda_buffer_type_context *>(type->context);
    const int device = ctx->device;
    if (ggml_cuda_info().devices[device].cc != GGML_CUDA_CC_OFFSET_AMD + 0x1151 ||
        ggml_cuda_info().devices[device].vmm) {
        result->reason = "requires gfx1151 legacy pool";
        return false;
    }
    if (ggml_cuda_qwen4exp_enabled() || ggml_cuda_qwen4exp_graph()) {
        result->reason = "Qwen-specific retained fusion owners not qualified";
        return false;
    }
    try {
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            // Keep the original per-node estimates and normalized tensor owner:
            // launch-only alias/device checks may still select the old path.
            if (ggml_cuda_hc_f32_rms_dot_match(graph, i, device) >= 0) {
                ggml_cuda_pool_fragment fused;
                fused.add(ggml_cuda_pool_checked_mul(
                    ggml_cuda_ds4_hc_f32_rms_dot_partial_elements(), sizeof(float)));
                result->transient_charge = std::max(result->transient_charge, fused.transient_charge);
                result->largest_request = std::max(result->largest_request, fused.largest_request);
            }
            const auto fragment = ggml_cuda_size_node_pool(ggml_graph_node(graph, i), device);
            if (!fragment.supported) {
                if (!result->unsupported_nodes) {
                    result->first_unsupported_node = i;
                    result->reason = fragment.reason;
                }
                ++result->unsupported_nodes;
            }
            result->transient_charge = std::max(result->transient_charge, fragment.transient_charge);
            result->retained_charge = ggml_cuda_pool_checked_add(result->retained_charge, fragment.retained_charge);
            result->largest_request = std::max(result->largest_request, fragment.largest_request);
        }
        result->total_charge = ggml_cuda_pool_checked_add(result->transient_charge, result->retained_charge);
        result->complete = !result->unsupported_nodes;
        return result->complete;
    } catch (const std::bad_alloc &) {
        result->reason = "pool sizing arithmetic overflow";
        result->complete = false;
        return false;
    }
}

bool ggml_backend_cuda_set_eager_pool_budget(ggml_backend_t backend,
                                             std::shared_ptr<ggml_cuda_eager_pool_budget> budget) {
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    if (!backend || !ggml_backend_is_cuda(backend))
        return false;
    auto *ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    if (ctx->curr_stream_no != 0 ||
        ggml_cuda_info().devices[ctx->device].cc != GGML_CUDA_CC_OFFSET_AMD + 0x1151)
        return false;
    if (budget &&
        ggml_cuda_workspace_devices[ctx->device].provider_snapshot() != budget->provider())
        return false;
    for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device)
        for (int stream = 0; stream < GGML_CUDA_MAX_STREAMS; ++stream)
            if ((device != ctx->device || stream != 0) && ctx->pools[device][stream])
                return false;
    cudaStreamCaptureStatus capture_status;
    CUDA_CHECK(cudaStreamIsCapturing(ctx->stream(), &capture_status));
    if (capture_status != cudaStreamCaptureStatusNone)
        return false;
    std::function<void(bool)> next_guard;
    if (budget) {
        const auto expected = budget->provider();
        next_guard = [ctx, expected](bool fence) {
            // This mode is compiled only without HIP graph support. Draft
            // and head callers need not request a redundant eager TLS override;
            // actual stream capture and provider identity remain authoritative.
            if (ctx->curr_stream_no != 0 ||
                ggml_cuda_workspace_devices[ctx->device].provider_snapshot() != expected)
                throw std::logic_error("bounded pool outside admitted eager profile");
            cudaStreamCaptureStatus status;
            CUDA_CHECK(cudaStreamIsCapturing(ctx->stream(), &status));
            if (status != cudaStreamCaptureStatusNone) {
                auto *base=ctx->pools[ctx->device][0].get();
                auto *pool=base && base->is_legacy()?static_cast<ggml_cuda_pool_leg *>(base):nullptr;
                if(fence || !pool || !pool->replay_capture_authorized ||
                   !pool->arena_mode || !pool->arena_ptr || !pool->arena_plan)
                    throw std::logic_error("bounded pool cannot retire capture-owned addresses");
            }
            if (fence)
                CUDA_CHECK(cudaStreamSynchronize(ctx->stream()));
        };
    }
    auto &base = ctx->pool();
    if (!base.is_legacy())
        return false;
    auto &pool = static_cast<ggml_cuda_pool_leg &>(base);
    size_t cached_bytes = 0;
    for (const auto &entry : pool.free_buffers)
        cached_bytes += entry.first;
    // Reject live owners before any cache/memo retirement. A smaller budget
    // must not change their lifetime, even when the caller violates idle scope.
    if (cached_bytes + pool.arena_capacity != pool.pool_size || pool.eager_active)
        return false;
    ggml_backend_cuda_trim_pool(backend);
    GGML_ASSERT(!pool.pool_size);
    pool.eager_budget = std::move(budget);
    pool.eager_physical = pool.eager_active = pool.eager_peak = pool.eager_evicted =
        pool.eager_oversized = 0;
    // Both shared_ptr and std::function move assignments are noexcept. Build
    // the potentially allocating callback before changing installed policy.
    pool.eager_guard = std::move(next_guard);
    return true;
#else
    GGML_UNUSED(backend);
    GGML_UNUSED(budget);
    return false;
#endif
}
bool ggml_backend_cuda_resize_eager_pool_budget(ggml_backend_t backend,
        size_t expected_limit,size_t requested_limit) {
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    if(!backend || !ggml_backend_is_cuda(backend))return false;
    auto *ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    // Do not create a pool or install initial policy via a resize request.
    if(ctx->curr_stream_no!=0)return false;
    auto *base=ctx->pools[ctx->device][0].get();
    if(!base || !base->is_legacy())return false;
    auto &pool=*static_cast<ggml_cuda_pool_leg *>(base);
    if(!pool.eager_budget || !ggml_cuda_eager_pool_resize_allowed(
            pool.eager_budget->bytes(),expected_limit,requested_limit,pool.eager_active,
            pool.arena_mode || pool.replay_capture_authorized ||
                (pool.arena_plan && !pool.arena_plan->empty())))return false;
    // Build all fallible policy state before the existing setter retires any
    // cached physical owner. Its provider/capture/device checks stay authoritative.
    auto next=std::make_shared<ggml_cuda_eager_pool_budget>(pool.eager_budget->provider(),requested_limit);
    return ggml_backend_cuda_set_eager_pool_budget(backend,std::move(next));
#else
    GGML_UNUSED(backend);GGML_UNUSED(expected_limit);GGML_UNUSED(requested_limit);
    return false;
#endif
}

bool ggml_backend_cuda_get_eager_pool_stats(ggml_backend_t backend,
                                            ggml_cuda_eager_pool_stats *stats) {
    if (!backend || !stats || !ggml_backend_is_cuda(backend))
        return false;
    auto *ctx = static_cast<ggml_backend_cuda_context *>(backend->context);
    auto &base = ctx->pool();
    if (!base.is_legacy())
        return false;
    auto &pool = static_cast<ggml_cuda_pool_leg &>(base);
    if (!pool.eager_budget)
        return false;
    *stats = {pool.eager_budget->bytes(), pool.eager_physical, pool.eager_active, pool.eager_peak,
              pool.eager_evicted,         pool.eager_oversized};
    return true;
}


bool ggml_backend_cuda_retire_completed_graph_memos(ggml_backend_t backend) {
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    if(!backend || !ggml_backend_is_cuda(backend))return false;
    auto *ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    if(ctx->curr_stream_no!=0 || !ctx->stream_context().concurrent_events.empty())return false;
    cudaStreamCaptureStatus status;
    if(cudaStreamIsCapturing(ctx->stream(),&status)!=cudaSuccess || status!=cudaStreamCaptureStatusNone ||
       hipStreamQuery(ctx->stream())!=hipSuccess)return false;
    // The same LIFO cleanup normally performed at graph_compute entry. The
    // explicit completion query proves no GPU reader can still use a memo.
    while(!ctx->luce_q8_memo.empty())ctx->luce_q8_memo.pop_back();
    return true;
#else
    GGML_UNUSED(backend);return false;
#endif
}
bool ggml_backend_cuda_preflight_eager_arena(ggml_backend_t backend,
        ggml_cgraph *graph,ggml_cuda_graph_pool_estimate *bound) {
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    if(!bound)return false;
    *bound={};
    if(!backend || !graph || !ggml_backend_is_cuda(backend)){bound->reason="invalid local backend or graph";return false;}
    const char *env=std::getenv("GGML_CUDA_EAGER_POOL_ARENA");
    if(!env || std::strcmp(env,"1")){bound->reason="arena not requested";return false;}
    auto *ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    ggml_cuda_set_device(ctx->device);
    if(ctx->curr_stream_no!=0 || !ctx->stream_context().concurrent_events.empty()){bound->reason="concurrent owner stream";return false;}
    auto *base=ctx->pools[ctx->device][0].get();
    auto *pool=base && base->is_legacy()?static_cast<ggml_cuda_pool_leg *>(base):nullptr;
    if(!pool){bound->reason="no legacy owner pool";return false;}
    if(!pool->eager_budget){bound->reason="no admitted owner budget";return false;}
    if(pool->eager_active){bound->reason="legacy scratch owners still live";return false;}
    if(pool->arena_plan && !pool->arena_plan->empty()){bound->reason="arena scratch owners still live";return false;}
    const auto provider=ggml_cuda_workspace_devices[ctx->device].provider_snapshot();
    if(!provider || provider!=pool->eager_budget->provider()){bound->reason="owner provider differs";return false;}
    cudaStreamCaptureStatus status;
    if(cudaStreamIsCapturing(ctx->stream(),&status)!=cudaSuccess || status!=cudaStreamCaptureStatusNone){bound->reason="owner stream capture active";return false;}
    if(!ggml_backend_cuda_size_graph_pool(ggml_backend_get_default_buffer_type(backend),graph,bound) || !bound->complete)return false;
    if(bound->total_charge>pool->eager_budget->bytes()){bound->reason="slice exceeds admitted cap";return false;}
    return true;
#else
    GGML_UNUSED(backend);GGML_UNUSED(graph);GGML_UNUSED(bound);return false;
#endif
}

#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
#include "eager-signature-buffer.h"
#include "eager-signature-block.h"
// Signature serialization is bounded and compared byte-for-byte, never by hash.
// Only metadata/pointers are included: device input values intentionally vary.
template<class Emit> static bool ggml_cuda_eager_signature(
        ggml_backend_cuda_context &ctx,const ggml_cgraph &graph,Emit emit) {
    size_t size=0;
    auto bytes=[&](const void *p,size_t n) {
        if(n>ggml_cuda_eager_replay_state::max_signature-size)return false;
        size+=n;return emit(p,n);
    };
    auto number=[&](uint64_t v) {
        uint8_t encoded[10];size_t n=0;
        do {encoded[n]=uint8_t(v&127);v>>=7;if(v)encoded[n]|=128;++n;}while(v);
        return bytes(encoded,n);
    };
    auto pointer=[&](const void *p){return number(uint64_t(reinterpret_cast<uintptr_t>(p)));};
    // Reversible zero compression, including bytes after a name's first NUL.
    // Mode0 records the complete nonzero prefix; mode1 records a 64-bit byte
    // bitmap plus all nonzero bytes. Neither format hashes or rounds values.
    auto block64=[&](const void *data) {
        return ggml_eager_signature_block64(data,number,bytes);
    };
    static_assert(GGML_MAX_OP_PARAMS==64 && GGML_MAX_NAME==64,"signature byte-block contract");
    // Borrow only the graph's READ-ONLY collision-resolved membership table.
    // A separately admitted/reset bitset marks first visits; no hash/gradient
    // state is changed and absent dependencies fail safely before execution.
    const auto &visited=graph.visited_hash_set;
    constexpr size_t max_visited_slots=size_t(1)<<20; // <=128KiB transient metadata
    if(!visited.size || visited.size>max_visited_slots || !visited.used || !visited.keys)return false;
    std::vector<uint64_t,ggml_cuda_workspace_allocator<uint64_t>> seen(
        (visited.size+63)/64,0,
        ggml_cuda_workspace_allocator<uint64_t>(&ggml_cuda_workspace_devices[ctx.device]));
    auto tensor=[&](const ggml_tensor *t) {
        if(!pointer(t))return false;
        if(!t)return true;
        const size_t slot=ggml_hash_find(&visited,t);
        if(slot==GGML_HASHSET_FULL || slot>=visited.size ||
           !ggml_bitset_get(visited.used,slot) || visited.keys[slot]!=t)return false;
        const uint64_t bit=uint64_t(1)<<(slot%64);
        const bool fresh=(seen[slot/64]&bit)==0;
        if(!number(fresh?1:0))return false;
        if(!fresh)return true;
        seen[slot/64]|=bit;
        if(!pointer(t->data)||!pointer(t->buffer)||!pointer(t->extra)||
           !number(uint64_t(t->type))||!number(uint64_t(t->op))||!number(uint64_t(t->flags)))return false;
        for(int i=0;i<GGML_MAX_DIMS;++i)if(!number(uint64_t(t->ne[i])))return false;
        for(int i=0;i<GGML_MAX_DIMS;++i)if(!number(uint64_t(t->nb[i])))return false;
        return block64(t->op_params)&&pointer(t->view_src)&&number(t->view_offs)&&block64(t->name);
    };
    if(!number(uint64_t(ctx.device))||!pointer(ctx.stream())||!number(uint64_t(graph.n_nodes))||
       !number(uint64_t(ggml_cuda_mmvq_max_ncols_override))||!number(uint64_t(ggml_cuda_ds4_mix_mmv_max_tokens))||
       !number(ggml_cuda_mmvq_batch_invariant_enabled)||!number(uint64_t(qwen4exp_profile))||
       !number(ggml_cuda_graphs_disabled_override)||!number(ggml_cuda_skip_props_check))return false;
    for(int i=0;i<graph.n_nodes;++i) {
        const auto *n=graph.nodes[i];
        if(!tensor(n))return false;
        uint64_t source_slots=0;
        for(int j=0;j<GGML_MAX_SRC;++j)if(n->src[j])source_slots|=uint64_t(1)<<j;
        if(!number(source_slots))return false;
        for(int j=0;j<GGML_MAX_SRC;++j)if(n->src[j] && !tensor(n->src[j]))return false;
    }
    // Dispatch/fusion controls may change only between quiescent requests.
    extern char **environ;
    for(char **e=environ;*e;++e)
        if(std::strncmp(*e,"GGML_",5)==0 || std::strncmp(*e,"LUCE_",5)==0) {
            const size_t n=std::strlen(*e)+1;
            if(!number(n)||!bytes(*e,n))return false;
        }
    return true;
}
static bool ggml_cuda_eager_graph_supported(ggml_backend_cuda_context &ctx,ggml_cgraph &graph) {
    if(!ggml_cuda_eager_topology_nodes_supported(size_t(graph.n_nodes)) ||
       ctx.curr_stream_no!=0 || !ctx.stream_context().concurrent_events.empty())return false;
    for(int i=0;i<graph.n_nodes;++i) {
        const auto *n=graph.nodes[i];
        // MMID's generic sort path reads IDs back and synchronizes. Initially
        // reject all MMID/collective/mailbox/custom-prefill branches rather
        // than assuming graph-pool sizing establishes capture compatibility.
        if(n->op==GGML_OP_MUL_MAT_ID || n->op==GGML_OP_MOE_FUSED ||
           n->op==GGML_OP_DS41_PREFILL_CAPTURE || n->op==GGML_OP_DS41_BULK_FFN)
            return false;
        for(int j=-1;j<GGML_MAX_SRC;++j) {
            const auto *t=j<0?n:n->src[j];
            if(t && t->buffer) {
                const auto type=t->buffer->buft;
                const bool local_cuda=ggml_backend_buft_is_cuda(type) && static_cast<const ggml_backend_cuda_buffer_type_context *>(type->context)->device==ctx.device;
                const bool mapped_host=ggml_cuda_info().devices[ctx.device].integrated && ggml_backend_buft_is_cuda_host(type);
                if((!local_cuda && !mapped_host) || ggml_backend_buft_is_cuda_split(type))return false;
            }
        }
    }
    return true; // Additional complete pool-sizing gate is required below.
}
static bool ggml_cuda_eager_replay_evaluate(ggml_backend_cuda_context &ctx,
                                           ggml_cgraph &graph) {
    auto owner=ctx.eager_replay;
    if(!owner || owner->armed_graph!=&graph || !owner->resident_lease)return false;
    auto &state=*owner;
    if(state.in_compute){state.fallback("nested_evaluation");return false;}
    state.in_compute=true;
    struct Computing {bool &active;~Computing(){active=false;}} computing{state.in_compute};
    ++state.stats.scope_eligible; state.stats.graph_nodes=graph.n_nodes;
    auto *base=ctx.pools[ctx.device][0].get();
    auto *pool=base && base->is_legacy()?static_cast<ggml_cuda_pool_leg *>(base):nullptr;
    if(!pool || !pool->eager_budget || !pool->arena_mode || !pool->arena_plan ||
       !ggml_cuda_eager_graph_supported(ctx,graph)) {
        state.fallback("unsupported_graph_or_arena");return false;
    }
    const auto provider=ggml_cuda_workspace_devices[ctx.device].provider_snapshot();
    if(!provider || provider!=state.provider || provider!=pool->eager_budget->provider()) {
        state.clear(ggml_cuda_eager_replay_state::Eviction::provider);state.fallback("provider_changed");return false;
    }
    cudaStreamCaptureStatus status;
    if(cudaStreamIsCapturing(ctx.stream(),&status)!=cudaSuccess || status!=cudaStreamCaptureStatusNone) {
        state.fallback("nested_capture");return false;
    }
    size_t required=0;
    std::array<bool,ggml_cuda_eager_replay_state::cache_entries> matches{};
    for(size_t i=0;i<matches.size();++i)
        matches[i]=state.entries[i].generation==pool->arena_generation && !state.entries[i].signature.empty();
    bool bounded=false;
    bool any_match=std::any_of(matches.begin(),matches.end(),[](bool value){return value;});
    // Buffer only while an exact match remains possible. On a complete miss,
    // continue validating/serializing every field but count without copying.
    // The final partial block is mandatory before accepting a match.
    try {
        ggml_eager_signature_buffer buffered([&](const void *p,size_t n){
            any_match=false;
            for(size_t i=0;i<matches.size();++i)if(matches[i]) {
                const auto &signature=state.entries[i].signature;
                if(required>signature.size() || n>signature.size()-required ||
                   std::memcmp(signature.data()+required,p,n)!=0)matches[i]=false;
                any_match=any_match||matches[i];
            }
            required+=n;return true;
        });
        bounded=ggml_cuda_eager_signature(ctx,graph,[&](const void *p,size_t n){
            if(!any_match){required+=n;return true;}
            return buffered.write(p,n);
        }) && buffered.flush();
    } catch(...) {state.fallback("signature_index_admission");return false;}
    if(!bounded) {state.fallback("signature_limit");return false;}
    ggml_cuda_eager_replay_state::Entry *selected=nullptr;
    for(size_t i=0;i<matches.size();++i)
        if(matches[i] && required==state.entries[i].signature.size()) {selected=&state.entries[i];break;}
    const bool hit=selected!=nullptr;
    if(!selected) {
        ++state.stats.key_misses;
        // Empty slots precede LRU replacement. Only an explicitly scoped
        // target invocation participates in this LRU; draft graphs do not.
        selected=&state.entries[0];
        for(auto &entry:state.entries) {
            if(entry.signature.empty()){selected=&entry;break;}
            if(entry.last_use<selected->last_use)selected=&entry;
        }
        size_t other_capacity=0;
        for(const auto &entry:state.entries)if(&entry!=selected)other_capacity+=entry.signature.capacity();
        if(required>state.max_signature) {state.fallback("total_signature_limit");return false;}
        // Keep the selected slot address stable while evicting additional LRU
        // metadata if necessary. The aggregate capacity bound stays 8MiB.
        while(other_capacity>state.max_signature-required) {
            ggml_cuda_eager_replay_state::Entry *victim=nullptr;
            for(auto &candidate:state.entries)if(&candidate!=selected && !candidate.signature.empty() &&
                (!victim || candidate.last_use<victim->last_use))victim=&candidate;
            if(!victim){state.fallback("total_signature_limit");return false;}
            other_capacity-=victim->signature.capacity();
            state.clear_entry(*victim,ggml_cuda_eager_replay_state::Eviction::lru);
        }
        state.clear_entry(*selected,ggml_cuda_eager_replay_state::Eviction::lru);state.stats.last_eviction="signature_or_generation";
        try {
            // The fixed signature slab can be fragmented by other variants.
            // Retire optional LRU slices and retry, never grow the slab.
            for(;;) {
                try {selected->signature.reserve(required);break;}
                catch(const std::bad_alloc &) {
                    ggml_cuda_eager_replay_state::Entry *victim=nullptr;
                    for(auto &candidate:state.entries)if(&candidate!=selected && !candidate.signature.empty() &&
                        (!victim || candidate.last_use<victim->last_use))victim=&candidate;
                    if(!victim)throw;
                    other_capacity-=victim->signature.capacity();
                    state.clear_entry(*victim,ggml_cuda_eager_replay_state::Eviction::lru);
                }
            }
            if(selected->signature.capacity()>state.max_signature-other_capacity) {
                state.clear_entry(*selected);state.fallback("total_signature_limit");return false;
            }
            if(!ggml_cuda_eager_signature(ctx,graph,[&](const void *p,size_t n){
                const auto *data=static_cast<const uint8_t *>(p);
                selected->signature.insert(selected->signature.end(),data,data+n);return true;
            })) {state.clear_entry(*selected);state.fallback("signature_limit");return false;}
        } catch(...) {state.clear_entry(*selected);state.fallback("signature_admission");return false;}
    }
    if(!hit)state.refresh_sizes();
    auto &entry=*selected;
    entry.last_use=++state.counter;
    if(!hit) {
        // Warm each variant independently before its first capture.
        ggml_cuda_graph_evaluate_and_capture(&ctx,&graph,false,false,nullptr);
        while(!ctx.luce_q8_memo.empty())ctx.luce_q8_memo.pop_back();
        try {pool->ensure_arena_storage();}
        catch(...) {state.clear_entry(entry);state.fallback("warm_materialization_failed");return true;}
        entry.generation=pool->arena_generation;pool->replay_owner=owner;
        ++state.stats.warmups;return true;
    }
    if(entry.exec) {
        // Launch failure may have queued writes; never rerun its journals.
        CUDA_CHECK(cudaGraphLaunch(entry.exec,ctx.stream()));
        ++state.stats.replays;return true;
    }
    if(!pool->arena_ptr) {state.fallback("not_materialized");return false;}
    if(!state.opaque_permit)try {state.opaque_permit=provider->acquire_eager_replay_opaque(state.opaque_admission);}
    catch(...) {state.fallback("opaque_admission");return false;}
    if(!state.opaque_permit) {state.fallback("opaque_admission");return false;}
    struct CaptureLock {
        CaptureLock(){std::lock_guard<std::mutex> lock(ggml_cuda_lock);ggml_cuda_lock_counter.fetch_add(1,std::memory_order_relaxed);}
        ~CaptureLock(){ggml_cuda_lock_counter.fetch_sub(1,std::memory_order_relaxed);ggml_cuda_lock_cv.notify_all();}
    } capture_lock;
    if(cudaStreamBeginCapture(ctx.stream(),hipStreamCaptureModeThreadLocal)!=cudaSuccess) {
        state.release_unused_opaque();state.fallback("begin_capture_failed");return false;
    }
    struct CaptureScope {
        ggml_backend_cuda_context &ctx;ggml_cuda_pool_leg &pool;
        bool active=true;
        CaptureScope(ggml_backend_cuda_context &c,ggml_cuda_pool_leg &p):ctx(c),pool(p){pool.replay_capture_authorized=true;}
        cudaError_t finish(cudaGraph_t *out) {
            bool clean=true;
            try {while(!ctx.luce_q8_memo.empty())ctx.luce_q8_memo.pop_back();}
            catch(...) {clean=false;}
            const auto result=cudaStreamEndCapture(ctx.stream(),out);
            active=false;pool.replay_capture_authorized=false;
            if(!clean)GGML_ABORT("replay capture memo retirement failed");
            return result;
        }
        ~CaptureScope(){if(active){cudaGraph_t partial=nullptr;finish(&partial);if(partial)CUDA_CHECK(cudaGraphDestroy(partial));}}
    } capture_scope(ctx,*pool);
    bool evaluated=false;
    try {ggml_cuda_graph_evaluate_and_capture(&ctx,&graph,false,false,nullptr);evaluated=true;}
    catch(...) {} // The scope ALWAYS ends capture before optional eager fallback.
    cudaGraph_t captured=nullptr;
    const auto ended=capture_scope.finish(&captured);
    if(!evaluated || ended!=cudaSuccess || !captured) {
        if(captured)CUDA_CHECK(cudaGraphDestroy(captured));
        (void)cudaGetLastError();
        state.release_unused_opaque();state.fallback("capture_failed");return false;
    }
    size_t nodes=0;
    size_t other_nodes=0;
    for(const auto &other:state.entries)if(&other!=&entry)other_nodes+=other.captured_nodes;
    const auto node_query=cudaGraphGetNodes(captured,nullptr,&nodes);
    if(node_query==cudaSuccess) {state.stats.hip_nodes_last=nodes;state.stats.hip_nodes_max=std::max(state.stats.hip_nodes_max.load(),uint64_t(nodes));}
    if(node_query!=cudaSuccess || !ggml_cuda_eager_captured_nodes_fit(nodes,other_nodes)) {
        CUDA_CHECK(cudaGraphDestroy(captured));state.release_unused_opaque();state.fallback("captured_node_limit");return false;
    }
    cudaGraphExec_t exec=nullptr;
    if(cudaGraphInstantiate(&exec,captured,nullptr,nullptr,0)!=cudaSuccess) {
        if(exec)CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(captured));state.release_unused_opaque();state.fallback("instantiate_failed");return false;
    }
    entry.graph=captured;entry.exec=exec;entry.captured_nodes=nodes;state.refresh_sizes();
    ++state.stats.captures;
    CUDA_CHECK(cudaGraphLaunch(exec,ctx.stream()));
    return true;
}
#endif

bool ggml_backend_cuda_eager_replay_begin(ggml_backend_t backend,ggml_cgraph *graph,
                                         std::shared_ptr<const void> resident_lease) {
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    const char *env=std::getenv("GGML_CUDA_EAGER_REPLAY");
    if(!env || std::strcmp(env,"1")!=0 || !backend || !graph || !ggml_backend_is_cuda(backend))return false;
    auto *ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    try {
        auto provider=ggml_cuda_workspace_devices[ctx->device].provider_snapshot();
        if(!provider)return false;
        if(!std::atomic_load(&ctx->eager_replay)) {
            auto state=std::allocate_shared<ggml_cuda_eager_replay_state>(
                ggml_cuda_workspace_allocator<ggml_cuda_eager_replay_state>(&ggml_cuda_workspace_devices[ctx->device]),
                ctx->device,provider);
            std::atomic_store(&ctx->eager_replay,std::move(state));
        }
        auto &state=*ctx->eager_replay;
        if(state.provider!=provider && !state.armed_graph) {
            state.clear(ggml_cuda_eager_replay_state::Eviction::provider);
            for(auto &entry:state.entries)entry.rebind(provider->eager_replay_signature_resource());
            state.provider=std::move(provider);state.stats.last_eviction="provider_changed";
        }
        if(!state.provider->eager_replay_signature_resource()) {state.fallback("signature_arena_admission");return false;}
        if(state.armed_graph || state.in_compute) {state.fallback("nested_scope");return false;}
        if(!resident_lease) {state.fallback("missing_resident_lease");return false;}
        const char *capture=std::getenv("LUCE_DS41_INDEXER_CAPTURE_DIR");
        if((capture && *capture) || ggml_cuda_ds41_dense_capture_enabled() || ggml_cuda_trace.installed.load(std::memory_order_acquire)) {
            // Host arm files/readback and per-node observer callbacks must run
            // on every eager dispatch; executable replay cannot reproduce them.
            state.fallback("host_diagnostic_capture");return false;
        }
#ifdef GGML_CUDA_DEBUG
        state.fallback("debug_dispatch_observer");return false;
#endif
        const char *arena=std::getenv("GGML_CUDA_EAGER_POOL_ARENA");
        auto *base=ctx->pools[ctx->device][0].get();
        auto *pool=base && base->is_legacy()?static_cast<ggml_cuda_pool_leg *>(base):nullptr;
        if(!arena || std::strcmp(arena,"1")!=0 || !pool || !pool->eager_budget) {
            state.fallback("missing_admitted_pool");return false;
        }
        if(ctx->curr_stream_no!=0 || !ctx->stream_context().concurrent_events.empty()) {
            state.fallback("not_single_stream");return false;
        }
        state.armed_graph=graph;state.resident_lease=std::move(resident_lease);
        return true;
    } catch(...) {return false;}
#else
    GGML_UNUSED(backend);GGML_UNUSED(graph);GGML_UNUSED(resident_lease);return false;
#endif
}
void ggml_backend_cuda_eager_replay_end(ggml_backend_t backend) {
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    if(!backend || !ggml_backend_is_cuda(backend))return;
    auto *ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    if(ctx->eager_replay) {
        ctx->eager_replay->armed_graph=nullptr;
        ctx->eager_replay->resident_lease.reset();
    }
#else
    GGML_UNUSED(backend);
#endif
}
bool ggml_backend_cuda_eager_replay_get_stats(ggml_backend_t backend,ggml_cuda_eager_replay_stats *stats) {
    if(!backend || !stats || !ggml_backend_is_cuda(backend))return false;
    *stats={};
#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    auto *ctx=static_cast<ggml_backend_cuda_context *>(backend->context);
    if(auto state=std::atomic_load(&ctx->eager_replay))*stats=state->stats.snapshot();
#endif
    return true;
}

static enum ggml_status ggml_backend_cuda_graph_compute(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

#if defined(GGML_USE_HIP)
    // This is the consumer boundary for copies accumulated while the generic
    // scheduler prepared this split.  Publishing here preserves the existing
    // copy-before-compute dependency with a single event for the whole batch.
    ggml_cuda_flush_peer_copy_batch("graph-compute");
#endif
    ggml_cuda_set_device(cuda_ctx->device);

#if defined(GGML_USE_HIP)
    // Drop last graph's mmb activation cache: keyed by raw data pointers the pool recycles.
    // Empty containers are left alone: graphs without the qwen4exp profile never fill them,
    // and another backend may be computing on another thread.
    ggml_cuda_mmb_begin_graph();
    if (!g_hc_marked_xn.empty()) g_hc_marked_xn.clear();
    if (!g_hc_q8_xn.empty()) g_hc_q8_xn.clear();

    // xn is a view of HC_COMBINE_NORM, so reads() keys on (view_src, view_offs); a plain pointer test misses consumers.
    if (ggml_cuda_qwen4exp_enabled() && GGML_CUDA_CC_IS_RDNA3_5(ggml_cuda_info().devices[cuda_ctx->device].cc)) {
        auto reads = [](const ggml_tensor * t, const ggml_tensor * x) {
            const ggml_tensor * xr = x->view_src ? x->view_src : x;
            for (int s = 0; s < GGML_MAX_SRC && t->src[s]; ++s) {
                const ggml_tensor * src = t->src[s];
                if (src == x) return true;
                const ggml_tensor * sr = src->view_src ? src->view_src : src;
                if (sr == xr && src->view_offs == x->view_offs) return true;
            }
            return false;
        };
        auto same_channel = [](const ggml_tensor * a, const ggml_tensor * b) {
            const ggml_tensor * ar = a->view_src ? a->view_src : a;
            const ggml_tensor * br = b->view_src ? b->view_src : b;
            return ar == br && a->view_offs == b->view_offs;
        };
        // The xn*gate MUL is fused by hc_gate_mix, which reads xn through the bf16 cache.
        auto is_hc_mix_mul = [&](int n, const ggml_tensor * xn) {
            for (int s = n - 1; s >= 0 && s >= n - 24; --s) {
                ggml_cuda_hc_mix_args ma;
                const int cnt = ggml_cuda_hc_mix_closed(cgraph, s, ma);
                if (cnt <= 0 || s + cnt - 1 < n || !ma.xn) continue;
                if (same_channel(ma.xn, xn)) return true;
            }
            return false;
        };
        // The xn, gate-mix and routed GLU marks assume the fused kernels consume or produce those tensors; with fusion
        // disabled the unfused ops would read or write them and compute_forward aborts, so skip those marks.
        static const bool fusion_off = getenv("GGML_CUDA_DISABLE_FUSION") != nullptr;
        for (int i = 0; i < cgraph->n_nodes && !fusion_off; ++i) {
            const ggml_tensor * op = cgraph->nodes[i];
            if (op->op != GGML_OP_HC_COMBINE_NORM) continue;
            const size_t xn_off = (size_t) op->ne[0] * op->ne[1] * op->ne[2] * sizeof(float);
            const ggml_tensor * xn = nullptr;
            for (int k = 0; k < cgraph->n_nodes; ++k) {
                const ggml_tensor * v = cgraph->nodes[k];
                if (v->view_src == op && v->view_offs == xn_off) { xn = v; break; }
            }
            if (!xn || ggml_nrows(xn) < 512) continue;
            bool ok = true, q8 = false; int nread = 0;
            for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                const ggml_tensor * t = cgraph->nodes[n];
                if (!reads(t, xn)) continue;
                ++nread;
                if (t->op == GGML_OP_MUL_MAT &&
                    (ggml_cuda_mmb_supported_mm(t->src[0], t->src[1], t) ||
                     ggml_cuda_mmb_cublas_shape_ok(t->src[0]))) {
                    q8 = q8 || (t->src[0]->type == GGML_TYPE_Q8_0 && t->src[0]->ne[0] % 128 == 0 && t->src[0]->ne[1] >= 32);
                    continue;
                }
                if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE) continue;
                if (t->op == GGML_OP_MUL && is_hc_mix_mul(n, xn)) continue;
                ok = false;   // default deny: any unrecognised consumer blocks the mark
            }
            if (ok && nread > 0) { ggml_cuda_mmb_mark_bf16_only(xn); g_hc_marked_xn[op] = xn; if (q8) g_hc_q8_xn.insert(op); }
        }

        // Only the gate-mix path with a quantized w_up writes bf16 in place; the reduce fallback writes f32.
        for (int i = 0; i < cgraph->n_nodes && !fusion_off; ++i) {
            ggml_cuda_hc_mix_args ma;
            const int cnt = ggml_cuda_hc_mix_closed(cgraph, i, ma);
            if (cnt <= 0 || !ma.dst || i < 1 || ggml_nrows(ma.dst) < 512) continue;
            const ggml_tensor * wup = cgraph->nodes[i - 1];
            if (wup->op != GGML_OP_MUL_MAT || ma.gate != wup ||
                ma.hc != 4 ||
                !ggml_is_quantized(wup->src[0]->type) || wup->src[1]->type != GGML_TYPE_F32) continue;
            bool ok = true; int nread = 0;
            for (int n = i + cnt; n < cgraph->n_nodes && ok; ++n) {
                const ggml_tensor * t = cgraph->nodes[n];
                if (!reads(t, ma.dst)) continue;
                ++nread;
                if (t->op == GGML_OP_MUL_MAT &&
                    (ggml_cuda_mmb_supported_mm(t->src[0], t->src[1], t) ||
                     ggml_cuda_mmb_cublas_shape_ok(t->src[0]))) continue;
                if (t->op == GGML_OP_MUL_MAT_ID &&
                    ggml_cuda_mmb_supported_mmid(t->src[0], t->src[1], t->src[2], t)) continue;
                if (t->op == GGML_OP_VIEW || t->op == GGML_OP_RESHAPE ||
                    t->op == GGML_OP_PERMUTE || t->op == GGML_OP_CONT) continue;
                ok = false;
            }
            if (ok && nread > 0) ggml_cuda_mmb_mark_bf16_only(ma.dst);
        }

        // The fused routed GLU (gate MMID, up MMID, SWIGLU) writes bf16 in place when every consumer is an MMB
        // MUL_MAT_ID, so its F32 form is never stored. Mirror the fusion's own conditions exactly: a marked GLU that ran
        // unfused would leave F32 where the consumer reads bf16 (compute_forward aborts on that).
        for (int i = 2; i < cgraph->n_nodes && !fusion_off; ++i) {
            ggml_tensor * glu = cgraph->nodes[i];
            if (glu->op != GGML_OP_GLU || (glu->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
            const ggml_tensor * g = glu->src[0], * u = glu->src[1];
            if (!g || !u || g->op != GGML_OP_MUL_MAT_ID || u->op != GGML_OP_MUL_MAT_ID) continue;
            const bool adjacent = (cgraph->nodes[i - 2] == g && cgraph->nodes[i - 1] == u) ||
                                  (cgraph->nodes[i - 2] == u && cgraph->nodes[i - 1] == g);
            if (!adjacent || !ggml_cuda_can_fuse(cgraph, i - 2, { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU }, {}) ||
                !ggml_cuda_mmb_supported_glu(g->src[0], u->src[0], u->src[1], u->src[2], glu)) continue;
            bool ok = true; int nread = 0;
            for (int n = i + 1; n < cgraph->n_nodes && ok; ++n) {
                const ggml_tensor * t = cgraph->nodes[n];
                if (!reads(t, glu)) continue;
                ++nread;
                ok = t->op == GGML_OP_MUL_MAT_ID && t->src[1] == glu &&
                     ggml_cuda_mmb_supported_mmid(t->src[0], t->src[1], t->src[2], t);
            }
            if (ok && nread > 0) ggml_cuda_mmb_mark_bf16_only(glu);
        }

        // The routed down rows feeding a MoE-mode HC combine (the qwen4exp MoE fold, F16 prefill) are written as F16
        // in place and read by that combine only (covered by the long-prompt quality gate).
        for (int i = 0; i < cgraph->n_nodes; ++i) {
            const ggml_tensor * cn = cgraph->nodes[i];
            if (cn->op != GGML_OP_HC_COMBINE_NORM || ggml_get_op_params_i32(cn, 5) != 1) continue;
            ggml_tensor * down = cn->src[2];
            if (!down || down->op != GGML_OP_MUL_MAT_ID || (down->flags & GGML_TENSOR_FLAG_OUTPUT) ||
                !ggml_cuda_mmb_supported_mmid(down->src[0], down->src[1], down->src[2], down)) continue;
            int nread = 0;
            for (int n = 0; n < cgraph->n_nodes; ++n) if (reads(cgraph->nodes[n], down)) ++nread;
            if (nread == 1) ggml_cuda_mmb_mark_f16_only(down);
        }
    }
#endif // defined(GGML_USE_HIP)

    // LIFO-free last evaluation's memoized q8_1 activations.
    while (!cuda_ctx->luce_q8_memo.empty()) {
        cuda_ctx->luce_q8_memo.pop_back();
    }

#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    // Graph-local memo owners must retire before leaving their allocation
    // envelope, including exception unwind. Physical storage stays cached.
    struct arena_scope_guard {
        ggml_backend_cuda_context *ctx=nullptr;
        ggml_cuda_pool *pool=nullptr;
        ~arena_scope_guard() {
            if(!pool)return;
            while(!ctx->luce_q8_memo.empty())ctx->luce_q8_memo.pop_back();
            ggml_cuda_pool_end_eager_graph(*pool);
        }
    } arena_scope;
    const char * arena_env=std::getenv("GGML_CUDA_EAGER_POOL_ARENA");
    const bool arena_requested=arena_env && std::strcmp(arena_env,"1")==0;
    auto *eager_pool=cuda_ctx->pools[cuda_ctx->device][0].get();
    if(arena_requested || (eager_pool && ggml_cuda_pool_eager_arena_active(*eager_pool))) {
        if(!eager_pool)eager_pool=&cuda_ctx->pool();
        ggml_cuda_graph_pool_estimate bound{};
        bool qualified=arena_requested && cuda_ctx->curr_stream_no==0 &&
            cuda_ctx->stream_context().concurrent_events.empty() &&
            ggml_backend_cuda_size_graph_pool(ggml_backend_get_default_buffer_type(backend),cgraph,&bound);
        ggml_cuda_pool_begin_eager_graph(*eager_pool,bound.transient_charge,bound.retained_charge,qualified);
        if(qualified && ggml_cuda_pool_eager_arena_active(*eager_pool)) {
            arena_scope.ctx=cuda_ctx;arena_scope.pool=eager_pool;
            static_cast<ggml_cuda_pool_leg *>(eager_pool)->arena_graph=cgraph;
        }
    }
#endif

#if defined(GGML_USE_HIP)
    // Pre-dequantize eligible dense weights into a bf16 shadow (outside stream capture); qwen4exp graphs only.
    for (int i = 0; ggml_cuda_qwen4exp_enabled() && i < cgraph->n_nodes; ++i) {
        const ggml_tensor * node = cgraph->nodes[i];
        if (node->op != GGML_OP_MUL_MAT) {
            continue;
        }
        const ggml_type wt = node->src[0]->type;
        if (wt != GGML_TYPE_Q6_K && wt != GGML_TYPE_IQ4_NL && wt != GGML_TYPE_Q5_K) {
            continue;
        }
        if ((wt == GGML_TYPE_IQ4_NL || wt == GGML_TYPE_Q5_K) && !ggml_cuda_mmb_cublas_shape_ok(node->src[0])) {
            continue;
        }
        if (ggml_cuda_mmb_supported_mm(node->src[0], node->src[1], node)) {
            ggml_cuda_mmb_shadow_prepare(*cuda_ctx, node->src[0]);
        }
    }
#endif // defined(GGML_USE_HIP)

    bool use_cuda_graph             = false;
    bool cuda_graph_update_required = false;
    const void * graph_key = nullptr;

#ifdef USE_CUDA_GRAPH
    graph_key = ggml_cuda_graph_get_key(cgraph);

    ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);

    ggml_cuda_graph * graph = cuda_ctx->cuda_graph(graph_key);
    // The key is the first node's address, and a rebuilt graph (a new
    // scheduler uid) can land in the same metadata arena: that is a new graph
    // at an old key, not a graph whose properties keep flipping, so its churn
    // history (and an eager verdict from it) does not carry over.
    const bool new_generation = cgraph->uid != 0 && graph->uid != 0 && cgraph->uid != graph->uid;
    if (new_generation && graph->disable_due_to_churn) {
        graph->disable_due_to_churn = false;
        graph->churn = 0;
        graph->replay_streak = 0;
        graph->warmup_complete = false;
    }
    if (!cuda_ctx->expert_demand && !ggml_cuda_graphs_disabled_override &&
        !ggml_cuda_graphs_disabled_for_device(cuda_ctx->device) &&
        graph->is_enabled()) {
        static const bool log_graph_warmup =
            getenv("GGML_CUDA_GRAPH_WARMUP_LOG") != nullptr;
        const bool graph_compatible = ggml_cuda_graph_check_compability(cgraph);
        if (graph_compatible) {
            // A metadata arena can be rebuilt at the same address, producing
            // the same pointer-derived graph key for a different graph. The
            // scheduler assigns every split a new uid when that happens. A
            // forced property-scan bypass is therefore valid only for the
            // exact generation that populated this cache entry.
            // A non-zero graph uid is required to bypass property inspection.
            // Direct graphs with uid=0 retain ordinary property inspection.
            const bool same_graph_generation = cgraph->uid != 0 &&
                                               cgraph->uid == graph->uid;
            const bool can_skip_props_check = ggml_cuda_skip_props_check
                                           && graph->warmup_complete
                                           && graph->instance != nullptr
                                           && same_graph_generation;
            const bool properties_changed = can_skip_props_check
                                          ? false
                                          : ggml_cuda_graph_update_required(cuda_ctx, cgraph);

            if (!graph->warmup_complete) {
                // Warmup: need at least 2 calls with no property change on the 2nd call
                if (!properties_changed) {
                    graph->warmup_complete = true;
                    if (log_graph_warmup) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup complete\n", __func__);
                    }
                    use_cuda_graph = true;
                    cuda_graph_update_required = true;
                }
                // else: properties changed or first call - execute directly (use_cuda_graph stays false)
            } else {
                // Post-warmup: normal CUDA graph operation
                if (properties_changed) {
                    // Properties changed - reset warmup, execute directly until stable again
                    graph->warmup_complete = false;
                    graph->replay_streak = 0;
                    if (!new_generation && ++graph->churn >= ggml_cuda_graph::kMaxChurn) {
                        graph->disable_due_to_churn = true;
                        // This key evaluates eagerly from now on: release the
                        // executable and captured graph it would otherwise
                        // keep resident (its lookups keep it out of the LRU).
                        if (graph->instance != nullptr || graph->graph != nullptr) {
                            CUDA_CHECK(cudaStreamSynchronize(cuda_ctx->stream()));
                        }
                        if (graph->instance != nullptr) {
                            CUDA_CHECK(cudaGraphExecDestroy(graph->instance));
                            graph->instance = nullptr;
                        }
                        if (graph->graph != nullptr) {
                            CUDA_CHECK(cudaGraphDestroy(graph->graph));
                            graph->graph = nullptr;
                        }
                        graph->nodes.clear();
                        graph->nodes.shrink_to_fit();
                        graph->node_props.clear();
                        graph->node_props.shrink_to_fit();
                        if (log_graph_warmup) {
                            GGML_LOG_DEBUG("%s: CUDA graph disabled for key %p after %d warmup resets\n",
                                           __func__, graph_key, graph->churn);
                        }
                    }
                    if (log_graph_warmup) {
                        GGML_LOG_DEBUG("%s: CUDA graph warmup reset\n", __func__);
                    }
                } else {
                    use_cuda_graph = true;
                    cuda_graph_update_required = graph->instance == nullptr;
                    if (!cuda_graph_update_required &&
                        ++graph->replay_streak >= ggml_cuda_graph::kStableReplays) {
                        graph->churn = 0;
                    }
                }
            }
        }
    }
#endif // USE_CUDA_GRAPH

#ifdef USE_CUDA_GRAPH
    {
        static const bool luce_graph_stats = getenv("GGML_CUDA_GRAPH_STATS") != nullptr;
        if (luce_graph_stats && graph_key) {
            ggml_cuda_graph * g = cuda_ctx->cuda_graph(graph_key);
            g->stat_total++;
            if (use_cuda_graph && !cuda_graph_update_required) g->stat_replay++;
            else if (use_cuda_graph) g->stat_capture++;
            else g->stat_eager++;
            static const int stats_every = [](){
                const char * e = getenv("GGML_CUDA_GRAPH_STATS_EVERY");
                const int v = e ? atoi(e) : 200;
                return v > 0 ? v : 200;  // guard % 0 on malformed input
            }();
            if (g->stat_total % stats_every == 0) {
                GGML_LOG_INFO("[cuda-graph-stats] key=%p n_nodes=%d total=%llu replay=%llu capture=%llu eager=%llu enabled=%d\n",
                    graph_key, cgraph->n_nodes,
                    (unsigned long long)g->stat_total, (unsigned long long)g->stat_replay,
                    (unsigned long long)g->stat_capture, (unsigned long long)g->stat_eager,
                    (int)g->is_enabled());
            }
        }
    }
#endif // USE_CUDA_GRAPH

    if (use_cuda_graph && cuda_graph_update_required) {
        // Start CUDA graph capture
        {
            std::lock_guard<std::mutex> lock(ggml_cuda_lock);
            ggml_cuda_lock_counter.fetch_add(1, std::memory_order_relaxed);
        }

        CUDA_CHECK(cudaStreamBeginCapture(cuda_ctx->stream(), cudaStreamCaptureModeRelaxed));
    }

#if defined(GGML_USE_HIP) && !defined(USE_CUDA_GRAPH)
    if(!ggml_cuda_eager_replay_evaluate(*cuda_ctx,*cgraph))
#endif
    ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);

    return GGML_STATUS_SUCCESS;
}

static void ggml_backend_cuda_event_record(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    CUDA_CHECK(cudaEventRecord(
        (cudaEvent_t) event->context, cuda_ctx->stream()));
}

static void ggml_backend_cuda_event_wait(ggml_backend_t backend, ggml_backend_event_t event) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *)backend->context;

    if (ggml_backend_is_cuda(backend)) {
        CUDA_CHECK(cudaStreamWaitEvent(
            cuda_ctx->stream(), (cudaEvent_t) event->context, 0));
    } else {
#if 0
        // untested
        auto wait_fn = [](void * user_data) {
            ggml_backend_event_t event = (ggml_backend_event_t)user_data;
            ggml_backend_event_synchronize(event);
        };

        CUDA_CHECK(cudaLaunchHostFunc(cuda_ctx->stream(), wait_fn, event));
#endif
        GGML_ABORT("fatal error");
    }
}

static void ggml_backend_cuda_graph_optimize(ggml_backend_t backend, ggml_cgraph * cgraph) {
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;

#ifdef USE_CUDA_GRAPH
    const void * graph_key = ggml_cuda_graph_get_key(cgraph);
    const bool use_cuda_graph = ggml_cuda_graph_set_enabled(cuda_ctx, graph_key);
#else
    const bool use_cuda_graph = false;
    GGML_UNUSED(cuda_ctx);
    GGML_UNUSED(cgraph);
#endif

    static bool enable_graph_optimization = [] {
        const char * env     = getenv("GGML_CUDA_GRAPH_OPT");
        return env != nullptr && atoi(env) == 1;
    }();

    if (!enable_graph_optimization) {
        return;
    }

    ggml_cuda_stream_context & stream_context = cuda_ctx->stream_context();
    stream_context.reset();

    if (!use_cuda_graph || ggml_backend_cuda_get_device_count() != 1) {
        return;
    }

    // number of out-degrees for a particular node
    std::unordered_map<const ggml_tensor *, int> fan_out;
    // reverse mapping of node to index in the cgraph
    std::unordered_map<const ggml_tensor *, int> node_indices;

    const auto & is_noop = [](const ggml_tensor * node) -> bool {
        return ggml_is_empty(node) || node->op == GGML_OP_NONE || node->op == GGML_OP_RESHAPE ||
               node->op == GGML_OP_TRANSPOSE || node->op == GGML_OP_VIEW || node->op == GGML_OP_PERMUTE;
    };

    const auto & depends_on = [](const ggml_tensor * dst, const ggml_tensor * src) -> bool {
        for (uint32_t s = 0; s < GGML_MAX_SRC; ++s) {
            if (dst->src[s] == src) {
                return true;
            }
        }
        // implicit dependency if they view the same tensor
        const ggml_tensor * dst2 = dst->view_src ? dst->view_src : dst;
        const ggml_tensor * src2 = src->view_src ? src->view_src : src;
        if (dst2 == src2) {
            return true;
        }
        return false;
    };

    for (int node_idx = 0; node_idx < cgraph->n_nodes; node_idx++) {
        const ggml_tensor * node = cgraph->nodes[node_idx];
        node_indices[node]       = node_idx;

        if (is_noop(node)) {
            continue;
        }
        for (int src_idx = 0; src_idx < GGML_MAX_SRC; ++src_idx) {
            const ggml_tensor * src = cgraph->nodes[node_idx]->src[src_idx];
            //TODO: check why nrows > 1 fails
            if (node && !is_noop(node) && ggml_nrows(node) <= 1) {
                fan_out[src] += 1;
            }
        }
    }

    // Target Q, K, V for concurrency
    // this is a more general way to find nodes which can be candidates for concurrency (although it has not been tested for anything else):
    // 1. find fan-out (fork) nodes where the same input is used at least N times (in QKV, it would be "attn-norm")
    // 2. find the join node, where 2 or more of the outputs are required (in QKV, this would "KQ" or "flash-attn")
    // 3. account for all branches from the fork to the join
    // 4. To extend lifetimes of the tensors, we interleave the branches (see below for more details)
    // 5. save the original cgraph and restore it in graph_compute, to enable fusion within streams
    // See discussion: https://github.com/ggml-org/llama.cpp/pull/16991#issuecomment-3522620030

    const int min_fan_out = 3;
    const int max_fan_out = 3;

    // store {fork_idx, join_idx}
    std::vector<std::pair<int, int>> concurrent_node_ranges;

    for (const auto & [root_node, count] : fan_out) {
        if (count >= min_fan_out && count <= max_fan_out) {
            const int root_node_idx = node_indices[root_node];

            // only optimize for attn_norm
            // TODO: make this more generic
            if (!strstr(root_node->name, "attn_norm")) {
                continue;
            }

            bool is_part_of_event = false;
            for (const auto & [start, end] : concurrent_node_ranges) {
                if (root_node_idx >= start && root_node_idx <= end) {
                    is_part_of_event = true;
                }
            }

            if (is_part_of_event) {
                continue;
            }

            std::vector<std::vector<const ggml_tensor *>> nodes_per_branch;
            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * node = cgraph->nodes[i];
                if (!is_noop(node) && depends_on(node, root_node)) {
                    nodes_per_branch.push_back({ node });
                }
            }

            GGML_ASSERT(nodes_per_branch.size() == (size_t) count);

            //find the join point
            const ggml_tensor * join_node = nullptr;

            const auto & belongs_to_branch = [&](const ggml_tensor *                      node,
                                                 const std::vector<const ggml_tensor *> & branch) -> bool {
                for (const ggml_tensor * n : branch) {
                    if (depends_on(node, n)) {
                        return true;
                    }
                }
                return false;
            };

            for (int i = root_node_idx + 1; i < cgraph->n_nodes; ++i) {
                const ggml_tensor * curr_node = cgraph->nodes[i];

                int num_joins = 0;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    if (belongs_to_branch(curr_node, nodes_per_branch[branch_idx])) {
                        num_joins++;
                    }
                }

                if (num_joins >= 2) {
                    join_node = curr_node;
                    break;
                }

                bool found_branch = false;
                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    std::vector<const ggml_tensor *> & branch_vec = nodes_per_branch[branch_idx];
                    if (belongs_to_branch(curr_node, branch_vec)) {
                        //continue accumulating
                        if (std::find(branch_vec.begin(), branch_vec.end(), curr_node) == branch_vec.end()) {
                            branch_vec.push_back(curr_node);
                        }
                        found_branch = true;
                    }
                }

                if (!found_branch && is_noop(curr_node)) {
                    // we can put it in any branch because it will be ignored
                    nodes_per_branch[0].push_back({ curr_node });
                }
            }

            if (join_node) {
                //Create ggml_cuda_concurrent_event
                ggml_cuda_concurrent_event concurrent_event(nodes_per_branch.size());
                concurrent_event.join_node = join_node;

                for (size_t branch_idx = 0; branch_idx < nodes_per_branch.size(); branch_idx++) {
                    for (const ggml_tensor * n : nodes_per_branch[branch_idx]) {
                        concurrent_event.stream_mapping[n] = branch_idx + 1;
                    }
                }

                int fork_node_idx = node_indices[root_node];
                int join_node_idx = node_indices[join_node];

                int       current_branch_idx = 0;
                int       current_node_idx   = fork_node_idx + 1;
                const int n_branches         = nodes_per_branch.size();

                int total_branch_nodes = 0;
                for (std::vector<const ggml_tensor *> branch_nodes : nodes_per_branch) {
                    total_branch_nodes += branch_nodes.size();
                }

                // there are other nodes in the middle which are unaccounted for
                // usually (cpy) nodes, then ignore this fork
                if (join_node_idx - fork_node_idx - 1 != total_branch_nodes) {
                    GGML_LOG_DEBUG(
                        "Skipping %s because the number of nodes in the middle is not equal to the total number of "
                        "branch nodes %d != %d\n",
                        root_node->name, join_node_idx - fork_node_idx - 1, total_branch_nodes);
                    continue;
                }

                // Save the original order of nodes in this region before interleaving
                // This is used later to restore grouping for fusion within streams
                concurrent_event.original_order.reserve(total_branch_nodes);
                for (int i = fork_node_idx + 1; i < join_node_idx; ++i) {
                    concurrent_event.original_order.push_back(cgraph->nodes[i]);
                }

                std::unordered_map<const ggml_tensor *, ggml_cuda_concurrent_event> & concurrent_events = cuda_ctx->stream_context().concurrent_events;
                GGML_ASSERT(concurrent_events.find(root_node) == concurrent_events.end());
                concurrent_events.emplace(root_node, std::move(concurrent_event));
                GGML_LOG_DEBUG("Adding stream at node %s %p\n", root_node->name, root_node);
                concurrent_node_ranges.emplace_back(fork_node_idx, join_node_idx);

                // interleave tensors to extend lifetimes so that ggml graph doesn't recycle them
                // example transformation:
                // [attn-norm, QMul, QNorm, QRope, KMul, KNorm, KRope, VMul, attn] ->
                // [attn-norm, QMul, KMul, VMul, QNorm, VNorm, QRope, KRope, attn]
                while (current_node_idx < join_node_idx) {
                    std::vector<const ggml_tensor *> & branch_nodes = nodes_per_branch[current_branch_idx];

                    bool has_node = false;
                    for (std::vector<const ggml_tensor *> branch_node : nodes_per_branch) {
                        has_node |= branch_node.size() > 0;
                    }

                    GGML_ASSERT(has_node);

                    if (branch_nodes.empty()) {
                        current_branch_idx = (current_branch_idx + 1) % n_branches;
                        continue;
                    }

                    cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                    current_node_idx++;
                    branch_nodes.erase(branch_nodes.begin());

                    // append all empty nodes
                    while (!branch_nodes.empty() && is_noop(branch_nodes.front())) {
                        cgraph->nodes[current_node_idx] = const_cast<ggml_tensor *>(branch_nodes.front());
                        current_node_idx++;
                        branch_nodes.erase(branch_nodes.begin());
                    }

                    current_branch_idx = (current_branch_idx + 1) % n_branches;
                }
            }
        }
    }
}

static const ggml_backend_i ggml_backend_cuda_interface = {
    /* .get_name                = */ ggml_backend_cuda_get_name,
    /* .free                    = */ ggml_backend_cuda_free,
    /* .set_tensor_async        = */ ggml_backend_cuda_set_tensor_async,
    /* .get_tensor_async        = */ ggml_backend_cuda_get_tensor_async,
    /* .get_tensor_2d_async     = */ ggml_backend_cuda_set_tensor_2d_async,
    /* .set_tensor_2d_async     = */ ggml_backend_cuda_get_tensor_2d_async,
    /* .cpy_tensor_async        = */ ggml_backend_cuda_cpy_tensor_async,
    /* .synchronize             = */ ggml_backend_cuda_synchronize,
    /* .graph_plan_create       = */ NULL,
    /* .graph_plan_free         = */ NULL,
    /* .graph_plan_update       = */ NULL,
    /* .graph_plan_compute      = */ NULL,
    /* .graph_compute           = */ ggml_backend_cuda_graph_compute,
    /* .event_record            = */ ggml_backend_cuda_event_record,
    /* .event_wait              = */ ggml_backend_cuda_event_wait,
    /* .graph_optimize          = */ ggml_backend_cuda_graph_optimize,
};

static ggml_guid_t ggml_backend_cuda_guid() {
#if defined(GGML_USE_HIP)
    // CUDA and HIP may coexist in one process as separate backend modules.
    // A distinct GUID prevents either implementation from casting the other
    // vendor's backend context and attempting an invalid peer copy.
    static ggml_guid guid = { 0x87, 0x4b, 0x09, 0xd6, 0x72, 0x3f, 0x4e, 0x91, 0xa4, 0x66, 0x2d, 0x6e, 0x0a, 0x7f, 0x31, 0xbc };
#else
    static ggml_guid guid = { 0x2c, 0xdd, 0xe8, 0x1c, 0x65, 0xb3, 0x65, 0x73, 0x6a, 0x12, 0x88, 0x61, 0x1c, 0xc9, 0xdc, 0x25 };
#endif
    return &guid;
}

bool ggml_backend_is_cuda(ggml_backend_t backend) {
    return backend != NULL && ggml_guid_matches(backend->guid, ggml_backend_cuda_guid());
}

bool ggml_backend_cuda_set_low_priority_stream(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return false;
    }
    ggml_backend_cuda_context * ctx =
        (ggml_backend_cuda_context *) backend->context;
    for (int device = 0; device < GGML_CUDA_MAX_DEVICES; ++device) {
        for (int stream = 0; stream < GGML_CUDA_MAX_STREAMS; ++stream) {
            if (ctx->streams[device][stream] != nullptr) {
                GGML_LOG_WARN(
                    "%s: backend stream already exists; priority unchanged\n",
                    __func__);
                return false;
            }
        }
    }

    ggml_cuda_set_device(ctx->device);
    int least_priority = 0;
    int greatest_priority = 0;
    const cudaError_t status = cudaDeviceGetStreamPriorityRange(
        &least_priority, &greatest_priority);
    if (status != cudaSuccess) {
        GGML_LOG_WARN("%s: priority query failed: %s\n", __func__,
                      cudaGetErrorString(status));
        return false;
    }
    ctx->low_priority_streams = true;
    ctx->stream_priority = least_priority;
    GGML_LOG_INFO(
        "%s: device=%d least=%d greatest=%d selected=%d\n",
        __func__, ctx->device, least_priority, greatest_priority,
        ctx->stream_priority);
    return least_priority != greatest_priority;
}

int ggml_backend_cuda_get_device_count() {
    return ggml_cuda_info().device_count;
}

void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size) {
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, device));
    snprintf(description, description_size, "%s", prop.name);
}

void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total) {
    ggml_cuda_set_device(device);

    CUDA_CHECK(cudaMemGetInfo(free, total));
}

bool ggml_backend_cuda_ds41_init_prefill_hc(ggml_backend_t backend,
        const ggml_tensor*input,ggml_tensor*output) {
    if(!backend||!ggml_backend_is_cuda(backend)||!input||!output||
       input->type!=GGML_TYPE_F32||output->type!=GGML_TYPE_F32||
       !ggml_is_contiguous(input)||!ggml_is_contiguous(output)||
       input->ne[0]!=5120||input->ne[1]!=1||input->ne[2]<6||input->ne[2]>8192||input->ne[3]!=1||
       output->ne[0]!=input->ne[0]||output->ne[1]!=4||output->ne[2]!=input->ne[2]||output->ne[3]!=1||
       !input->buffer||!output->buffer||!input->data||!output->data)return false;
    auto*ctx=static_cast<ggml_backend_cuda_context*>(backend->context);
    auto type=ggml_backend_cuda_buffer_type(ctx->device);
    if(ggml_backend_buffer_get_type(input->buffer)!=type||ggml_backend_buffer_get_type(output->buffer)!=type)return false;
    const uintptr_t source=reinterpret_cast<uintptr_t>(input->data),target=reinterpret_cast<uintptr_t>(output->data);
    const size_t source_bytes=ggml_nbytes(input),target_bytes=ggml_nbytes(output);
    const auto bounded=[](const ggml_tensor*t,size_t bytes){
        const uintptr_t base=reinterpret_cast<uintptr_t>(ggml_backend_buffer_get_base(t->buffer));
        const uintptr_t data=reinterpret_cast<uintptr_t>(t->data);
        const size_t capacity=ggml_backend_buffer_get_size(t->buffer);
        return base&&data>=base&&data-base<=capacity&&bytes<=capacity-(data-base)&&data%alignof(float)==0;
    };
    if(!bounded(input,source_bytes)||!bounded(output,target_bytes))return false;
    if(source>UINTPTR_MAX-source_bytes||target>UINTPTR_MAX-target_bytes||
       (source<target+target_bytes&&target<source+source_bytes))return false;
    ggml_cuda_set_device(ctx->device);
    ggml_tensor repeated=*output;repeated.op=GGML_OP_REPEAT;repeated.src[0]=const_cast<ggml_tensor*>(input);
    ggml_cuda_op_repeat(*ctx,&repeated); // Existing broadcast kernel, no graph/capture or temporary output.
    return cudaGetLastError()==cudaSuccess;
}

bool ggml_backend_cuda_ds41_commit_prefill(ggml_backend_t backend,void*committed,
        const void*tentative,size_t stride,int experts,int layers,uint64_t rows,
        const void*epochs,void*device_status,int*host_status){
#if defined(GGML_USE_HIP)
    if(!ggml_backend_is_cuda(backend))return false;
    auto*ctx=static_cast<ggml_backend_cuda_context*>(backend->context);
    ggml_cuda_set_device(ctx->device);
    return ggml_cuda_ds41_commit_prefill(*ctx,committed,tentative,stride,experts,layers,rows,epochs,device_status,host_status);
#else
    GGML_UNUSED(backend);GGML_UNUSED(committed);GGML_UNUSED(tentative);GGML_UNUSED(stride);
    GGML_UNUSED(experts);GGML_UNUSED(layers);GGML_UNUSED(rows);GGML_UNUSED(epochs);
    GGML_UNUSED(device_status);GGML_UNUSED(host_status);return false;
#endif
}

void * ggml_backend_cuda_get_stream(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return nullptr;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    return (void *) cuda_ctx->stream();
}

int ggml_backend_cuda_get_device_id(ggml_backend_t backend) {
    if (!ggml_backend_is_cuda(backend)) {
        return -1;
    }
    ggml_backend_cuda_context * cuda_ctx = (ggml_backend_cuda_context *) backend->context;
    return cuda_ctx->device;
}

bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return false;
    }

#if CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA) || defined(GGML_USE_HIP)
    cudaError_t err = cudaHostRegister(buffer, size, cudaHostRegisterPortable | cudaHostRegisterReadOnly);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();

        GGML_LOG_DEBUG("%s: failed to register %.2f MiB of pinned memory: %s\n", __func__,
                           size / 1024.0 / 1024.0, cudaGetErrorString(err));
        return false;
    }
    return true;
#else
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return false;
#endif // CUDART_VERSION >= 11010 || defined(GGML_USE_MUSA)
}

void ggml_backend_cuda_unregister_host_buffer(void * buffer) {
    if (getenv("GGML_CUDA_REGISTER_HOST") == nullptr) {
        return;
    }

    cudaError_t err = cudaHostUnregister(buffer);
    if (err != cudaSuccess) {
        // clear the error
        (void)cudaGetLastError();
    }
}


// backend device

struct ggml_backend_cuda_device_context {
    int device;
    std::string name;
    std::string description;
    std::string pci_bus_id;
    int op_offload_min_batch_size;
};

static const char * ggml_backend_cuda_device_get_name(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->name.c_str();
}

static const char * ggml_backend_cuda_device_get_description(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ctx->description.c_str();
}

#if defined(__linux__)
// Helper function to get available memory from /proc/meminfo for UMA systems
static bool ggml_backend_cuda_get_available_uma_memory(long * available_memory_kb, long * free_swap_kb) {
    FILE * meminfo_file = nullptr;
    // 2KB buffer for reading /proc/meminfo since it does not report size info, should be enough
    const size_t BUFFER_SIZE = 2048;
    auto file_buffer = std::make_unique<char[]>(BUFFER_SIZE);
    size_t bytes_read = 0;
    long huge_tlb_total_pages = -1;
    long huge_tlb_free_pages = -1;
    long huge_tlb_page_size = -1;

    if (available_memory_kb == nullptr || free_swap_kb == nullptr) {
        return false;
    }

    meminfo_file = fopen("/proc/meminfo", "r");
    if (meminfo_file == nullptr) {
        GGML_LOG_ERROR("%s: failed to open /proc/meminfo\n", __func__);
        return false;
    }

    // Read file into buffer
    bytes_read = fread(file_buffer.get(), 1, BUFFER_SIZE - 1, meminfo_file);
    fclose(meminfo_file);

    if (bytes_read == 0) {
        GGML_LOG_ERROR("%s: failed to read from /proc/meminfo\n", __func__);
        return false;
    }
    file_buffer[bytes_read] = '\0';

    *available_memory_kb = -1;
    *free_swap_kb = -1;

    // Parse the file buffer line by line
    char * line = file_buffer.get();
    char * line_next;
    while (line < file_buffer.get() + bytes_read) {
        // Find the end of the current line
        line_next = strchr(line, '\n');
        if (line_next != nullptr) {
            *line_next = '\0';
            line_next++;
        } else {
            line_next = file_buffer.get() + bytes_read;
        }

        long value;
        if (sscanf(line, "MemAvailable: %ld kB", &value) == 1) {
            *available_memory_kb = value;
        } else if (sscanf(line, "SwapFree: %ld kB", &value) == 1) {
            *free_swap_kb = value;
        } else if (sscanf(line, "HugePages_Total: %ld", &value) == 1) {
            huge_tlb_total_pages = value;
        } else if (sscanf(line, "HugePages_Free: %ld", &value) == 1) {
            huge_tlb_free_pages = value;
        } else if (sscanf(line, "Hugepagesize: %ld kB", &value) == 1) {
            huge_tlb_page_size = value;
        }

        line = line_next;
    }

    if (huge_tlb_total_pages != 0 && huge_tlb_total_pages != -1) {
        *available_memory_kb = huge_tlb_free_pages * huge_tlb_page_size;

        // Hugetlbfs pages are not swappable.
        *free_swap_kb = 0;
    }

    GGML_LOG_DEBUG("%s: final available_memory_kb: %ld\n", __func__, *available_memory_kb);
    return true;
}
#endif // defined(__linux__)

static void ggml_backend_cuda_device_get_memory(ggml_backend_dev_t dev, size_t * free, size_t * total) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    ggml_cuda_set_device(ctx->device);
    CUDA_CHECK(cudaMemGetInfo(free, total));

// ref: https://github.com/ggml-org/llama.cpp/pull/17368
#if defined(__linux__)
    // Check if this is a UMA (Unified Memory Architecture) system
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDeviceProperties(&prop, ctx->device));

    // Check if UMA is explicitly enabled via environment variable
    bool uma_env = getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY") != nullptr;
    bool is_uma = prop.integrated > 0 || uma_env;

    if (is_uma) {
        // For UMA systems (like DGX Spark), use system memory info
        long available_memory_kb = 0;
        long free_swap_kb = 0;

        if (ggml_backend_cuda_get_available_uma_memory(&available_memory_kb, &free_swap_kb) && available_memory_kb > 0) {
            *free = (size_t)available_memory_kb * 1024;
        } else {
            GGML_LOG_ERROR("%s: /proc/meminfo reading failed, using cudaMemGetInfo\n", __func__);
        }
    }
#endif // defined(__linux__)

}

static enum ggml_backend_dev_type ggml_backend_cuda_device_get_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return GGML_BACKEND_DEVICE_TYPE_GPU;
}

static void ggml_backend_cuda_device_get_props(ggml_backend_dev_t dev, ggml_backend_dev_props * props) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;

    props->name        = ggml_backend_cuda_device_get_name(dev);
    props->description = ggml_backend_cuda_device_get_description(dev);
    props->type        = ggml_backend_cuda_device_get_type(dev);
    props->device_id   = ctx->pci_bus_id.empty() ? nullptr : ctx->pci_bus_id.c_str();
    ggml_backend_cuda_device_get_memory(dev, &props->memory_free, &props->memory_total);

    bool host_buffer = getenv("GGML_CUDA_NO_PINNED") == nullptr;
#ifdef GGML_CUDA_NO_PEER_COPY
    bool events = false;
#else
    bool events = true;
#endif

    props->caps = {
        /* .async                 = */ true,
        /* .host_buffer           = */ host_buffer,
        /* .buffer_from_host_ptr  = */ false,
        /* .events                = */ events,
    };
}

static ggml_backend_t ggml_backend_cuda_device_init_backend(ggml_backend_dev_t dev, const char * params) {
    GGML_UNUSED(params);
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_init(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_buffer_type(ggml_backend_dev_t dev) {
    ggml_backend_cuda_device_context * ctx = (ggml_backend_cuda_device_context *)dev->context;
    return ggml_backend_cuda_buffer_type(ctx->device);
}

static ggml_backend_buffer_type_t ggml_backend_cuda_device_get_host_buffer_type(ggml_backend_dev_t dev) {
    GGML_UNUSED(dev);
    return ggml_backend_cuda_host_buffer_type();
}

// TODO: move these functions here
static bool ggml_backend_cuda_device_supports_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    // split buffers can only be used with GGML_OP_MUL_MAT
    if (op->op != GGML_OP_MUL_MAT) {
        for (int i = 0; i < GGML_MAX_SRC; i++) {
            if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda_split(op->src[i]->buffer->buft)) {
                return false;
            }
        }
    }

    // check if all the sources are allocated on this device
    for (int i = 0; i < GGML_MAX_SRC; i++) {
        if (op->src[i] && op->src[i]->buffer && ggml_backend_buft_is_cuda(op->src[i]->buffer->buft)) {
            ggml_backend_cuda_buffer_type_context * buft_ctx = (ggml_backend_cuda_buffer_type_context *)op->src[i]->buffer->buft->context;
            if (buft_ctx->device != dev_ctx->device) {
                return false;
            }
        }
    }

    switch (op->op) {
        case GGML_OP_UNARY:
            switch (ggml_get_unary_op(op)) {
                case GGML_UNARY_OP_ABS:
                case GGML_UNARY_OP_SGN:
                case GGML_UNARY_OP_NEG:
                case GGML_UNARY_OP_STEP:
                case GGML_UNARY_OP_GELU:
                case GGML_UNARY_OP_SILU:
                case GGML_UNARY_OP_RELU:
                case GGML_UNARY_OP_SIGMOID:
                case GGML_UNARY_OP_HARDSIGMOID:
                case GGML_UNARY_OP_HARDSWISH:
                case GGML_UNARY_OP_GELU_ERF:
                case GGML_UNARY_OP_GELU_QUICK:
                case GGML_UNARY_OP_TANH:
                case GGML_UNARY_OP_EXP:
                case GGML_UNARY_OP_EXPM1:
                case GGML_UNARY_OP_SOFTPLUS:
                case GGML_UNARY_OP_ELU:
                case GGML_UNARY_OP_XIELU:
                case GGML_UNARY_OP_FLOOR:
                case GGML_UNARY_OP_CEIL:
                case GGML_UNARY_OP_ROUND:
                case GGML_UNARY_OP_TRUNC:
                    // TODO: should become:
                    //return ggml_is_contiguous_rows(op->src[0]);
                    return ggml_is_contiguous(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_GLU:
            switch (ggml_get_glu_op(op)) {
                case GGML_GLU_OP_REGLU:
                case GGML_GLU_OP_GEGLU:
                case GGML_GLU_OP_SWIGLU:
                case GGML_GLU_OP_SWIGLU_OAI:
                case GGML_GLU_OP_SWIGLU_DS4:
                case GGML_GLU_OP_GEGLU_ERF:
                case GGML_GLU_OP_GEGLU_QUICK:
                    return ggml_is_contiguous_1(op->src[0]);
                default:
                    return false;
            }
            break;
        case GGML_OP_TURBO_WHT:
            // Only requires dim0 contiguous (nb[0] == sizeof(float));
            // the kernel handles strided dim1/dim2 via separate src/dst strides.
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type);
        case GGML_OP_MOE_FUSED:
            return true;
        case GGML_OP_DS4_HC:
            return true;
        case GGML_OP_DS4_INDEXER_QAT:
            return op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[0] == 128 &&
                   ggml_is_contiguous(op->src[0]);
        case GGML_OP_DS41_DSPARK_FP8_QAT:
            return op->src[0]->type==GGML_TYPE_F32 && op->src[0]->ne[0]%32==0 && ggml_is_contiguous(op->src[0]);
        case GGML_OP_DS41_INDEXER_PACK:
#if defined(GGML_USE_HIP)
            return op->src[0]->type==GGML_TYPE_F16 && op->src[0]->ne[0]==128 && ggml_is_contiguous(op->src[0]);
#else
            return false;
#endif
        case GGML_OP_DS41_INDEXER_TOPK:
#if defined(GGML_USE_HIP)
            return (op->src[0]->type==GGML_TYPE_F32 || op->src[0]->type==GGML_TYPE_F16) &&
                op->src[0]->ne[0]==128 && ggml_is_contiguous(op->src[0]) &&
                op->src[2]->type==GGML_TYPE_F16 && op->src[2]->ne[0]==128;
#else
            return false;
#endif
        case GGML_OP_DS41_VOCAB_PACK:
        case GGML_OP_DS41_VOCAB_TOP1:
#if defined(GGML_USE_HIP)
            return op->src[0]->type == GGML_TYPE_BF16 && op->src[0]->ne[0] == 5120 &&
                   ggml_is_contiguous(op->src[0]);
#else
            return false;
#endif
        case GGML_OP_DS4_INDEXER_SCORE:
            return (op->src[0]->type == GGML_TYPE_F32 ||
                    op->src[0]->type == GGML_TYPE_F16) &&
                   op->src[0]->ne[0] == 128 &&
                   op->src[0]->ne[3] == 1 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[1]->ne[2] == 1 &&
                   op->src[1]->ne[3] == 1 &&
                   op->src[2]->type == GGML_TYPE_F16 &&
                   op->src[2]->ne[0] == 128 &&
                   op->src[2]->ne[2] == 1 &&
                   op->src[2]->ne[3] == 1 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]) &&
                   ggml_is_contiguous(op->src[2]);
        case GGML_OP_QSA_DECODE_IDS:
            return op->src[0]->type == GGML_TYPE_I32 &&
                   op->src[0]->ne[0] >= 1 && op->src[0]->ne[0] <= 1024 &&
                   ggml_is_matrix(op->src[0]) && op->src[0]->nb[0] == sizeof(int32_t) &&
                   op->src[1]->type == GGML_TYPE_I32 && ggml_is_contiguous(op->src[1]);
        case GGML_OP_DS4_INDEXER_MASK:
            return op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_I32 &&
                   ggml_is_contiguous(op->src[0]) &&
                   ggml_is_contiguous(op->src[1]);
        case GGML_OP_DS41_PREFILL_CAPTURE:
#if defined(GGML_USE_HIP)
            return ggml_cuda_ds41_prefill_capture_supported(op);
#else
            return false;
#endif
        case GGML_OP_DS41_BULK_FFN:
#if defined(GGML_USE_HIP)
            return ggml_cuda_ds41_bulk_ffn_supported(op);
#else
            return false;
#endif
        case GGML_OP_DS41_ADAPTIVE_FFN:
#if defined(GGML_USE_HIP)
            return ggml_cuda_ds41_adaptive_ffn_supported(op);
#else
            return false;
#endif
        case GGML_OP_DS4_MOE_COMBINE:
            // CUDA/HIP allocations are aligned, but views can start between
            // float4 boundaries. GGML folds nested views into view_offs, which
            // is available even before the scheduler allocates their buffers.
            return op->src[0]->type == GGML_TYPE_F32 &&
                   op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[0]->ne[0] % 4 == 0 &&
                   op->src[0]->view_offs % sizeof(float4) == 0 &&
                   op->src[0]->nb[1] % sizeof(float4) == 0 &&
                   op->src[0]->nb[2] % sizeof(float4) == 0 &&
                   op->src[1]->nb[1] % sizeof(float) == 0 &&
                   op->nb[1] % sizeof(float4) == 0 &&
                   (op->src[2] == nullptr ||
                    (op->src[2]->type == GGML_TYPE_F32 &&
                     op->src[2]->view_offs % sizeof(float4) == 0 &&
                     op->src[2]->nb[1] % sizeof(float4) == 0));
#if defined(GGML_USE_HIP)
        case GGML_OP_GATED_RMS_NORM_F16:
            return op->src[0]->type == GGML_TYPE_F32 && (!op->src[1] || op->src[1]->type == GGML_TYPE_F32) &&
                   op->src[2]->type == GGML_TYPE_F32 && op->src[0]->ne[0] <= 256;
        case GGML_OP_HC_COMBINE_NORM:
            return op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
                   op->src[2]->type == GGML_TYPE_F32 && op->src[3]->type == GGML_TYPE_F32 &&
                   ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                   ggml_is_contiguous(op->src[2]) && ggml_is_contiguous(op->src[3]);
#else
        case GGML_OP_HC_COMBINE_NORM:
        case GGML_OP_GATED_RMS_NORM_F16:
            return false;
#endif
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_GROUPED_SRC:
        case GGML_OP_MUL_MAT_ID:
            {
                struct ggml_tensor * a = op->src[0];
                struct ggml_tensor * b = op->src[1];
#if defined(GGML_USE_HIP)
                if (op->op_params[GGML_DS41_MXFP8_HILO_PARAM])
                    return ggml_cuda_ds41_mxfp8_hilo_supported(op, dev_ctx->device);
#endif
                if (a->type == GGML_TYPE_MXFP8) {
                    return op->op == GGML_OP_MUL_MAT && (!a->buffer || !ggml_backend_buft_is_cuda_split(a->buffer->buft)) &&
                        b->type == GGML_TYPE_F32 && op->type == GGML_TYPE_F32 && a->ne[0] % QK_MXFP8 == 0 &&
                        ggml_is_contiguous(a);
                }
                if (ggml_mul_mat_is_grouped_src(op)) {
                    const ggml_tensor * physical = b->view_src;
                    const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                    const bool bad_padding_clear =
                        a->buffer &&
                        ggml_backend_buffer_get_usage(a->buffer) ==
                            GGML_BACKEND_BUFFER_USAGE_COMPUTE &&
                        ggml_nbytes(a) !=
                            ggml_backend_buffer_get_alloc_size(a->buffer, a) &&
                        a->view_src;
                    return op->op == GGML_OP_MUL_MAT_GROUPED_SRC &&
                           a->buffer &&
                           !ggml_backend_buft_is_cuda_split(a->buffer->buft) &&
                           ggml_is_quantized(a->type) &&
                           !bad_padding_clear &&
                           b->type == GGML_TYPE_F32 &&
                           op->type == GGML_TYPE_F32 &&
                           physical &&
                           physical->type == GGML_TYPE_F32 &&
                           physical->ne[0] % 4 == 0 &&
                           physical->ne[0] * physical->ne[2] == b->ne[0] &&
                           physical->ne[1] == b->ne[1] &&
                           physical->ne[2] ==
                               ggml_mul_mat_grouped_src_groups(op) &&
                           physical->ne[3] == 1 &&
                           b->ne[0] % (4 * QK8_1) == 0 &&
                           ggml_is_contiguous(physical) &&
                           ggml_cuda_should_use_mmq(
                               op, cc, b->ne[1], /*n_experts=*/0);
                }
                if (a->buffer && ggml_backend_buft_is_cuda_split(a->buffer->buft)) {
                    if (a->ne[2] > 1 || a->ne[3] > 1) {
                        return false;
                    }
                    // for small weight matrices the active device can end up without any rows, don't use row split in those cases
                    // this avoids some edge cases (and the performance would not be good anyways)
                    ggml_backend_cuda_split_buffer_type_context * buft_ctx = (ggml_backend_cuda_split_buffer_type_context *) a->buffer->buft->context;
                    int64_t row_low;
                    int64_t row_high;
                    get_row_split(&row_low, &row_high, a, buft_ctx->tensor_split, dev_ctx->device);
                    if (row_low == row_high) {
                        return false;
                    }
                }
                if (b->type == GGML_TYPE_Q8_1) {
                    // Pre-quantized activation rows: MMVQ only (see the F32 -> Q8_1 copy).
                    return op->op == GGML_OP_MUL_MAT_ID && ggml_is_quantized(a->type) &&
                           ggml_is_contiguous(b) && b->ne[0] % MATRIX_ROW_PADDING == 0 &&
                           op->ne[2] <= MMVQ_MAX_MOE_BATCH_SIZE;
                }
                if (b->type == GGML_TYPE_F16 && a->type != GGML_TYPE_F16) {
                    return false;
                }
#ifdef GGML_USE_MUSA
                const int cc = ggml_cuda_info().devices[dev_ctx->device].cc;
                if (b->ne[2]*b->ne[3] > 1 && !ggml_is_transposed(a) && !ggml_is_transposed(b)) {
                    if (GGML_CUDA_CC_IS_QY1(cc) && op->op == GGML_OP_MUL_MAT &&
                            a->type == GGML_TYPE_F16 && b->type == GGML_TYPE_F16) {
                        return false;
                    }
                    if (GGML_CUDA_CC_IS_QY2(cc) && op->op == GGML_OP_MUL_MAT_ID &&
                            a->type == GGML_TYPE_Q2_K && b->type == GGML_TYPE_F32) {
                        return false;
                    }
                }
#endif // GGML_USE_MUSA
                switch (a->type) {
                    case GGML_TYPE_F32:
                    case GGML_TYPE_F16:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_MXFP4:
                    case GGML_TYPE_NVFP4:
                    case GGML_TYPE_Q4_0_ROCMFP4:
                    case GGML_TYPE_Q4_0_ROCMFP4_FAST:
                    case GGML_TYPE_Q2_0_ROCMFP2:
                    case GGML_TYPE_Q3_0_ROCMFPX:
                    case GGML_TYPE_Q6_0_ROCMFPX:
                    case GGML_TYPE_Q8_0_ROCMFPX:
                    case GGML_TYPE_Q2_K:
                    case GGML_TYPE_Q3_K:
                    case GGML_TYPE_Q4_K:
                    case GGML_TYPE_Q5_K:
                    case GGML_TYPE_Q6_K:
                    case GGML_TYPE_Q8_K:
                    case GGML_TYPE_IQ1_M:
                    case GGML_TYPE_IQ1_S:
                    case GGML_TYPE_IQ2_S:
                    case GGML_TYPE_IQ2_XS:
                    case GGML_TYPE_IQ2_XXS:
                    case GGML_TYPE_IQ3_S:
                    case GGML_TYPE_IQ3_XXS:
                    case GGML_TYPE_IQ4_NL:
                    case GGML_TYPE_IQ4_XS:
                    case GGML_TYPE_BF16:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_OUT_PROD:
            return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
        case GGML_OP_GET_ROWS:
            {
                switch (op->src[0]->type) {
                    case GGML_TYPE_F16:
                    case GGML_TYPE_F32:
                    case GGML_TYPE_BF16:
                    case GGML_TYPE_I32:
                    case GGML_TYPE_Q2_0:
                    case GGML_TYPE_Q4_0:
                    case GGML_TYPE_Q4_1:
                    case GGML_TYPE_Q5_0:
                    case GGML_TYPE_Q5_1:
                    case GGML_TYPE_Q8_0:
                    case GGML_TYPE_Q4_0_ROCMFP4:
                    case GGML_TYPE_Q4_0_ROCMFP4_FAST:
                    case GGML_TYPE_Q2_0_ROCMFP2:
                    case GGML_TYPE_Q3_0_ROCMFPX:
                    case GGML_TYPE_Q6_0_ROCMFPX:
                    case GGML_TYPE_Q8_0_ROCMFPX:
                    case GGML_TYPE_TQ3_0:
                        return true;
                    default:
                        return false;
                }
            } break;
        case GGML_OP_GET_ROWS_BACK:
            {
                return op->type == GGML_TYPE_F32 && op->src[0]->type == GGML_TYPE_F32 && op->ne[2] == 1 && op->ne[3] == 1;
            } break;
        case GGML_OP_SET_ROWS:
            {
                if (ggml_get_op_params_i32(op, 0) != 0 &&
                    op->type != GGML_TYPE_F32 &&
                    op->type != GGML_TYPE_F16 &&
                    op->type != GGML_TYPE_BF16) {
                    return false;
                }
                return (op->type == GGML_TYPE_F32 || op->type == GGML_TYPE_F16 || op->type == GGML_TYPE_BF16 ||
                       op->type == GGML_TYPE_Q4_0 || op->type == GGML_TYPE_Q4_1 || op->type == GGML_TYPE_Q5_0 ||
                       op->type == GGML_TYPE_Q5_1 || op->type == GGML_TYPE_Q8_0 || op->type == GGML_TYPE_IQ4_NL ||
                       op->type == GGML_TYPE_TQ3_0) &&
                       op->src[0]->type == GGML_TYPE_F32 &&
                       (op->src[1]->type == GGML_TYPE_I64 || op->src[1]->type == GGML_TYPE_I32);
            } break;
        case GGML_OP_SET:
            {
                const ggml_type t = op->type;
                return (t == GGML_TYPE_F32 || t == GGML_TYPE_I32) &&
                    t == op->src[0]->type &&
                    t == op->src[1]->type;
            } break;
        case GGML_OP_CPY:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_1) {
                    return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
                           op->src[0]->ne[0] % MATRIX_ROW_PADDING == 0;
                }
                if ((src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_BF16 || src0_type == GGML_TYPE_F16) &&
                    (src1_type == GGML_TYPE_F32 || src1_type == GGML_TYPE_BF16 || src1_type == GGML_TYPE_F16)
                ) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q8_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q8_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q4_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q4_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_0 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_Q5_1) {
                    return true;
                }
                if (src0_type == GGML_TYPE_Q5_1 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_IQ4_NL) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_TQ3_0) {
                    return true;
                }
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                if (src0_type == GGML_TYPE_I32 && src1_type == GGML_TYPE_I32) {
                    return true;
                }
                if (src0_type == src1_type && ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1])) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_DUP:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type != GGML_TYPE_I32 && src0_type != GGML_TYPE_I16;
            } break;
        case GGML_OP_ARGMAX:
        case GGML_OP_COUNT_EQUAL:
            {
                return true;
            } break;
        case GGML_OP_REPEAT:
            {
                ggml_type src0_type = op->src[0]->type;
                if (src0_type == GGML_TYPE_F32 || src0_type == GGML_TYPE_F16) {
                    return true;
                }
                // Exact contiguous I32 repeat is opt-in while it is qualified
                // on the heterogeneous DS4 verifier path.
                static const bool i32_repeat_enabled = [] {
                    const char * raw = std::getenv("LUCE_CUDA_I32_REPEAT");
                    return raw && *raw && std::strcmp(raw, "0") != 0;
                }();
                return i32_repeat_enabled &&
                       src0_type == GGML_TYPE_I32 &&
                       op->type == GGML_TYPE_I32 &&
                       ggml_is_contiguous(op->src[0]) &&
                       ggml_is_contiguous(op);
            } break;
        case GGML_OP_REPEAT_BACK:
                return op->type == GGML_TYPE_F32 && (op->src[0]->ne[2]*op->src[0]->ne[3]) <= (1 << 15);
        case GGML_OP_CONCAT:
            {
                ggml_type src0_type = op->src[0]->type;
                return src0_type == GGML_TYPE_F32  ||
                       src0_type == GGML_TYPE_F16  ||
                       src0_type == GGML_TYPE_BF16 ||
                       src0_type == GGML_TYPE_I8   ||
                       src0_type == GGML_TYPE_I32;
            } break;
        case GGML_OP_CONV_TRANSPOSE_1D:
            {
                ggml_type src0_type = op->src[0]->type;
                ggml_type src1_type = op->src[1]->type;
                if (src0_type == GGML_TYPE_F32 && src1_type == GGML_TYPE_F32) {
                    return true;
                }
                return false;
            } break;
        case GGML_OP_SILU_BACK:
            return ggml_is_contiguous(op->src[0]) && op->src[0]->type == GGML_TYPE_F32;
            break;
        case GGML_OP_NORM:
        case GGML_OP_RMS_NORM:
        case GGML_OP_L2_NORM:
            return true;
        case GGML_OP_RMS_NORM_BACK:
            return ggml_is_contiguous(op->src[0]);
            break;
        case GGML_OP_NONE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_ADD:
        case GGML_OP_ADD_ID:
        case GGML_OP_ADD1:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_SCALE:
        case GGML_OP_SQR:
        case GGML_OP_SQRT:
        case GGML_OP_SIN:
        case GGML_OP_COS:
        case GGML_OP_CLAMP:
        case GGML_OP_LOG:
            return true;
        case GGML_OP_SSM_SCAN: {
            if (op->src[3]->ne[0] == 1) {
                // Mamba2
                // (kernel only supports (d_state == 128 || d_state == 256) && d_head % 16 == 0)
                return (op->src[0]->ne[0] == 128 || op->src[0]->ne[0] == 256) && op->src[0]->ne[1] % 16 == 0;
            } else {
                // Mamba
                // (kernel only supports d_state == 16, d_head == 1, n_head % 128 == 0, n_group == 1)
                return op->src[0]->ne[0] == 16 && op->src[0]->ne[1] == 1 && op->src[0]->ne[2] % 128 == 0 && op->src[4]->ne[1] == 1;
            }
        }
        case GGML_OP_SSM_CONV: {
            // op_params[0]: 1 = SpecLA heavy-light conv (x is [d_inner, n_tokens],
            // kernel guards the final partial 128-channel block), 2 = dflash fused
            // step mode (any channel count).
            if (ggml_get_op_params_i32(op, 0) == 1 || ggml_get_op_params_i32(op, 0) == 2 ||
                ggml_get_op_params_i32(op, 0) == 3 || ggml_get_op_params_i32(op, 0) == 4) {
                return true;
            }
            // assumes d_inner % threads == 0
            return op->src[0]->ne[1] % 128 == 0;
        }
        case GGML_OP_CONT:
            return true;
        case GGML_OP_DIAG_MASK_INF:
            return true;
        case GGML_OP_SOFT_MAX:
            return true;
        case GGML_OP_SOFT_MAX_BACK: {
            float max_bias = 0.0f;
            memcpy(&max_bias, (const float *) op->op_params + 1, sizeof(float));
            return max_bias == 0.0f;
        }
        case GGML_OP_ROLL:
            if(op->src[0]->type == GGML_TYPE_F32) {
                return true;
            }
            return false;
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK: {
            return op->src[0]->nb[0] == ggml_type_size(op->src[0]->type) && ggml_is_contiguous_2(op->src[0]);
        }
        case GGML_OP_IM2COL:
        case GGML_OP_IM2COL_3D:
        case GGML_OP_CONV_2D:
        case GGML_OP_CONV_2D_DW:
        case GGML_OP_CONV_TRANSPOSE_2D:
        case GGML_OP_POOL_2D:
            return true;
        case GGML_OP_ACC:
            // TODO: extend support like so:
            //return ggml_is_contiguous_rows(op->src[0]) && ggml_is_contiguous_rows(op->src[1]);
            return ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]);
        case GGML_OP_SUM:
            return ggml_is_contiguous_rows(op->src[0]);
        case GGML_OP_TOP_K:
            if (op->src[1]) return ggml_cuda_top_k_qsa_supported(op);
            // fall through
        case GGML_OP_ARGSORT:
#if defined(GGML_CUDA_USE_CUB) || defined(GGML_CUDA_USE_HIPCUB)
            return true;
#else
            // No device-wide sort backend: the single-block bitonic path caps at
            // 1024 threads/block, so only ncols <= 1024 is supported on GPU.
            return op->src[0]->ne[0] <= 1024;
#endif
        case GGML_OP_SUM_ROWS:
        case GGML_OP_MEAN:
        case GGML_OP_GROUP_NORM:
            return ggml_is_contiguous(op->src[0]);
        case GGML_OP_PAD:
            return true;
        case GGML_OP_UPSCALE:
        case GGML_OP_PAD_REFLECT_1D:
        case GGML_OP_ARANGE:
        case GGML_OP_TIMESTEP_EMBEDDING:
        case GGML_OP_LEAKY_RELU:
        case GGML_OP_RWKV_WKV6:
        case GGML_OP_GATED_LINEAR_ATTN:
        case GGML_OP_RWKV_WKV7:
            return true;
        case GGML_OP_GATED_DELTA_NET:
            //TODO: enable once MUSA compiler is solved https://github.com/ggml-org/llama.cpp/pull/19504#issuecomment-4018634327
#ifdef GGML_USE_MUSA
            return false;
#else
            return true;
#endif // GGML_USE_MUSA
        case GGML_OP_FLASH_ATTN_EXT:
            return ggml_cuda_flash_attn_ext_supported(dev_ctx->device, op);
        case GGML_OP_FLASH_ATTN_SPARSE:
            return true;  // Always supported on CUDA
        case GGML_OP_MUL_MAT_BIAS_BF16:
#if defined(GGML_HIP_DS4V_VISION)
            return ggml_hip_vision_bias_supported(op);
#else
            return false;
#endif
        case GGML_OP_RMS_NORM_VISION_F32:
#if defined(GGML_HIP_DS4V_VISION)
            return ggml_hip_vision_norm_supported(dev_ctx->device, op);
#else
            return false;
#endif
        case GGML_OP_SOFT_MAX_VISION_F32:
#if defined(GGML_HIP_DS4V_VISION)
            return ggml_hip_vision_softmax_f32_supported(dev_ctx->device, op);
#else
            return false;
#endif
        case GGML_OP_MUL_MAT_VISION_AV_F32:
#if defined(GGML_HIP_DS4V_VISION)
            return ggml_hip_vision_av_f32_supported(dev_ctx->device, op);
#else
            return false;
#endif
        case GGML_OP_PAGED_ATTN:
            return ggml_cuda_paged_attn_supported(op);
        case GGML_OP_CROSS_ENTROPY_LOSS:
        case GGML_OP_CROSS_ENTROPY_LOSS_BACK:
        case GGML_OP_OPT_STEP_ADAMW:
        case GGML_OP_OPT_STEP_SGD:
        case GGML_OP_FILL:
        case GGML_OP_CUMSUM:
        case GGML_OP_TRI:
        case GGML_OP_DIAG:
        case GGML_OP_SOLVE_TRI:
            return true;

        default:
            return false;
    }
}

static bool ggml_backend_cuda_device_supports_buft(ggml_backend_dev_t dev, ggml_backend_buffer_type_t buft) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;
    const bool integrated = ggml_cuda_info().devices[dev_ctx->device].integrated;
    return (((ggml_backend_buft_is_cuda(buft) || ggml_backend_buft_is_cuda_split(buft)) && buft->device == dev) || (integrated && ggml_backend_buft_is_cuda_host(buft)));
}

static int64_t get_op_batch_size(const ggml_tensor * op) {
    switch (op->op) {
        case GGML_OP_GET_ROWS:
            return 0;
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_GROUPED_SRC:
            return op->ne[1];
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_ROPE:
        case GGML_OP_ROPE_BACK:
            return op->ne[2];
        default:
            return ggml_nrows(op);
    }
}

static bool ggml_backend_cuda_device_offload_op(ggml_backend_dev_t dev, const ggml_tensor * op) {
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *) dev->context;

    return get_op_batch_size(op) >= dev_ctx->op_offload_min_batch_size;
}

static ggml_backend_event_t ggml_backend_cuda_device_event_new(ggml_backend_dev_t dev) {
#ifdef GGML_CUDA_NO_PEER_COPY
    return nullptr;
#else
    ggml_backend_cuda_device_context * dev_ctx = (ggml_backend_cuda_device_context *)dev->context;

    ggml_cuda_set_device(dev_ctx->device);

    cudaEvent_t event;
    CUDA_CHECK(cudaEventCreateWithFlags(&event, cudaEventDisableTiming));

    return new ggml_backend_event {
        /* .device  = */ dev,
        /* .context = */ event,
    };
#endif
}

static void ggml_backend_cuda_device_event_free(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);

    CUDA_CHECK(cudaEventDestroy((cudaEvent_t)event->context));
    delete event;
}

static void ggml_backend_cuda_device_event_synchronize(ggml_backend_dev_t dev, ggml_backend_event_t event) {
    GGML_UNUSED(dev);
    CUDA_CHECK(cudaEventSynchronize((cudaEvent_t)event->context));
}

static const ggml_backend_device_i ggml_backend_cuda_device_interface = {
    /* .get_name                = */ ggml_backend_cuda_device_get_name,
    /* .get_description         = */ ggml_backend_cuda_device_get_description,
    /* .get_memory              = */ ggml_backend_cuda_device_get_memory,
    /* .get_type                = */ ggml_backend_cuda_device_get_type,
    /* .get_props               = */ ggml_backend_cuda_device_get_props,
    /* .init_backend            = */ ggml_backend_cuda_device_init_backend,
    /* .get_buffer_type         = */ ggml_backend_cuda_device_get_buffer_type,
    /* .get_host_buffer_type    = */ ggml_backend_cuda_device_get_host_buffer_type,
    /* .buffer_from_host_ptr    = */ NULL,
    /* .supports_op             = */ ggml_backend_cuda_device_supports_op,
    /* .supports_buft           = */ ggml_backend_cuda_device_supports_buft,
    /* .offload_op              = */ ggml_backend_cuda_device_offload_op,
    /* .event_new               = */ ggml_backend_cuda_device_event_new,
    /* .event_free              = */ ggml_backend_cuda_device_event_free,
    /* .event_synchronize       = */ ggml_backend_cuda_device_event_synchronize,
};

// backend reg

struct ggml_backend_cuda_reg_context {
    std::vector<ggml_backend_dev_t> devices;
};

static const char * ggml_backend_cuda_reg_get_name(ggml_backend_reg_t reg) {
    GGML_UNUSED(reg);
    return GGML_CUDA_NAME;
}

static size_t ggml_backend_cuda_reg_get_device_count(ggml_backend_reg_t reg) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    return ctx->devices.size();
}

static ggml_backend_dev_t ggml_backend_cuda_reg_get_device(ggml_backend_reg_t reg, size_t index) {
    ggml_backend_cuda_reg_context * ctx = (ggml_backend_cuda_reg_context *)reg->context;
    GGML_ASSERT(index < ctx->devices.size());
    return ctx->devices[index];
}

static ggml_backend_feature * ggml_backend_cuda_get_features(ggml_backend_reg_t reg) {
    static std::vector<ggml_backend_feature> features = []() {
        std::vector<ggml_backend_feature> features;
    #define _STRINGIFY(...) #__VA_ARGS__
    #define STRINGIFY(...) _STRINGIFY(__VA_ARGS__)

    #ifdef __CUDA_ARCH_LIST__
        features.push_back({ "ARCHS", STRINGIFY(__CUDA_ARCH_LIST__) });
    #endif

    #ifdef GGML_CUDA_FORCE_MMQ
        features.push_back({ "FORCE_MMQ", "1" });
    #endif

    #ifdef GGML_CUDA_FORCE_CUBLAS
        features.push_back({ "FORCE_CUBLAS", "1" });
    #endif

    #ifndef GGML_USE_VMM
        features.push_back({ "NO_VMM", "1" });
    #endif

    #ifdef GGML_CUDA_NO_PEER_COPY
        features.push_back({ "NO_PEER_COPY", "1" });
    #endif

    #ifdef GGML_CUDA_USE_GRAPHS
        features.push_back({ "USE_GRAPHS", "1" });
    #endif

    #ifdef GGML_CUDA_PEER_MAX_BATCH_SIZE
        features.push_back({ "PEER_MAX_BATCH_SIZE", STRINGIFY(GGML_CUDA_PEER_MAX_BATCH_SIZE) });
    #endif

    #ifdef GGML_CUDA_FA_ALL_QUANTS
        features.push_back({ "FA_ALL_QUANTS", "1" });
    #endif

    {
        const auto & info = ggml_cuda_info();
        for (int id = 0; id < info.device_count; ++id) {
            if (blackwell_mma_available(info.devices[id].cc)) {
                features.push_back({ "BLACKWELL_NATIVE_FP4", "1"});
                break;
            }
        }
    }

    #undef _STRINGIFY
    #undef STRINGIFY

        features.push_back({ nullptr, nullptr });

        return features;
    }();

    return features.data();

    GGML_UNUSED(reg);
}

#if defined(GGML_HIP_DS4V_VISION)
static size_t ggml_backend_hip_vision_bias_bf16_workspace(ggml_backend_t backend) {
    return backend && ggml_backend_is_cuda(backend) ? 76ULL*1024*1024 : 0;
}
static size_t ggml_backend_hip_vision_bias_bf16_launches(ggml_backend_t backend) {
    return backend && ggml_backend_is_cuda(backend) ?
        static_cast<ggml_backend_cuda_context *>(backend->context)->vision_bias_launches : 0;
}
static bool ggml_backend_hip_vision_norm_f32_capable(ggml_backend_t backend) {
    return backend && ggml_backend_is_cuda(backend) &&
        ggml_hip_vision_norm_capable(static_cast<ggml_backend_cuda_context *>(backend->context)->device);
}
static size_t ggml_backend_hip_vision_norm_f32_launches(ggml_backend_t backend) {
    return backend && ggml_backend_is_cuda(backend) ?
        static_cast<ggml_backend_cuda_context *>(backend->context)->vision_norm_launches : 0;
}
static bool ggml_backend_hip_vision_softmax_f32_capable(ggml_backend_t backend) {
    return ggml_backend_hip_vision_norm_f32_capable(backend);
}
static size_t ggml_backend_hip_vision_softmax_f32_launches(ggml_backend_t backend) {
    return backend && ggml_backend_is_cuda(backend) ?
        static_cast<ggml_backend_cuda_context *>(backend->context)->vision_softmax_launches : 0;
}
static bool ggml_backend_hip_vision_av_f32_capable(ggml_backend_t backend) {
    return ggml_backend_hip_vision_norm_f32_capable(backend);
}
static size_t ggml_backend_hip_vision_av_f32_launches(ggml_backend_t backend) {
    return backend && ggml_backend_is_cuda(backend) ?
        static_cast<ggml_backend_cuda_context *>(backend->context)->vision_av_launches : 0;
}
static bool ggml_backend_hip_vision_rotary_f32_capable(ggml_backend_t backend) {
    return ggml_backend_hip_vision_norm_f32_capable(backend);
}
static bool ggml_backend_hip_vision_rotary_f32(ggml_backend_t backend, int64_t height, int64_t width,
                                            float * cosine, float * sine) {
    return ggml_backend_hip_vision_rotary_f32_capable(backend) &&
        ggml_hip_vision_rotary(*static_cast<ggml_backend_cuda_context *>(backend->context),
                              height, width, cosine, sine);
}
static size_t ggml_backend_hip_vision_rotary_f32_launches(ggml_backend_t backend) {
    return backend && ggml_backend_is_cuda(backend) ?
        static_cast<ggml_backend_cuda_context *>(backend->context)->vision_rotary_launches : 0;
}

#endif

static void * ggml_backend_cuda_reg_get_proc_address(ggml_backend_reg_t reg, const char * name) {
#if defined(GGML_HIP_DS4V_VISION)
    if (strcmp(name,"ggml_backend_hip_vision_bias_bf16_workspace")==0) return (void *)ggml_backend_hip_vision_bias_bf16_workspace;
    if (strcmp(name,"ggml_backend_hip_vision_bias_bf16_launches")==0) return (void *)ggml_backend_hip_vision_bias_bf16_launches;
    if (strcmp(name,"ggml_backend_hip_vision_norm_f32_capable")==0) return (void *)ggml_backend_hip_vision_norm_f32_capable;
    if (strcmp(name,"ggml_backend_hip_vision_norm_f32_launches")==0) return (void *)ggml_backend_hip_vision_norm_f32_launches;
    if (strcmp(name,"ggml_backend_hip_vision_softmax_f32_capable")==0) return (void *)ggml_backend_hip_vision_softmax_f32_capable;
    if (strcmp(name,"ggml_backend_hip_vision_softmax_f32_launches")==0) return (void *)ggml_backend_hip_vision_softmax_f32_launches;
    if (strcmp(name,"ggml_backend_hip_vision_av_f32_capable")==0) return (void *)ggml_backend_hip_vision_av_f32_capable;
    if (strcmp(name,"ggml_backend_hip_vision_av_f32_launches")==0) return (void *)ggml_backend_hip_vision_av_f32_launches;
    if (strcmp(name,"ggml_backend_hip_vision_rotary_f32_capable")==0) return (void *)ggml_backend_hip_vision_rotary_f32_capable;
    if (strcmp(name,"ggml_backend_hip_vision_rotary_f32")==0) return (void *)ggml_backend_hip_vision_rotary_f32;
    if (strcmp(name,"ggml_backend_hip_vision_rotary_f32_launches")==0) return (void *)ggml_backend_hip_vision_rotary_f32_launches;
#endif
    GGML_UNUSED(reg);
    if (strcmp(name, "ggml_backend_comm_init") == 0) {
        return (void *)ggml_backend_cuda_comm_init;
    }
    if (strcmp(name, "ggml_backend_comm_free") == 0) {
        return (void *)ggml_backend_cuda_comm_free;
    }
    if (strcmp(name, "ggml_backend_comm_allreduce_tensor") == 0) {
        return (void *)ggml_backend_cuda_comm_allreduce_tensor;
    }
    if (strcmp(name, "ggml_backend_split_buffer_type") == 0) {
        return (void *)ggml_backend_cuda_split_buffer_type;
    }
    if (strcmp(name, "ggml_backend_register_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_register_host_buffer;
    }
    if (strcmp(name, "ggml_backend_unregister_host_buffer") == 0) {
        return (void *)ggml_backend_cuda_unregister_host_buffer;
    }
    if (strcmp(name, "ggml_backend_get_features") == 0) {
        return (void *)ggml_backend_cuda_get_features;
    }
    return nullptr;
}

static const ggml_backend_reg_i ggml_backend_cuda_reg_interface = {
    /* .get_name          = */ ggml_backend_cuda_reg_get_name,
    /* .get_device_count  = */ ggml_backend_cuda_reg_get_device_count,
    /* .get_device        = */ ggml_backend_cuda_reg_get_device,
    /* .get_proc_address  = */ ggml_backend_cuda_reg_get_proc_address,
};

// backend registry
ggml_backend_reg_t ggml_backend_cuda_reg() {
    static ggml_backend_reg reg;
    static bool initialized = false;

    {
        static std::mutex mutex;
        std::lock_guard<std::mutex> lock(mutex);
        if (!initialized) {
            ggml_backend_cuda_reg_context * ctx = new ggml_backend_cuda_reg_context;
            const int min_batch_size = getenv("GGML_OP_OFFLOAD_MIN_BATCH") ? atoi(getenv("GGML_OP_OFFLOAD_MIN_BATCH")) : 32;

            for (int i = 0; i < ggml_cuda_info().device_count; i++) {
                ggml_backend_cuda_device_context * dev_ctx = new ggml_backend_cuda_device_context;
                dev_ctx->device = i;
                dev_ctx->name = GGML_CUDA_NAME + std::to_string(i);

                cudaDeviceProp prop;
                CUDA_CHECK(cudaGetDeviceProperties(&prop, i));
                dev_ctx->description = prop.name;

                char pci_bus_id[16] = {};
                snprintf(pci_bus_id, sizeof(pci_bus_id), "%04x:%02x:%02x.0", prop.pciDomainID, prop.pciBusID, prop.pciDeviceID);
                dev_ctx->pci_bus_id = pci_bus_id;
                dev_ctx->op_offload_min_batch_size = min_batch_size;

                ggml_backend_dev_t dev = new ggml_backend_device {
                    /* .iface   = */ ggml_backend_cuda_device_interface,
                    /* .reg     = */ &reg,
                    /* .context = */ dev_ctx
                };
                ctx->devices.push_back(dev);
            }

            reg = ggml_backend_reg {
                /* .api_version = */ GGML_BACKEND_API_VERSION,
                /* .iface       = */ ggml_backend_cuda_reg_interface,
                /* .context     = */ ctx
            };
        }

        initialized = true;
    }

    return &reg;
}

ggml_backend_t ggml_backend_cuda_init(int device) {
    if (device < 0 || device >= ggml_backend_cuda_get_device_count()) {
        GGML_LOG_ERROR("%s: invalid device %d\n", __func__, device);
        return nullptr;
    }

    ggml_backend_cuda_context * ctx = new ggml_backend_cuda_context(device);
    if (ctx == nullptr) {
        GGML_LOG_ERROR("%s: failed to allocate context\n", __func__);
        return nullptr;
    }

    ggml_backend_t cuda_backend = new ggml_backend {
        /* .guid    = */ ggml_backend_cuda_guid(),
        /* .iface   = */ ggml_backend_cuda_interface,
        /* .device  = */ ggml_backend_reg_dev_get(ggml_backend_cuda_reg(), device),
        /* .context = */ ctx,
    };

    return cuda_backend;
}

GGML_BACKEND_DL_IMPL(ggml_backend_cuda_reg)

bool ggml_backend_cuda_mmb_f16_input_ok(const ggml_tensor * w, int64_t n_tokens) {
#if defined(GGML_USE_HIP)
    return ggml_cuda_mmb_q8f16_f16_input(w, n_tokens);
#else
    GGML_UNUSED(w);
    GGML_UNUSED(n_tokens);
    return false;
#endif
}

bool ggml_backend_cuda_mmb_prefill(int64_t n_tokens) {
#if defined(GGML_USE_HIP)
    return ggml_cuda_mmb_prefill(n_tokens);
#else
    GGML_UNUSED(n_tokens);
    return false;
#endif
}
