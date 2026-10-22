#pragma once
#include "ggml-cuda-trace.h"
#include <atomic>
#include <cstdio>
#include <cstdint>
#include <mutex>

// Backend-private state: no runtime or ROCTX link dependency.
struct ggml_cuda_trace_state {
    std::mutex install_mutex;
    ggml_cuda_trace_callbacks callbacks{};
    std::atomic<const ggml_cuda_trace_callbacks *> installed{nullptr};
    std::atomic<uint64_t> next_id{1};
    bool install(ggml_cuda_trace_callbacks value) {
        if (!value.push || !value.pop) return false;
        std::lock_guard<std::mutex> lock(install_mutex);
        if (installed.load(std::memory_order_relaxed)) {
            return callbacks.push == value.push && callbacks.pop == value.pop;
        }
        callbacks = value;
        installed.store(&callbacks, std::memory_order_release);
        return true;
    }
};

class ggml_cuda_trace_scope {
    int (*pop_)(void) = nullptr;
public:
    ggml_cuda_trace_scope(ggml_cuda_trace_state & state, const void * graph,
                         int device, int stream, const char * mode,
                         int index = -1, const ggml_tensor * node = nullptr) {
        const auto * callbacks = state.installed.load(std::memory_order_acquire);
        if (!callbacks) return; // Disabled: no formatting, IDs, or allocation.
        char label[1536];
        const auto id = state.next_id.fetch_add(1, std::memory_order_relaxed);
        int used = std::snprintf(label, sizeof(label),
            "ggml.%s id=%llu graph=%p device=%d stream=%d mode=%s",
            node ? "dispatch" : "graph_launch", (unsigned long long) id,
            graph, device, stream, mode);
        if (node && used > 0 && (size_t) used < sizeof(label)) {
            used += std::snprintf(label + used, sizeof(label) - used,
                " start_node=%d op=%s name=%.120s out=%s[%lld,%lld,%lld,%lld] fusion=start",
                index, ggml_op_name(node->op), node->name, ggml_type_name(node->type),
                (long long) node->ne[0], (long long) node->ne[1],
                (long long) node->ne[2], (long long) node->ne[3]);
            for (int s = 0; s < 3 && used > 0 && (size_t) used < sizeof(label); ++s) {
                const auto * src = node->src[s];
                if (!src) continue;
                used += std::snprintf(label + used, sizeof(label) - used,
                    " src%d=%s[%lld,%lld,%lld,%lld]", s, ggml_type_name(src->type),
                    (long long) src->ne[0], (long long) src->ne[1],
                    (long long) src->ne[2], (long long) src->ne[3]);
            }
        }
        if (callbacks->push(label) >= 0) pop_ = callbacks->pop;
    }
    ~ggml_cuda_trace_scope() { if (pop_) pop_(); }
    ggml_cuda_trace_scope(const ggml_cuda_trace_scope &) = delete;
    ggml_cuda_trace_scope & operator=(const ggml_cuda_trace_scope &) = delete;
};
