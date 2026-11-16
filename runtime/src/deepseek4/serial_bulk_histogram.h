#pragma once
// One armed serial quantum, metadata only. No output marks or graph mutations.
#include "serial_bulk_histogram_policy.h"
#include "prefill_route_histogram.h"
#include <cerrno>
#include <cstdio>
#include <mutex>
#include <sstream>
namespace luce::common {
inline ggml_tensor *serial_bulk_histogram_producer(ggml_cgraph *graph) {
    if (!graph)
        throw std::runtime_error("serial histogram graph missing");
    ggml_tensor *op = nullptr;
    bool after = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto *n = ggml_graph_node(graph, i);
        if (n->op == GGML_OP_DS41_BULK_FFN) {
            if (op)
                throw std::runtime_error("serial histogram ambiguous producer");
            op = n;
            after = true;
            continue;
        }
        if (after && n->op != GGML_OP_VIEW && n->op != GGML_OP_DS41_PREFILL_CAPTURE)
            throw std::runtime_error("serial histogram unsupported graph tail");
    }
    if (!op)
        throw std::runtime_error("serial histogram producer absent");
    return op;
}
inline void validate_serial_bulk_histogram_tail(ggml_cgraph *graph, ggml_tensor *op,
                                                uintptr_t address, size_t bytes) {
    if (bytes > UINTPTR_MAX - address)
        throw std::runtime_error("serial histogram bounds address overflow");
    bool after = false;
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        auto *n = ggml_graph_node(graph, i);
        if (n == op) {
            after = true;
            continue;
        }
        if (!after)
            continue;
        if (n->data && prefill_histogram_overlap(
                           address, bytes, reinterpret_cast<uintptr_t>(n->data), ggml_nbytes(n)))
            throw std::runtime_error("serial histogram bounds overwritten");
        if (n->op == GGML_OP_DS41_PREFILL_CAPTURE) {
            auto *j = n->src[4];
            if (!j || !j->data ||
                prefill_histogram_overlap(address, bytes, reinterpret_cast<uintptr_t>(j->data),
                                          ggml_nbytes(j)))
                throw std::runtime_error("serial histogram capture aliases bounds");
        }
    }
}
inline void dump_serial_bulk_histogram(ggml_backend_t backend, ggml_cgraph *graph, int layer,
                                       int position, int tokens, uint64_t request, uint64_t quantum,
                                       uint64_t epoch,
                                       const std::shared_ptr<const void> &version) noexcept {
    const char *dir = std::getenv("LUCE_DS41_SERIAL_BULK_HIST_DIR");
    if (!dir || !*dir)
        return; // Default: no allocation, locking, sync or readback.
    static SerialBulkHistogramClaims claims;
    static std::mutex mutex;
    static std::atomic<bool> disabled{false};
    if (disabled.load(std::memory_order_relaxed))
        return;
    std::unique_lock<std::mutex> guard(mutex, std::defer_lock);
    try {
        guard.lock();
        uint64_t minimum = 0;
        if (const char *raw = std::getenv("LUCE_DS41_SERIAL_BULK_HIST_MIN_POSITION")) {
            char *end = nullptr;
            errno = 0;
            auto n = std::strtoull(raw, &end, 10);
            if (errno || !raw[0] || raw[0] == '-' || !end || *end || n > 524288)
                throw std::runtime_error("serial histogram minimum position invalid");
            minimum = n;
        }
        if (!claims.eligible(request, quantum, layer, minimum))
            return;
        // Copy the already active version proof before fencing and reading formats.
        auto lease = version;
        if (!backend || !graph || !lease || position < 0 || tokens < 6 || tokens > 8192)
            throw std::runtime_error("serial histogram owner invalid");
        auto *op = serial_bulk_histogram_producer(graph);
        if (!op || op->ne[1] != tokens || !op->src[1] || !op->src[3] || !op->src[4] || !op->src[5])
            throw std::runtime_error("serial histogram producer missing");
        const auto experts = op->src[3]->ne[0];
        if (experts < 6 || experts > 4096 || op->src[4]->type != GGML_TYPE_I8 ||
            ggml_nbytes(op->src[4]) != size_t(experts) || !op->src[4]->data)
            throw std::runtime_error("serial histogram format extent invalid");
        int inter = 0;
        std::memcpy(&inter, op->op_params, sizeof(inter));
        auto layout = ggml_ds41_bulk_layout(op->ne[0], inter, 6, tokens, experts);
        auto *scratch = op->src[5];
        const size_t bytes = size_t(experts + 1) * 4;
        if (!layout.bytes || layout.bytes > ggml_nbytes(scratch) ||
            layout.bounds > ggml_nbytes(scratch) || bytes > ggml_nbytes(scratch) - layout.bounds ||
            !scratch->data)
            throw std::runtime_error("serial histogram scratch extent invalid");
        const auto base = reinterpret_cast<uintptr_t>(scratch->data);
        if (layout.bounds > UINTPTR_MAX - base)
            throw std::runtime_error("serial histogram bounds overflow");
        const auto address = base + layout.bounds;
        validate_serial_bulk_histogram_tail(graph, op, address, bytes);
        ggml_backend_synchronize(backend);
        std::vector<int32_t> bounds(size_t(experts) + 1);
        std::vector<uint8_t> formats(size_t(experts), 0);
        ggml_backend_tensor_get(scratch, bounds.data(), layout.bounds, bytes);
        ggml_backend_tensor_get(op->src[4], formats.data(), 0, formats.size());
        auto counts = validate_serial_bulk_histogram(tokens, int(op->src[1]->ne[0]), int(experts),
                                                     bounds, formats);
        std::ostringstream out;
        out << "{\"schema\":1,\"diagnostic_only\":true,\"serial\":true,\"request_hash\":" << request
            << ",\"quantum_position\":" << quantum << ",\"first_position\":" << position
            << ",\"layer\":" << layer << ",\"epoch\":" << epoch << ",\"tokens\":" << tokens
            << ",\"routes\":6,\"experts\":" << experts << ",\"threshold\":"
            << ggml_ds41_bulk_big_threshold(op->op_params[GGML_DS41_BULK_TILE_POLICY_PARAM])
            << ",\"total_routes\":" << counts.total << ",\"native_routes\":" << counts.native
            << ",\"iq1_routes\":" << counts.iq1 << ",\"iq2_routes\":" << counts.iq2
            << ",\"readback_bytes\":" << bytes + formats.size()
            << ",\"lease_held_through_readback\":true,\"expert_counts\":[";
        for (int e = 0; e < experts; ++e)
            out << (e ? "," : "") << counts.counts[e];
        out << "],\"formats\":[";
        for (int e = 0; e < experts; ++e)
            out << (e ? "," : "") << unsigned(formats[e]);
        out << "]}\n";
        const auto body = out.str();
        // Check budgets before writing; commit the layer only after successful close.
        claims.check_budget(layer, bytes + formats.size(), body.size());
        auto path = std::filesystem::path(dir) / ("serial-layer" + std::to_string(layer) + ".json");
        std::filesystem::create_directories(path.parent_path());
        if (std::filesystem::exists(path))
            throw std::runtime_error("serial histogram output exists");
        std::ofstream file(path);
        file << body;
        file.close();
        if (!file)
            throw std::runtime_error("serial histogram write failed");
        claims.commit(layer, bytes + formats.size(), body.size());
    } catch (const std::exception &e) {
        disabled.store(true, std::memory_order_relaxed);
        if (guard.owns_lock())
            claims.fail();
        std::fprintf(stderr, "[ds41-serial-bulk-histogram] disabled: %s\n", e.what());
    } catch (...) {
        disabled.store(true, std::memory_order_relaxed);
        if (guard.owns_lock())
            claims.fail();
        std::fprintf(stderr, "[ds41-serial-bulk-histogram] disabled: unknown failure\n");
    }
}
} // namespace luce::common
