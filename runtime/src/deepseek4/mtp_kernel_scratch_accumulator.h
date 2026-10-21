#pragma once
#include "common/graph_kernel_scratch.h"
#include <algorithm>
#include <limits>
#include <stdexcept>
namespace luce::common {
// Only for serialized normal MTP evaluations. Complete backend estimates cover
// memos retired before the next evaluation; persistent MMB slot owners currently
// make the backend result incomplete. This is not a graph-arena accumulator.
inline void merge_mtp_evaluation_scratch(GraphKernelScratchEstimate &out,
                                         const GraphKernelScratchEstimate &in, const char *phase) {
    const auto add = [](size_t a, size_t b) {
        if (a > std::numeric_limits<size_t>::max() - b)
            throw std::overflow_error("MTP kernel scratch sum");
        return a + b;
    };
    if (!in.complete && out.complete) {
        out.first_unsupported_node = in.first_unsupported_node;
        out.reason = std::string(phase) + ": " + in.reason;
    }
    out.complete = out.complete && in.complete;
    out.transient_charge = std::max(out.transient_charge, in.transient_charge);
    out.retained_charge = std::max(out.retained_charge, in.retained_charge);
    out.total_charge = add(out.transient_charge, out.retained_charge);
    out.largest_request = std::max(out.largest_request, in.largest_request);
    out.unsupported_nodes = add(out.unsupported_nodes, in.unsupported_nodes);
}
} // namespace luce::common
