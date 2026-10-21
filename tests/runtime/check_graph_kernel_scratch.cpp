#include "common/graph_kernel_scratch.h"
#include <cassert>

int main() {
    using namespace luce::common;
    const auto absent = absent_graph_kernel_scratch();
    assert(absent.complete && absent.reason.empty());
    assert(!absent.total_charge && !absent.retained_charge &&
           !absent.transient_charge && !absent.unsupported_nodes);
    assert(absent.first_unsupported_node == -1);
#if !defined(LUCE_BACKEND_HIP) && !defined(GGML_USE_HIP)
    const auto unavailable = size_graph_kernel_scratch(nullptr, nullptr);
    assert(!unavailable.complete && !unavailable.reason.empty());
    assert(!unavailable.total_charge);
#endif
}
