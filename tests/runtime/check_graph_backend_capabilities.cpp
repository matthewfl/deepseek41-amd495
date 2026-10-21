#include "deepseek4/graph_backend_capabilities.h"
#include <cassert>
int main() {
    using luce::deepseek4::graph_backend_capabilities;
    assert(graph_backend_capabilities("HIP0").segmented_kv_default);
    assert(graph_backend_capabilities("ROCm GPU").segmented_kv_default);
    assert(!graph_backend_capabilities("CPU").segmented_kv_default);
    assert(!graph_backend_capabilities("CUDA0").segmented_kv_default);
    assert(!graph_backend_capabilities("").segmented_kv_default);
}
