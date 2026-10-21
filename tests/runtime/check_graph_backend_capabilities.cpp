#include "deepseek4/graph_backend_capabilities.h"
#include <cassert>
int main() {
    using luce::deepseek4::graph_backend_capabilities;
    assert(graph_backend_capabilities("HIP0").hip_backend);
    assert(graph_backend_capabilities("ROCm GPU").hip_backend);
    assert(!graph_backend_capabilities("CPU").hip_backend);
    assert(!graph_backend_capabilities("CUDA0").hip_backend);
    // Graph policy can be disabled without changing backend class identity.
    auto hip = graph_backend_capabilities("HIP0");
    hip.segmented_kv_default = false;
    assert(hip.hip_backend);
    assert(graph_backend_capabilities("HIP0").segmented_kv_default);
    assert(graph_backend_capabilities("ROCm GPU").segmented_kv_default);
    assert(!graph_backend_capabilities("CPU").segmented_kv_default);
    assert(!graph_backend_capabilities("CUDA0").segmented_kv_default);
    assert(!graph_backend_capabilities("").segmented_kv_default);
}
