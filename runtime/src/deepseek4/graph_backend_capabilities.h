#pragma once
#include <string_view>
namespace luce::deepseek4 {
// Backend class facts are separate from graph policy/environment switches.
struct GraphBackendCapabilities {
    bool segmented_kv_default = false;
};
inline GraphBackendCapabilities graph_backend_capabilities(std::string_view name) {
    return {name.find("HIP") != std::string_view::npos ||
            name.find("ROCm") != std::string_view::npos};
}
} // namespace luce::deepseek4
