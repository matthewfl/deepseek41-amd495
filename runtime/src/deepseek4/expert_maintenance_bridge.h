#pragma once
// C++17-safe loader interface; implementation/quantizer use C++20.
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
namespace ds41_official {
class Index;
}
namespace luce::deepseek4 {
class AdaptiveMixedRegistry;
namespace maintenance {
struct IncumbentPart {
  int type = 0;
  size_t rows = 0, cols = 0, bytes = 0;
  // data is CPU-readable only. Device-only VMM must supply read instead.
  const void *data = nullptr;
  std::function<void(void *, size_t)> read;
};
struct IncumbentLease {
  std::array<IncumbentPart, 3> parts;
  // Strong lease over ALL three source payloads/groups, not a no-op marker.
  std::shared_ptr<const void> owner;
  uint64_t version = 0;
};
using IncumbentProvider = std::function<IncumbentLease(int layer, int expert)>;
void configure_expert_maintenance(AdaptiveMixedRegistry &,
                                  std::shared_ptr<const ds41_official::Index>,
                                  IncumbentProvider,
                                  std::string sidecar_directory,
                                  float clamp = 10.f);
} // namespace maintenance
} // namespace luce::deepseek4
