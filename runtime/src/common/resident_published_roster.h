#pragma once
#include <cstdint>
#include <memory>
#include <memory_resource>
#include <vector>
namespace luce::common {
// Invocation ownership only: never writes the live roster, journals or policy.
// The caller discards a partially built object when add_layer returns false.
struct ResidentPublishedRoster {
    struct LayerEpoch { int layer; uint64_t epoch; const void *pointers,*formats; };
    std::pmr::vector<std::shared_ptr<const void>> owned;
    std::pmr::vector<LayerEpoch> epochs;
    explicit ResidentPublishedRoster(std::pmr::memory_resource *memory)
        : owned(memory), epochs(memory) {}
    template<class Versions,class Cancelled>
    bool add_layer(int layer,uint64_t epoch,const void *pointers,const void *formats,
                   const Versions &active,const Cancelled &cancelled) {
        if (cancelled()) return false;
        epochs.push_back({layer,epoch,pointers,formats});
        for (const auto &version : active) {
            if (cancelled()) return false;
            if (version.storage) owned.emplace_back(version.storage);
        }
        return !cancelled();
    }
};
} // namespace luce::common
