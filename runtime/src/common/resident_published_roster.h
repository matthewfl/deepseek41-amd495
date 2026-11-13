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
    // Additional ready representations can be used by compact requests in the
    // same invocation. They must survive replacement even when not active in
    // the full-model roster; shared payloads need only one additional owner.
    template<class Versions,class Cancelled>
    bool retain_alternates(const Versions &active,const Versions &alternate,
                           const Cancelled &cancelled) {
        if (active.size()!=alternate.size()) return false;
        for (std::size_t i=0;i<active.size();++i) {
            if (cancelled()) return false;
            if (alternate[i].storage && alternate[i].storage!=active[i].storage)
                owned.emplace_back(alternate[i].storage);
        }
        return !cancelled();
    }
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
