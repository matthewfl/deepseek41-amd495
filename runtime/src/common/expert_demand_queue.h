// Counted exceptional-path demands. The catalog owns synchronization; this
// bounded roster allocates once before serving, never on each token.
#pragma once
#include <cstdint>
#include <limits>
#include <memory_resource>
#include <stdexcept>
#include <vector>

namespace luce::common {
class ExpertDemandQueue {
    struct Entry { uint32_t waiters = 0; uint64_t order = 0; };
    std::pmr::vector<Entry> entries_;
    uint64_t sequence_ = 0;
public:
    explicit ExpertDemandQueue(std::pmr::memory_resource *resource) : entries_(resource) {}
    void initialize(size_t groups) {
        if (!entries_.empty() || !groups)
            throw std::logic_error("invalid demand roster initialization");
        entries_.resize(groups);
    }
    void request(size_t group) {
        auto &entry = entries_.at(group);
        if (entry.waiters == std::numeric_limits<uint32_t>::max())
            throw std::overflow_error("expert demand waiter overflow");
        if (!entry.waiters)
            entry.order = ++sequence_;
        ++entry.waiters;
    }
    void release(size_t group) noexcept { --entries_[group].waiters; }
    bool requested(size_t group) const noexcept { return entries_[group].waiters != 0; }
    template<class Missing> size_t next(Missing &&missing) const {
        size_t selected = entries_.size();
        uint64_t oldest = UINT64_MAX;
        for (size_t i = 0; i < entries_.size(); ++i)
            if (entries_[i].waiters && entries_[i].order < oldest && missing(i)) {
                oldest = entries_[i].order;
                selected = i;
            }
        return selected;
    }
    size_t size() const noexcept { return entries_.size(); }
};
} // namespace luce::common
