#pragma once
#include "pool-sizing.h"
#include <map>
#include <memory_resource>
#include <stdexcept>

// CPU-only lifetime planner. Physical storage and stream fencing belong to the
// caller; all offsets/charges fit the EXISTING producer-derived pool budget.
class ggml_cuda_two_region_plan {
public:
    enum class lifetime { transient, retained };
    struct allocation { size_t offset, bytes; };
private:
    struct record { size_t bytes; lifetime kind; };
    std::pmr::map<size_t, record> live;
    size_t capacity, transient_limit=0, retained_limit=0;
    size_t transient_bump=0, retained_bump=0, transient_count=0, retained_count=0;
public:
    explicit ggml_cuda_two_region_plan(size_t cap, std::pmr::memory_resource * resource=nullptr)
        : live(resource ? resource : std::pmr::get_default_resource()), capacity(cap) {}
    struct state { size_t transient_limit, retained_limit, transient_bump, retained_bump, owners; };
    state snapshot() const { return {transient_limit,retained_limit,transient_bump,retained_bump,live.size()}; }
    bool empty() const { return live.empty(); }
    size_t active_count() const { return live.size(); }
    void begin_graph(size_t transient, size_t retained) {
        if (!empty()) throw std::logic_error("arena graph boundary has live owners");
        if (transient>capacity || retained>capacity-transient)
            throw std::bad_alloc();
        if (transient%4096 || retained%4096)
            throw std::invalid_argument("arena regions require producer page alignment");
        transient_limit=transient; retained_limit=retained;
        transient_bump=retained_bump=transient_count=retained_count=0;
    }
    allocation allocate(size_t request, lifetime kind) {
        if (!request) throw std::bad_alloc();
        const size_t bytes=ggml_cuda_pool_cold_charge(request);
        auto & bump=kind==lifetime::retained ? retained_bump : transient_bump;
        const size_t limit=kind==lifetime::retained ? retained_limit : transient_limit;
        if (bump>limit || bytes>limit-bump) throw std::bad_alloc();
        const size_t offset=(kind==lifetime::retained ? transient_limit : 0)+bump;
        // Insert first: metadata failure must not lose a region/owner.
        if (!live.emplace(offset,record{bytes,kind}).second)
            throw std::logic_error("arena allocation overlaps live owner");
        bump+=bytes;
        ++(kind==lifetime::retained ? retained_count : transient_count);
        return {offset,bytes};
    }
    void release(size_t offset, size_t bytes) {
        auto it=live.find(offset);
        if (it==live.end() || it->second.bytes!=bytes)
            throw std::logic_error("arena free does not match live owner");
        const auto kind=it->second.kind;
        live.erase(it);
        auto & count=kind==lifetime::retained ? retained_count : transient_count;
        if (!count) throw std::logic_error("arena owner count underflow");
        --count;
        // Transient owners are stream-local and cannot escape their operation.
        // Retained bytes NEVER reset here: only next graph after memo clear.
        if (kind==lifetime::transient) {
            if(!count) transient_bump=0;
            else {
                // Reclaim a retired tail beneath a still-live outer owner.
                // Grouped MXFP8 retains its packed input across many serial
                // BLAS calls; their nested temporaries free in reverse order.
                // Keeping the old high-water bump until the outer owner frees
                // would incorrectly charge every iteration instead of the
                // producer's maximum concurrently live group. Interior holes
                // remain unavailable until every later owner also retires.
                auto tail=live.lower_bound(transient_limit);
                if(tail==live.begin())throw std::logic_error("missing transient owner");
                --tail;
                transient_bump=tail->first+tail->second.bytes;
            }
        }
    }
};
