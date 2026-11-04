#pragma once
// Diagnostic-only seed for an otherwise idle, freshly initialized paged cache.
// This creates valid ownership/addressing, not a model-produced prefix.
#include "deepseek4/deepseek4_internal.h"
#include "common/concurrency/paged_kv_pool.h"
#include "ggml-cuda/ds41-sample-layout.h"
#include <algorithm>
#include <array>
#include <stdexcept>
#include <vector>

namespace ds41_bench {
class SyntheticPagedSeed {
    ggml_backend_t backend_;
    luce::common::DeepSeek4PagedCache &cache_;
    std::array<luce::common::PagedKvSequenceHandle,4> handles_{};
    size_t acquired_=0;
    std::array<uint32_t,4> frontier_{};
    std::array<uint32_t,4> limit_{};
    void update_table(size_t lane) {
        luce::common::PagedKvSequenceSnapshot snapshot;
        if(cache_.pool->sequence(handles_[lane],snapshot)!=luce::common::PagedKvStatus::Ok)
            throw std::runtime_error("synthetic seed lost its pool handle");
        const auto stride=cache_.plan.max_blocks_per_sequence;
        if(snapshot.block_table.size()>stride||snapshot.kv_seq_len!=frontier_[lane])
            throw std::runtime_error("synthetic seed pool frontier mismatch");
        std::fill_n(tables.data()+lane*stride,stride,-1);
        std::copy(snapshot.block_table.begin(),snapshot.block_table.end(),tables.begin()+lane*stride);
    }
    void release() noexcept {
        if(acquired_)ggml_backend_synchronize(backend_);
        while(acquired_)cache_.pool->release(handles_[--acquired_]);
    }
public:
    std::vector<int32_t> tables;
    std::array<int32_t,4> slots{},tokens{};
    std::array<int64_t,4> positions{};
    std::array<ds41_sample_row,4> rows{};
    SyntheticPagedSeed(ggml_backend_t backend,luce::common::DeepSeek4PagedCache &cache,
                       int vocabulary,int initial_position,int rounds)
        :backend_(backend),cache_(cache) {
        if(!backend||!cache.buf||!cache.pool||cache.plan.slots!=4||
           cache.pool->active_sequence_count()!=0||cache.engram_tokens.size()!=4||
           vocabulary<8||initial_position<1||rounds<1||
           uint64_t(initial_position)+uint64_t(rounds)>cache.plan.max_ctx)
            throw std::invalid_argument("unsafe synthetic paged seed geometry/ownership");
        // Only this diagnostic owns the idle cache. No model weights are reset.
        ggml_backend_buffer_clear(cache.buf,0);
        for(auto &history:cache.engram_tokens)history.reset();
        tables.assign(size_t(4)*cache.plan.max_blocks_per_sequence,-1);
        try {
            for(size_t lane=0;lane<4;++lane) {
                const auto request=uint64_t(0x53594e5400000000ULL+lane+1);
                const auto status=cache.pool->acquire_reserved(request,uint32_t(initial_position)+uint32_t(rounds),handles_[lane]);
                if(status!=luce::common::PagedKvStatus::Ok)
                    throw std::runtime_error("synthetic seed could not reserve exclusive pages");
                ++acquired_;
                if(handles_[lane].slot!=lane)
                    throw std::runtime_error("synthetic seed requires an empty four-slot pool");
                slots[lane]=int32_t(handles_[lane].slot);tokens[lane]=int32_t(4+lane);
                auto appended=cache.pool->append(handles_[lane],uint32_t(initial_position),true);
                if(!appended)throw std::runtime_error("synthetic prefix pool append failed");
                frontier_[lane]=uint32_t(initial_position);
                limit_[lane]=uint32_t(initial_position)+uint32_t(rounds);
                rows[lane]={request,uint64_t(initial_position),handles_[lane].generation,1};
                for(int pos=std::max(0,initial_position-luce::common::DeepSeek4EngramTokens::kSize);
                    pos<initial_position;++pos)cache.engram_tokens[lane].put(pos,tokens[lane]);
                update_table(lane);
            }
        } catch(...) {release();throw;}
    }
    SyntheticPagedSeed(const SyntheticPagedSeed &)=delete;
    ~SyntheticPagedSeed(){release();}
    void append_lane(size_t lane) {
        if(lane>=4||frontier_[lane]>=limit_[lane])
            throw std::runtime_error("synthetic decode append exceeds its private reservation");
        positions[lane]=frontier_[lane];rows[lane].position=frontier_[lane];
        auto appended=cache_.pool->append(handles_[lane],1,true);
        if(!appended||appended.first.logical_position!=frontier_[lane]||
           !cache_.pool->write_range_is_private(handles_[lane],frontier_[lane],1))
            throw std::runtime_error("synthetic decode pool append failed");
        ++frontier_[lane];update_table(lane);
    }
};
} // namespace ds41_bench
