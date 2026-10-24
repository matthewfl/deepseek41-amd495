#pragma once
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>
#include <utility>
namespace luce::common {
// Within-build aliases only. An owner identifies one immutable lane-map vector
// freshly constructed from this invocation's validated page table/positions.
struct PagedGatherInputRange {const void *owner;int64_t raw,comp,raw_count,comp_count;};
class PagedGatherInputRanges {
    std::vector<PagedGatherInputRange> ranges_;
    int64_t total_=0;
public:
    PagedGatherInputRange add(const void *owner,int64_t raw,int64_t comp) {
        if(!owner||raw<0||comp<0||raw>INT64_MAX-comp||total_>INT64_MAX-raw-comp)
            throw std::invalid_argument("invalid shared paged map span");
        for(const auto&r:ranges_)if(r.owner==owner){
            if(r.raw_count!=raw||r.comp_count!=comp)throw std::logic_error("shared map geometry changed");
            return r;
        }
        PagedGatherInputRange r{owner,total_,total_+raw,raw,comp};
        total_+=raw+comp;ranges_.push_back(r);return r;
    }
    int64_t total()const{return total_;}
};
class PagedGatherFilledSpans {
    std::vector<std::pair<int64_t,int64_t>> spans_;
public:
    bool first(int64_t offset,int64_t count) {
        if(offset<0||count<0)throw std::invalid_argument("invalid shared map upload span");
        for(const auto&s:spans_)if(s.first==offset){
            if(s.second!=count)throw std::logic_error("shared upload span geometry changed");
            return false;
        }
        spans_.emplace_back(offset,count);return true;
    }
};
}
