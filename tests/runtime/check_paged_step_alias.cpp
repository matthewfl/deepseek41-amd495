#include "deepseek4/paged_step_alias.h"
#include <array>
#include <cassert>
#include <random>
using namespace luce::common;
int main() {
    const int64_t positions[]{2450,2450};
    const int32_t slots[]{0,1};
    std::array<int32_t,40> tables{};
    for(int row=0;row<2;++row)for(int page=0;page<19;++page)tables[row*20+page]=page;
    tables[19]=19;tables[39]=20;
    assert(paged_step_aliases_valid(21,128,positions,slots,2,tables.data(),20));
    tables[39]=19; // Two writers may never share a tail.
    assert(!paged_step_aliases_valid(21,128,positions,slots,2,tables.data(),20));
    tables[39]=20;tables[0]=20; // Reader appears before the other slot's writer.
    assert(!paged_step_aliases_valid(21,128,positions,slots,2,tables.data(),20));
    tables[0]=0;tables[20]=19; // Reverse order: later reader of the first writer.
    assert(!paged_step_aliases_valid(21,128,positions,slots,2,tables.data(),20));
    tables[20]=1; // Read-only alias at different logical coordinates is invalid.
    assert(!paged_step_aliases_valid(21,128,positions,slots,2,tables.data(),20));
    tables[20]=0;
    const int64_t consecutive[]{255,256};const int32_t same_slot[]{0,0};
    const int32_t same_tables[]{0,1,2,0,1,2};
    assert(paged_step_aliases_valid(3,128,consecutive,same_slot,2,same_tables,3));
    const int64_t padded_positions[]{255,-1};const int32_t padded_slots[]{0,-1};
    assert(paged_step_aliases_valid(3,128,padded_positions,padded_slots,2,same_tables,3));
    tables[39]=21;
    assert(!paged_step_aliases_valid(21,128,positions,slots,2,tables.data(),20));

    std::mt19937 random(641192);
    for(int trial=0;trial<1000;++trial) {
        const uint32_t count=2+random()%3,stride=2+random()%31,shared=random()%(stride-1);
        std::vector<int64_t> at(count);
        std::vector<int32_t> owners(count),maps(count*stride,-1);
        int32_t next=int32_t(shared);
        for(uint32_t row=0;row<count;++row) {
            owners[row]=int32_t(row);
            const uint32_t last=shared+random()%(stride-shared);
            at[row]=int64_t(last)*128+random()%128;
            for(uint32_t page=0;page<=last;++page)
                maps[row*stride+page]=page<shared?int32_t(page):next++;
        }
        assert(paged_step_aliases_valid(uint32_t(next),128,at.data(),owners.data(),count,maps.data(),stride));
        const auto first_tail=size_t(at[0]/128),second_tail=stride+size_t(at[1]/128);
        maps[second_tail]=maps[first_tail];
        assert(!paged_step_aliases_valid(uint32_t(next),128,at.data(),owners.data(),count,maps.data(),stride));
    }
}
