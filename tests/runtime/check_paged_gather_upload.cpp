#include "deepseek4/paged_gather_upload.h"
#include <array>
#include <cassert>
#include <cstdio>
using namespace luce::common;
int main() {
    std::array<int32_t, 130> retained;
    std::vector<int64_t> history;
    for (int i = 0; i < 127; ++i) history.push_back((i + 19) % 256);
    for (int iteration = 0; iteration < 32; ++iteration) {
        retained.fill(1000000 + iteration); // old compressed IDs, invalid in raw[256]
        assert(fill_paged_gather_indices({retained.data() + 1, 128}, history));
        assert(retained[0] == 1000000 + iteration && retained[129] == 1000000 + iteration);
        for (int i = 0; i < 127; ++i) assert(retained[size_t(i) + 1] == history[size_t(i)]);
        assert(retained[128] == 0); // read by GET_ROWS before SET_ROWS
        assert(fill_paged_gather_indices({retained.data() + 1, 1}, {}));
        assert(retained[1] == 0); // empty dependent-raw/compressed/index dummy
        assert(fill_paged_gather_indices({retained.data() + 1, 127}, history));
    }
    assert(!fill_paged_gather_indices({retained.data(), 1}, history));
    assert(!fill_paged_gather_indices({retained.data(), 1}, {-1}));
    assert(!fill_paged_gather_indices({retained.data(), 1}, {int64_t(INT32_MAX) + 1}));
    std::puts("PASS poisoned retained gather tails, empty dummies, bounds and exact history");
}
