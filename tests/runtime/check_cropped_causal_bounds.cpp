#include "ggml-cuda/ds4-causal.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
int main() {
    for (int window : {1, 8, 128})
        for (int position : {0, 1, 7, 127, 128, 3072})
            for (int prior = 0; prior <= std::min(position, window); ++prior)
                for (int ratio : {1, 2, 4}) {
                    const int tokens = window + 1;
                    const int compressed = (position + tokens) / ratio;
                    assert(ds4_causal_prior_rows_valid(prior, position, window));
                    for (int t = 0; t < tokens; ++t) {
                        const auto bounds = ds4_causal_visibility(t, tokens, prior + tokens,
                            compressed, window, position, ratio);
                        const int query_position = position + t;
                        for (int row = 0; row < prior + tokens; ++row) {
                            const int key_position = position - prior + row;
                            const bool explicit_visible = key_position <= query_position &&
                                key_position >= query_position - window + 1;
                            assert(explicit_visible == (row >= bounds.raw_first && row <= bounds.raw_last));
                        }
                        for (int row : {0, std::max(0, compressed - 1), compressed}) {
                            const int index = prior + tokens + row;
                            const bool explicit_visible = row < compressed &&
                                row < (query_position + 1) / ratio;
                            assert(explicit_visible == (index >= bounds.comp_first && index <= bounds.comp_last));
                        }
                    }
                }
    assert(!ds4_causal_prior_rows_valid(-1, 3072, 128));
    assert(!ds4_causal_prior_rows_valid(129, 3072, 128));
    assert(!ds4_causal_prior_rows_valid(2, 1, 128));
    assert(!ds4_causal_prior_rows_valid(0, -1, 128));
    std::puts("PASS chronological cropped causal bounds, ratios1/2/4 and all prior prefixes");
}
