#include "common/concurrency/prefix_store.h"
#include <cassert>
#include <vector>
using luce::common::delivered_completion_prefix_tokens;
int main() {
    const std::vector<int32_t> consumed{1, 2, 3, 4, 5, 6};
    // The seventh output is emitted but remains pending, so only six rows
    // can be retained without a new model invocation.
    assert(delivered_completion_prefix_tokens(6, 3, consumed, {1,2,3,4,5,6,7}) == 6);
    assert(delivered_completion_prefix_tokens(6, 3, consumed, consumed) == 6);
    // A stop in a verified burst cannot publish later, undelivered rows.
    assert(delivered_completion_prefix_tokens(6, 3, consumed, {1,2,3,4}) == 0);
    // Token replacement (budget/grammar), including at the same length.
    assert(delivered_completion_prefix_tokens(6, 3, consumed, {1,2,3,4,9,6}) == 0);
    assert(delivered_completion_prefix_tokens(3, 3, consumed, consumed) == 0);
    assert(delivered_completion_prefix_tokens(7, 3, consumed, consumed) == 0);
    assert(delivered_completion_prefix_tokens(-1, 3, consumed, consumed) == 0);
}
