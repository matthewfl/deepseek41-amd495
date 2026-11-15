#include "common/cold_pair_queue.h"
#include <cassert>
#include <deque>
struct Key {int layer,expert;};
int main() {
    std::deque<Key> queue;
    for(int i=0;i<30;++i)queue.push_back({9,i});
    queue.push_back({2,7});queue.push_back({2,6});
    // Thirty unrelated retrying victims cannot hide either unfinished sibling.
    for(int expert:{7,6}) {
        const auto index=luce::common::cold_pair_queue_index(queue,2,6);
        assert(queue[index].expert==expert);
        queue.erase(queue.begin()+index);
        queue.push_front({9,99}); // unrelated capacity retry
    }
    assert(luce::common::cold_pair_queue_index(queue,2,6)==0);
    assert(luce::common::cold_pair_queue_index(queue,-1,-1)==0);
    assert(queue.front().expert==99); // ordinary FIFO resumes unchanged
    std::deque<Key> empty;
    assert(luce::common::cold_pair_queue_index(empty,2,6)==0);
    // Pair matching includes its layer, and selects only the two members.
    std::deque<Key> adjacent{{3,6},{2,8},{2,7},{2,6}};
    assert(luce::common::cold_pair_queue_index(adjacent,2,6)==2);
}
