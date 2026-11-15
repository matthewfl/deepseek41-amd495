#pragma once
#include <cstddef>
namespace luce::common {
// Keep an unfinished original pair ahead of unrelated pressure work. Within
// that pair, preserve FIFO order; with no queued sibling, preserve all FIFO.
template<class Queue> size_t cold_pair_queue_index(const Queue &queue,int layer,int first) {
    if(layer>=0 && first>=0)for(size_t i=0;i<queue.size();++i)
        if(queue[i].layer==layer && (queue[i].expert==first || queue[i].expert==first+1))return i;
    return 0;
}
}
