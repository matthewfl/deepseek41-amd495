#include "ggml-cuda-workspace.h"
#include <cassert>
#include <cstdio>
#include <limits>
int main() {
    constexpr size_t page=4096;
    assert(ggml_cuda_eager_pool_resize_allowed(4*page,4*page,8*page,0,false));
    assert(ggml_cuda_eager_pool_resize_allowed(8*page,8*page,page,0,false));
    assert(!ggml_cuda_eager_pool_resize_allowed(8*page,4*page,page,0,false));
    assert(!ggml_cuda_eager_pool_resize_allowed(0,0,page,0,false));
    assert(!ggml_cuda_eager_pool_resize_allowed(page,page,0,0,false));
    assert(!ggml_cuda_eager_pool_resize_allowed(page,page,page+1,0,false));
    // Both growing and shrinking reject a retained allocation. An empty arena
    // graph scope also rejects, before its next kernel can borrow old backing.
    for(size_t target:{page,8*page}) {
        assert(!ggml_cuda_eager_pool_resize_allowed(4*page,4*page,target,page,false));
        assert(!ggml_cuda_eager_pool_resize_allowed(4*page,4*page,target,0,true));
    }
    assert(!ggml_cuda_eager_pool_resize_allowed(page,page,std::numeric_limits<size_t>::max(),0,false));
    puts("PASS eager-pool resize guards: grow/shrink, stale limit, live allocation and graph scope");
}
