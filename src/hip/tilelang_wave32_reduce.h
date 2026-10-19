// Local specialization for TileLang's wave64-only reduction helper.
// The caller's 128-thread reduction allocates a full shared workspace.
// gfx1151 shfl_xor(offset=32) cannot communicate between wave32 groups.
#include <hip/hip_runtime.h>
#include <tl_templates/hip/reduce.h>
#if defined(__gfx1151__)
namespace tl {
template <class Reducer>
struct AllReduce<Reducer, 64, 32, 0, 1, 0> {
  template <typename V>
  static __device__ V run(V value, V *workspace = nullptr) {
    __syncthreads();
    workspace[threadIdx.x] = value;
    __syncthreads();
    return Reducer()(value, workspace[threadIdx.x ^ 32]);
  }
};
}
#endif
