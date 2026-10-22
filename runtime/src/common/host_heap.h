#pragma once
#include <cstdlib>

#if defined(__GLIBC__)
#include <malloc.h>
#endif

namespace luce::common {
// Metadata preparation can leave freed parser/graph allocations in libc's
// arenas. At a quiescent admission boundary return those unused pages to the
// host before measuring physical headroom. This creates no accounting credit,
// touches no live allocation, and must not run on an inference hot path.
inline bool release_unused_host_heap() noexcept {
#if defined(__GLIBC__)
    return ::malloc_trim(0) != 0;
#else
    return false;
#endif
}
} // namespace luce::common
