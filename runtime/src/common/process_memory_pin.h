#pragma once
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#if defined(__linux__)
#include <sys/mman.h>
#include <sys/resource.h>
#endif
namespace luce::common {
// Dedicated server policy: lock ordinary process pages on first use, without
// populating huge untouched GPU VA reservations. Required before model/GPU init.
inline void pin_process_memory() {
#if defined(__linux__)
    rlimit limit{};
    if (getrlimit(RLIMIT_MEMLOCK,&limit) || limit.rlim_cur != RLIM_INFINITY)
        throw std::runtime_error("process pinning requires unlimited RLIMIT_MEMLOCK before model load");
    if (mlockall(MCL_CURRENT|MCL_FUTURE|MCL_ONFAULT))
        throw std::runtime_error(std::string("process on-fault pinning failed: ")+std::strerror(errno));
    std::fprintf(stderr,"[process-memory-pin] current=1 future=1 onfault=1 memlock=unlimited readonly_sources_excluded=1\n");
#endif
}
// ONLY for a fresh, exclusively owned, read-only source-file mmap, immediately
// after mmap and BEFORE any payload access or explicit per-tensor mlock. Such
// file-cache pages are reclaimable input, not another admitted model copy.
inline bool exclude_fresh_source_mapping_from_pin(void *address,size_t bytes) {
#if defined(__linux__)
    return ::munlock(address,bytes)==0;
#else
    (void)address;(void)bytes;return true;
#endif
}
}
