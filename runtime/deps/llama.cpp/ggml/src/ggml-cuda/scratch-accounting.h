#pragma once
#include "ggml-cuda.h"
#include <mutex>
#include <new>
#include <limits>
#include <cassert>
// Fixed-size CPU metadata; no per-allocation map/heap fallback.
class ggml_cuda_scratch_accounting {
    mutable std::mutex mutex_;
    ggml_cuda_scratch_stats stats_ = {0,0,0,0,0,0,0,std::numeric_limits<size_t>::max()};
public:
    bool set_limit(size_t limit) {
        std::lock_guard<std::mutex> lock(mutex_);
        if(stats_.physical>limit)return false;
        stats_.limit=limit;return true;
    }
    void reserve(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        if(bytes>stats_.limit-stats_.physical) { stats_.rejected=bytes;throw std::bad_alloc(); }
        stats_.physical+=bytes;stats_.allocated+=bytes;
        if(stats_.physical>stats_.peak_physical)stats_.peak_physical=stats_.physical;
    }
    void release(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        assert(bytes<=stats_.physical);stats_.physical-=bytes;stats_.released+=bytes;
    }
    void acquire(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        assert(bytes<=stats_.physical-stats_.in_use);stats_.in_use+=bytes;
    }
    void retire(size_t bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        assert(bytes<=stats_.in_use);stats_.in_use-=bytes;
    }
    ggml_cuda_scratch_stats snapshot() const {
        std::lock_guard<std::mutex> lock(mutex_);
        auto s=stats_;s.cached=s.physical-s.in_use;return s;
    }
};
