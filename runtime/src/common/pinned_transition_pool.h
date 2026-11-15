#pragma once
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>
namespace luce::common {
// Physically prefunded cold-only backing. Logical aliases never charge the
// ordinary expert budget. Returning an alias only returns its slot; all actual
// frees run on the pool's retirement worker.
class PinnedTransitionPool : public std::enable_shared_from_this<PinnedTransitionPool> {
public:
    struct Geometry { size_t source=0,scratch=0,output=0,max_outputs=32768; };
    struct Allocator { std::function<void*(size_t)> allocate; std::function<void(void*,size_t)> free; };
    enum class Role { source,scratch,output };
    struct Lease {
        std::shared_ptr<PinnedTransitionPool> pool;
        size_t slot;
        void *data() const { return pool->slots_[slot].data; }
        ~Lease() { pool->release(slot); }
        Lease(std::shared_ptr<PinnedTransitionPool> p,size_t s):pool(std::move(p)),slot(s){}
        Lease(const Lease&)=delete;
    };
private:
    struct Slot { void *data; size_t bytes; Role role; bool leased=false; };
    Geometry geometry_; Allocator allocator_;
    mutable std::mutex mutex_; std::condition_variable wake_;
    std::vector<Slot> slots_; std::thread worker_;
    bool stopping_=false; uint64_t physical_=0,credit_=0,reclaimed_=0;
    size_t outputs_=0;
    PinnedTransitionPool(Geometry g,Allocator a):geometry_(g),allocator_(std::move(a)) {
        if(!g.source||!g.scratch||!g.output||g.max_outputs<2||g.max_outputs>65536||!allocator_.allocate||!allocator_.free)
            throw std::invalid_argument("invalid transition pool geometry");
        slots_.reserve(g.max_outputs+2);
    }
    void append(size_t bytes,Role role) {
        if(bytes>UINT64_MAX-physical_)throw std::overflow_error("transition pool footprint overflow");
        void *p=allocator_.allocate(bytes);if(!p)throw std::bad_alloc();
        size_t vacant=0;while(vacant<slots_.size()&&slots_[vacant].data)++vacant;
        if(vacant<slots_.size())slots_[vacant]={p,bytes,role,false};
        else slots_.push_back({p,bytes,role,false});physical_+=bytes;
        if(role==Role::output)++outputs_;
    }
    void release(size_t slot) noexcept {
        std::lock_guard<std::mutex> lock(mutex_);slots_[slot].leased=false;wake_.notify_one();
    }
    bool healthy_=true;
    size_t excess_free_locked()const {
        size_t n=0;for(const auto&s:slots_)if(s.data&&s.role==Role::output&&!s.leased)++n;
        return n>2?n-2:0;
    }
    void retire_worker() noexcept {
        std::unique_lock<std::mutex> lock(mutex_);
        for(;;) {
            wake_.wait(lock,[&]{return stopping_||excess_free_locked();});
            if(stopping_)break;
            size_t i=0;while(i<slots_.size()&&!(slots_[i].data&&slots_[i].role==Role::output&&!slots_[i].leased))++i;
            auto &slot=slots_[i];slot.leased=true;const auto data=slot.data;const auto bytes=slot.bytes;
            lock.unlock();bool freed=true;try{allocator_.free(data,bytes);}catch(...){freed=false;}lock.lock();
            if(freed){slot.data=nullptr;slot.leased=false;physical_-=bytes;credit_+=bytes;--outputs_;}
            else {healthy_=false;slot.leased=true;} // charged, unusable, never credited
        }
        lock.unlock();
        for(auto &slot:slots_)if(slot.data)try{allocator_.free(slot.data,slot.bytes);}catch(...){}
    }

public:
    static std::shared_ptr<PinnedTransitionPool> create(Geometry g,Allocator a) {
        auto p=std::shared_ptr<PinnedTransitionPool>(new PinnedTransitionPool(g,std::move(a)));
        // Startup failure teardown also uses the worker, including partial creation.
        p->worker_=std::thread([raw=p.get()]{raw->retire_worker();});
        {std::lock_guard<std::mutex> lock(p->mutex_);
        p->append(g.source,Role::source);p->append(g.scratch,Role::scratch);
        p->append(g.output,Role::output);p->append(g.output,Role::output);}
        return p;
    }
    static std::shared_ptr<PinnedTransitionPool> create(Geometry,int device);
    ~PinnedTransitionPool() {
        {std::lock_guard<std::mutex> lock(mutex_);stopping_=true;}
        wake_.notify_one();if(worker_.joinable())worker_.join();
    }
    std::shared_ptr<Lease> borrow(Role role,size_t exact_bytes) {
        std::lock_guard<std::mutex> lock(mutex_);
        if(!healthy_)return {};
        const size_t expected=role==Role::source?geometry_.source:role==Role::scratch?geometry_.scratch:geometry_.output;
        if(exact_bytes!=expected)throw std::logic_error("transition pool allocation geometry mismatch");
        for(size_t i=0;i<slots_.size();++i)if(slots_[i].data&&slots_[i].role==role&&!slots_[i].leased) {
            auto lease=std::make_shared<Lease>(shared_from_this(),i);
            slots_[i].leased=true;return lease;
        }
        return {};
    }
    // Cumulative catalog-success watermark: repeated observations and pressure
    // episode changes can never grant the same actual release twice.
    void credit_reclaimed(uint64_t cumulative) {
        std::lock_guard<std::mutex> lock(mutex_);
        if(cumulative<reclaimed_)throw std::logic_error("transition reclaim watermark regressed");
        const auto delta=cumulative-reclaimed_;
        if(delta>UINT64_MAX-credit_)throw std::overflow_error("transition reclaim credit overflow");
        credit_+=delta;reclaimed_=cumulative;
    }
    bool replenish_consumed_outputs(bool allowed=true) {
        if(!allowed)return false;
        std::lock_guard<std::mutex> lock(mutex_);
        if(!healthy_)return false;
        size_t free=0;for(const auto &s:slots_)if(s.data&&s.role==Role::output&&!s.leased)++free;
        while(free<2) {
            if(outputs_>=geometry_.max_outputs||credit_<geometry_.output)return false;
            try{append(geometry_.output,Role::output);}catch(...){return false;}
            credit_-=geometry_.output;++free;
        }
        return true;
    }
    uint64_t physical_bytes()const {std::lock_guard<std::mutex> lock(mutex_);return physical_;}
    uint64_t credit_bytes()const {std::lock_guard<std::mutex> lock(mutex_);return credit_;}
    size_t free_outputs()const {std::lock_guard<std::mutex> lock(mutex_);size_t n=0;for(const auto&s:slots_)if(s.data&&s.role==Role::output&&!s.leased)++n;return n;}
    struct Stats { uint64_t physical_bytes=0,credit_bytes=0,reclaimed_bytes=0,leased_output_bytes=0,leased_bytes=0,spent_credit_bytes=0;size_t free_outputs=0;bool source_leased=false,scratch_leased=false;bool healthy=true; };
    Stats stats()const {std::lock_guard<std::mutex> lock(mutex_);Stats s;s.physical_bytes=physical_;s.credit_bytes=credit_;s.reclaimed_bytes=reclaimed_;s.healthy=healthy_;s.spent_credit_bytes=reclaimed_-credit_;for(const auto &slot:slots_)if(slot.data){if(slot.leased){s.leased_bytes+=slot.bytes;if(slot.role==Role::source)s.source_leased=true;if(slot.role==Role::scratch)s.scratch_leased=true;}if(slot.role==Role::output){if(slot.leased)s.leased_output_bytes+=slot.bytes;else ++s.free_outputs;}}return s;}
    uint64_t startup_bytes()const {return uint64_t(geometry_.source)+geometry_.scratch+2*uint64_t(geometry_.output);}
};
}
