#pragma once
#include <array>
#include <exception>
#include <cstddef>
#include <cstdint>
#include <memory_resource>
#include <mutex>
#include <new>
namespace luce::common {
// Six cached signature vectors, each with one current allocation. Metadata is
// fixed outside the payload: even one full-capacity signature fits the slab.
class FixedSignatureResource final : public std::pmr::memory_resource {
    struct Span {size_t offset=0,bytes=0;};
    std::array<Span,6> spans_{};
    unsigned char *base_;size_t capacity_;std::mutex mutex_;
    void *do_allocate(size_t bytes,size_t alignment) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if(!bytes||bytes>capacity_||!alignment||(alignment&(alignment-1)))throw std::bad_alloc();
        Span *empty=nullptr;for(auto &span:spans_)if(!span.bytes){empty=&span;break;}
        if(!empty)throw std::bad_alloc();
        size_t offset=0;
        for(size_t pass=0;pass<=spans_.size();++pass){
            const auto address=reinterpret_cast<uintptr_t>(base_)+offset;
            if(address>UINTPTR_MAX-(alignment-1))throw std::bad_alloc();
            offset=((address+alignment-1)&~uintptr_t(alignment-1))-reinterpret_cast<uintptr_t>(base_);
            if(offset>capacity_||bytes>capacity_-offset)throw std::bad_alloc();
            bool overlap=false;
            for(const auto &span:spans_)if(span.bytes&&offset<span.offset+span.bytes&&span.offset<offset+bytes){
                offset=span.offset+span.bytes;overlap=true;break;
            }
            if(!overlap){*empty={offset,bytes};return base_+offset;}
        }
        throw std::bad_alloc();
    }
    void do_deallocate(void *p,size_t bytes,size_t) override {
        std::lock_guard<std::mutex> lock(mutex_);
        for(auto &span:spans_)if(span.bytes&&base_+span.offset==p){
            if(span.bytes!=bytes)std::terminate();span={};return;
        }
        std::terminate();
    }
    bool do_is_equal(const std::pmr::memory_resource &other)const noexcept override{return this==&other;}
public:
    bool empty(){std::lock_guard<std::mutex> lock(mutex_);for(const auto &span:spans_)if(span.bytes)return false;return true;}
    FixedSignatureResource(void *base,size_t bytes):base_(static_cast<unsigned char*>(base)),capacity_(bytes){
        if(!base||!bytes)throw std::bad_alloc();
    }
};
}
