#pragma once
#include "ggml-cuda-workspace.h"
#include "pool-sizing.h"
#include <mutex>
#include <new>
#include <utility>
#include <cassert>
#include <limits>
#include <array>
// Fixed-size binding metadata. No callback or driver operation runs under mutex.
class ggml_cuda_workspace_binding {
    mutable std::mutex mutex_;
    std::shared_ptr<ggml_cuda_workspace_provider> provider_;
    size_t outstanding_=0;
    std::array<size_t,4> counts_{}, bytes_{};
    void done(size_t bytes, ggml_cuda_workspace_kind kind) noexcept {std::lock_guard<std::mutex> lock(mutex_);assert(outstanding_);--outstanding_;--counts_[size_t(kind)];bytes_[size_t(kind)]-=bytes;}
    class tracked final : public ggml_cuda_workspace_reservation {
        ggml_cuda_workspace_binding *binding_;
        size_t bytes_;
        ggml_cuda_workspace_kind kind_;
        std::unique_ptr<ggml_cuda_workspace_reservation> inner_;
    public:
        tracked(ggml_cuda_workspace_binding *b,std::unique_ptr<ggml_cuda_workspace_reservation> p,size_t bytes,ggml_cuda_workspace_kind kind):binding_(b),bytes_(bytes),kind_(kind),inner_(std::move(p)){}
        ~tracked() override {inner_.reset();binding_->done(bytes_,kind_);}
        bool allows_locked_host_mapping() const noexcept override {return inner_->allows_locked_host_mapping();}
        void mark_materialized() noexcept override {inner_->mark_materialized();}
        void mark_materialized_device(bool charged) noexcept override {inner_->mark_materialized_device(charged);}
        void retire_after_physical_free() noexcept override {inner_->retire_after_physical_free();}
    };
public:
    struct LiveReservations { std::array<size_t,4> counts, bytes; };
    LiveReservations live_reservations() const {std::lock_guard<std::mutex> lock(mutex_);return {counts_,bytes_};}
    bool set(std::shared_ptr<ggml_cuda_workspace_provider> p) {
        std::shared_ptr<ggml_cuda_workspace_provider> old;
        {std::lock_guard<std::mutex> lock(mutex_);if(provider_==p)return true;if(outstanding_)return false;old=std::move(provider_);provider_=std::move(p);}
        return true; // destruction of old provider outside lock
    }
    bool clear_if(const std::shared_ptr<ggml_cuda_workspace_provider>&expected) {
        std::shared_ptr<ggml_cuda_workspace_provider>old;
        {std::lock_guard<std::mutex>lock(mutex_);if(provider_!=expected||outstanding_)return false;old=std::move(provider_);}
        return true;
    }
    std::shared_ptr<ggml_cuda_workspace_provider>provider_snapshot()const {std::lock_guard<std::mutex>lock(mutex_);return provider_;}
    bool attached() const {std::lock_guard<std::mutex> lock(mutex_);return bool(provider_);}
    size_t outstanding() const {std::lock_guard<std::mutex> lock(mutex_);return outstanding_;}
    std::unique_ptr<ggml_cuda_workspace_reservation> reserve(size_t bytes,ggml_cuda_workspace_kind kind) {
        if(!bytes)return {};
        std::shared_ptr<ggml_cuda_workspace_provider> p;
        {std::lock_guard<std::mutex> lock(mutex_);p=provider_;if(!p)return {};if(outstanding_==std::numeric_limits<size_t>::max())throw std::bad_alloc();++outstanding_;++counts_[size_t(kind)];bytes_[size_t(kind)]+=bytes;}
        try {
            auto inner=p->reserve(bytes,kind);if(!inner)throw std::bad_alloc();
            return std::unique_ptr<ggml_cuda_workspace_reservation>(new(p->metadata_owner(),p->metadata_resource()) tracked(this,std::move(inner),bytes,kind));
        }catch(...){done(bytes,kind);throw;}
    }
};
// Reusable STL metadata allocator: each allocation independently retains the
// provider/resource selected at allocation time, including across park/rebind.
template<class T>class ggml_cuda_workspace_allocator {
public:
    using value_type=T;
    ggml_cuda_workspace_binding*binding=nullptr;
    ggml_cuda_workspace_allocator()=default;
    explicit ggml_cuda_workspace_allocator(ggml_cuda_workspace_binding*b):binding(b){}
    template<class U>ggml_cuda_workspace_allocator(const ggml_cuda_workspace_allocator<U>&o):binding(o.binding){}
    T*allocate(size_t count){
        static_assert(alignof(T)<=alignof(std::max_align_t),"workspace metadata alignment");
        if(count>size_t(-1)/sizeof(T))throw std::bad_alloc();
        auto owner=binding?binding->provider_snapshot():nullptr;
        return static_cast<T*>(ggml_cuda_workspace_reservation::operator new(count*sizeof(T),owner?owner->metadata_owner():nullptr,owner?owner->metadata_resource():nullptr));
    }
    void deallocate(T*p,size_t)noexcept{ggml_cuda_workspace_reservation::operator delete(p);}
    template<class U>bool operator==(const ggml_cuda_workspace_allocator<U>&o)const noexcept{return binding==o.binding;}
    template<class U>bool operator!=(const ggml_cuda_workspace_allocator<U>&o)const noexcept{return !(*this==o);}
};
