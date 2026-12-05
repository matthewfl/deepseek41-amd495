#include "platform_io.h"
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <vector>
#include <stdexcept>
#include <new>
#include <limits>
#if defined(LUCE_HAVE_LIBURING) && defined(__linux__)
#include <liburing.h>
#endif
namespace luce::common {
struct BatchReadScratch::Impl {
#if defined(LUCE_HAVE_LIBURING) && defined(__linux__)
    io_uring ring{};
    iovec buffers[256]{};
    size_t indices[256]{}, within[256]{};
    unsigned depth=0;
    bool initialized=false, poisoned=false;
    size_t mapping_bytes=0;
    // Exceptional cancellation failure intentionally forms an orphaned owner
    // cycle inside the admitted mapping: pending DMA must retain its pages.
    std::shared_ptr<void> orphan_owner;
#endif
};
size_t BatchReadScratch::required_bytes(unsigned depth) {
    if(depth<16 || depth>256)throw std::invalid_argument("batch scratch depth");
    return ((sizeof(Impl)+4095)/4096)*4096+size_t(depth)*8192;
}
BatchReadScratch::BatchReadScratch(std::shared_ptr<void>owner,void*span,size_t bytes,unsigned depth):owner_(std::move(owner)) {
    if(!owner_||!span||(uintptr_t(span)&4095)||bytes<required_bytes(depth))throw std::invalid_argument("batch scratch requires admitted aligned span");
#if defined(LUCE_HAVE_LIBURING) && defined(__linux__)
    impl_=new(span)Impl;auto&i=*impl_;i.depth=depth;
    int rc=io_uring_queue_init(depth,&i.ring,0);
    if(rc<0){i.~Impl();impl_=nullptr;throw std::runtime_error("batch scratch ring init");}
    i.initialized=true;
    io_uring_sync_cancel_reg cancel{};cancel.fd=-1;cancel.flags=IORING_ASYNC_CANCEL_ALL|IORING_ASYNC_CANCEL_ANY;cancel.timeout.tv_sec=-1;cancel.timeout.tv_nsec=-1;
    rc=io_uring_register_sync_cancel(&i.ring,&cancel);
    if(rc<0&&rc!=-ENOENT){io_uring_queue_exit(&i.ring);i.~Impl();impl_=nullptr;throw std::runtime_error("batch scratch sync cancellation unavailable");}
    // Includes conservative duplicated SQ/CQ mappings even on SINGLE_MMAP.
    // queue_init uses flags=0, hence ordinary 64-byte SQEs. Derive the
    // mapping size from the actual rounded entry count: Ubuntu 24.04's
    // liburing 2.5 does not expose the newer io_uring_sq::sqes_sz member.
    const size_t sqe_bytes=size_t(i.ring.sq.ring_entries)*sizeof(*i.ring.sq.sqes);
    i.mapping_bytes=i.ring.sq.ring_sz+i.ring.cq.ring_sz+sqe_bytes;
    if(i.mapping_bytes>256*1024){io_uring_queue_exit(&i.ring);i.~Impl();impl_=nullptr;throw std::runtime_error("batch scratch ring exceeds opaque platform bound");}
    auto*payload=static_cast<char*>(span)+((sizeof(Impl)+4095)/4096)*4096;
    for(unsigned n=0;n<depth;++n)i.buffers[n]={payload+size_t(n)*8192,8192};
    rc=io_uring_register_buffers(&i.ring,i.buffers,depth);
    if(rc<0){io_uring_queue_exit(&i.ring);i.~Impl();impl_=nullptr;throw std::runtime_error("batch scratch buffer registration");}
#else
    throw std::runtime_error("batch scratch requires liburing");
#endif
}
BatchReadScratch::~BatchReadScratch(){
#if defined(LUCE_HAVE_LIBURING) && defined(__linux__)
    if(!impl_)return;
    if(impl_->poisoned){impl_->orphan_owner=std::move(owner_);return;}
    if(impl_->initialized)io_uring_queue_exit(&impl_->ring);
    impl_->~Impl();
#endif
}
size_t BatchReadScratch::kernel_mapping_bytes()const noexcept{
#if defined(LUCE_HAVE_LIBURING) && defined(__linux__)
    return impl_?impl_->mapping_bytes:0;
#else
    return 0;
#endif
}
bool ReadOnlyFile::batch_reads_supported() {
#if defined(LUCE_HAVE_LIBURING) && defined(__linux__)
    return true;
#else
    return false;
#endif
}
bool ReadOnlyFile::read_batch(const ReadRequest*requests,size_t count,unsigned depth)const{return read_batch(requests,count,depth,nullptr);}
bool ReadOnlyFile::read_batch(const ReadRequest * requests, size_t count, unsigned depth, BatchReadScratch * scratch) const {
#if defined(LUCE_HAVE_LIBURING) && defined(__linux__)
    if(!is_open()){errno=EBADF;return false;}
    if(!count)return true;
    if(!requests || depth<16 || depth>256){errno=EINVAL;return false;}
    for(size_t i=0;i<count;++i)if(!requests[i].data || !requests[i].size || requests[i].size>4096 ||
        requests[i].offset>size_ || requests[i].size>size_-requests[i].offset){errno=EINVAL;return false;}
    if(scratch){
        auto*i=scratch->impl_;if(!i||!i->initialized||i->depth!=depth||i->poisoned){errno=EINVAL;return false;}
        auto&ring=i->ring;int rc;const int fd=(int)handle_;
        rc=io_uring_register_files(&ring,&fd,1);if(rc<0){errno=-rc;return false;}
        size_t next=0,done=0;int error=0;
        auto issue=[&](unsigned slot){auto*sqe=io_uring_get_sqe(&ring);if(!sqe)return false;
            const size_t index=next++;i->indices[slot]=index;const auto&r=requests[index];i->within[slot]=r.offset&4095;
            const unsigned span=i->within[slot]+r.size>4096?8192:4096;
            io_uring_prep_read_fixed(sqe,0,i->buffers[slot].iov_base,span,r.offset&~uint64_t(4095),slot);
            sqe->flags|=IOSQE_FIXED_FILE;io_uring_sqe_set_data64(sqe,slot);return true;};
        for(unsigned n=0;n<depth&&next<count;++n)if(!issue(n)){error=EIO;break;}
        if(!error){rc=io_uring_submit(&ring);if(rc<=0)error=rc<0?-rc:EIO;}
        while(!error&&done<count){
            io_uring_cqe*first=nullptr;do{rc=io_uring_wait_cqe(&ring,&first);}while(rc==-EINTR);
            if(rc<0){error=-rc;break;}
            io_uring_cqe*completions[256];const unsigned available=io_uring_peek_batch_cqe(&ring,completions,depth);
            if(!available){error=EIO;break;}
            for(unsigned c=0;c<available;++c){auto*cq=completions[c];const unsigned slot=io_uring_cqe_get_data64(cq);
                if(slot>=depth){error=EIO;break;}const auto&r=requests[i->indices[slot]];
                if(cq->res<0||size_t(cq->res)<i->within[slot]+r.size){error=cq->res<0?-cq->res:EIO;break;}
                std::memcpy(r.data,static_cast<char*>(i->buffers[slot].iov_base)+i->within[slot],r.size);++done;io_uring_cqe_seen(&ring,cq);
                if(next<count&&!issue(slot)){error=EIO;break;}}
            if(!error){rc=io_uring_submit(&ring);if(rc<0)error=-rc;}}
        if(error){io_uring_sync_cancel_reg cancel{};cancel.fd=-1;cancel.flags=IORING_ASYNC_CANCEL_ALL|IORING_ASYNC_CANCEL_ANY;cancel.timeout.tv_sec=-1;cancel.timeout.tv_nsec=-1;
            do{rc=io_uring_register_sync_cancel(&ring,&cancel);}while(rc==-EINTR);
            // Never reuse error-state SQEs/completions, even after successful cancellation.
            i->poisoned=true;
            if(rc>=0||rc==-ENOENT){io_uring_queue_exit(&ring);i->initialized=false;i->poisoned=false;}
            errno=error;return false;}
        rc=io_uring_unregister_files(&ring);if(rc<0){i->poisoned=true;errno=-rc;return false;}
        return true;
    }
    io_uring ring{};int rc=io_uring_queue_init(depth,&ring,0);
    if(rc<0){errno=-rc;return false;}
    // Check synchronous cancellation before any buffers or reads are live.
    // Fatal submission/wait errors must cancel all DMA before memory is freed.
    io_uring_sync_cancel_reg cancel{};cancel.fd=-1;
    cancel.flags=IORING_ASYNC_CANCEL_ALL|IORING_ASYNC_CANCEL_ANY;
    cancel.timeout.tv_sec=-1;cancel.timeout.tv_nsec=-1;
    rc=io_uring_register_sync_cancel(&ring,&cancel);
    if(rc<0 && rc!=-ENOENT){io_uring_queue_exit(&ring);errno=-rc;return false;}
    void * pool=nullptr;rc=posix_memalign(&pool,4096,size_t(depth)*8192);
    if(rc){io_uring_queue_exit(&ring);errno=rc;return false;}
    std::vector<iovec> buffers(depth);
    for(unsigned i=0;i<depth;++i)buffers[i]={static_cast<char*>(pool)+size_t(i)*8192,8192};
    rc=io_uring_register_buffers(&ring,buffers.data(),depth);
    if(rc<0){io_uring_queue_exit(&ring);free(pool);errno=-rc;return false;}
    const int fd=(int)handle_;rc=io_uring_register_files(&ring,&fd,1);
    if(rc<0){io_uring_queue_exit(&ring);free(pool);errno=-rc;return false;}
    std::vector<size_t> indices(depth),within(depth);size_t next=0,done=0;int error=0;
    auto issue=[&](unsigned slot){
        auto * sqe=io_uring_get_sqe(&ring);if(!sqe)return false;
        const size_t index=next++;indices[slot]=index;const auto & r=requests[index];
        within[slot]=r.offset&4095;unsigned span=within[slot]+r.size>4096?8192:4096;
        io_uring_prep_read_fixed(sqe,0,buffers[slot].iov_base,span,r.offset&~uint64_t(4095),slot);
        sqe->flags|=IOSQE_FIXED_FILE;io_uring_sqe_set_data64(sqe,slot);return true;
    };
    for(unsigned i=0;i<depth && next<count;++i)if(!issue(i)){error=EIO;break;}
    if(!error){rc=io_uring_submit(&ring);if(rc<=0)error=rc<0?-rc:EIO;}
    while(!error && done<count){
        io_uring_cqe * first=nullptr;
        do {rc=io_uring_wait_cqe(&ring,&first);}while(rc==-EINTR);
        if(rc<0){error=-rc;break;}
        io_uring_cqe * completions[256];const unsigned available=io_uring_peek_batch_cqe(&ring,completions,depth);
        if(!available){error=EIO;break;}
        for(unsigned c=0;c<available;++c){
            auto * cq=completions[c];const unsigned slot=io_uring_cqe_get_data64(cq);
            if(slot>=depth){error=EIO;break;}
            const auto & r=requests[indices[slot]];
            if(cq->res<0 || size_t(cq->res)<within[slot]+r.size){error=cq->res<0?-cq->res:EIO;break;}
            std::memcpy(r.data,static_cast<char*>(buffers[slot].iov_base)+within[slot],r.size);
            ++done;io_uring_cqe_seen(&ring,cq);
            if(next<count && !issue(slot)){error=EIO;break;}
        }
        if(!error){rc=io_uring_submit(&ring);if(rc<0)error=-rc;}
    }
    if(error){
        // The ring was capability-checked above. A successful synchronous
        // cancel (or no matching requests) precedes releasing registered data.
        do {rc=io_uring_register_sync_cancel(&ring,&cancel);}while(rc==-EINTR);
        if(rc<0 && rc!=-ENOENT) {
            // Preserve the buffers on this exceptional kernel failure: pending
            // DMA must never target memory returned to the allocator.
            io_uring_queue_exit(&ring);errno=error;return false;
        }
    }
    io_uring_queue_exit(&ring);free(pool);if(error){errno=error;return false;}return true;
#else
    (void)requests;(void)count;(void)depth;(void)scratch;errno=ENOTSUP;return false;
#endif
}
} // namespace luce::common
