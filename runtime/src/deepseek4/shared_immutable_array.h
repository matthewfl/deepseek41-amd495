#pragma once
#include <cstddef>
#include "ggml-cuda-workspace.h"
#include "common/pinned_shared_owner.h"
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <sys/mman.h>
#include <unistd.h>
namespace luce::deepseek4 {
// Dedicated page-owned locked storage. Shallow copies retain immutable bytes;
// no malloc-page overlap can cause one mirror to munlock another's payload.
template <class T> class SharedImmutableArray {
  struct Block {
    void *data = nullptr;
    size_t bytes = 0, count = 0;
    std::unique_ptr<ggml_cuda_workspace_reservation> ticket;
    bool materialized=false;
    ~Block() {
      if (data) {
        // munmap releases locks atomically with the physical mapping. On
        // failure leave the orphan locked and its ticket fail-closed.
        const bool freed=::munmap(data, bytes)==0;
        if(freed&&ticket&&materialized)ticket->retire_after_physical_free();
      }
    }
  };
  std::shared_ptr<const Block> owner_;

public:
  SharedImmutableArray() = default;
  SharedImmutableArray(const T *source, size_t count,std::unique_ptr<ggml_cuda_workspace_reservation>ticket={},std::shared_ptr<luce::common::PinnedOwnerPool>metadata_pool={}) {
    if(count&&!source)throw std::invalid_argument("immutable mirror source");
    *this=allocate_and_fill(count,std::move(ticket),std::move(metadata_pool),
      [source](T*destination,size_t n){std::memcpy(destination,source,n*sizeof(T));});
  }
  template<class Fill>static SharedImmutableArray allocate_and_fill(size_t count,
      std::unique_ptr<ggml_cuda_workspace_reservation>ticket,
      std::shared_ptr<luce::common::PinnedOwnerPool>metadata_pool,Fill&&fill) {
    SharedImmutableArray result;
    if (!count)
      return result;
    const size_t page = size_t(::sysconf(_SC_PAGESIZE));
    if (count > (std::numeric_limits<size_t>::max() - page) / sizeof(T))
      throw std::invalid_argument("immutable mirror size");
    auto block = metadata_pool?luce::common::pinned_shared_owner<Block>(metadata_pool):std::make_shared<Block>();
    block->ticket=std::move(ticket);
    block->count = count;
    block->bytes = (count * sizeof(T) + page - 1) / page * page;
    block->data = ::mmap(nullptr, block->bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (block->data == MAP_FAILED) {
      block->data = nullptr;
      throw std::runtime_error("immutable mirror mmap");
    }
    if (::mlock(block->data, block->bytes))
      throw std::runtime_error("immutable mirror mlock");
    if(block->ticket){block->ticket->mark_materialized_device(false);block->materialized=true;}
    fill(static_cast<T*>(block->data),count);
    if (::mprotect(block->data, block->bytes, PROT_READ))
      throw std::runtime_error("immutable mirror protect");
    result.owner_ = std::move(block);
    return result;
  }
  const T *data() const {
    return owner_ ? static_cast<const T *>(owner_->data) : nullptr;
  }
  size_t size() const { return owner_ ? owner_->count : 0; }
  bool empty() const { return !size(); }
  const T &operator[](size_t index) const { return data()[index]; }
  void clear() { owner_.reset(); }
  bool admitted()const{return owner_&&bool(owner_->ticket);}
  size_t charged_bytes() const { return owner_ ? owner_->bytes : 0; }
};
} // namespace luce::deepseek4
