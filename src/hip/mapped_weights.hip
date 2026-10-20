// Experimental immutable file-backed weights visible to HIP through host mapping.
// DLPack owners retain the mapping after the creating handle is closed. Release
// synchronizes the device before unregistering; this conservative prototype is
// not a production asynchronous eviction path.
#include <hip/hip_runtime.h>
#include <dlpack.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include <cerrno>
#include <cstring>
#include <atomic>

#define API extern "C" __attribute__((visibility("default")))
namespace {
thread_local std::string error;
std::atomic<std::size_t> locked_bytes{0};
void check(hipError_t status) {
  if (status != hipSuccess) throw std::runtime_error(hipGetErrorString(status));
}
struct Mapping {
  int fd=-1, device=0;
  void *host=MAP_FAILED, *gpu=nullptr;
  std::size_t mapped=0, bytes=0, delta=0;
  bool registered=false, locked=false;
  ~Mapping() {
    if (registered) {
      int old=0;
      (void)hipGetDevice(&old);
      (void)hipSetDevice(device);
      (void)hipDeviceSynchronize();
      (void)hipHostUnregister(host);
      (void)hipSetDevice(old);
    }
    if (locked) {
      (void)munlock(host,mapped);
      locked_bytes.fetch_sub(mapped);
    }
    if (host!=MAP_FAILED) munmap(host,mapped);
    if (fd>=0) close(fd);
  }
};
using Handle=std::shared_ptr<Mapping>;
struct View {
  Handle mapping;
  std::vector<int64_t> shape;
};
void drop(DLManagedTensor *tensor) {
  if (!tensor) return;
  delete static_cast<View*>(tensor->manager_ctx);
  delete tensor;
}
template<class F> auto guard(F fn) noexcept -> decltype(fn()) {
  try {error.clear();return fn();}
  catch(const std::exception &e) {error=e.what();}
  catch(...) {error="unknown mapped weight failure";}
  return {};
}
}
API std::size_t ds41_mapped_locked_bytes() noexcept {return locked_bytes.load();}
API const char *ds41_mapped_error() noexcept {return error.c_str();}
API void *ds41_mapped_open(const char *path,uint64_t offset,std::size_t bytes) noexcept {
  return guard([&]() -> void* {
    if (!path || !bytes || bytes>(8ull<<30)) throw std::invalid_argument("invalid mapping range");
    auto state=std::make_shared<Mapping>();
    state->fd=open(path,O_RDONLY|O_CLOEXEC);
    if(state->fd<0) {
      const int code=errno;
      throw std::runtime_error(std::string("cannot open mapped weight file: ")+std::strerror(code));
    }
    struct stat stat{};
    if(fstat(state->fd,&stat) || !S_ISREG(stat.st_mode) || stat.st_size<0 ||
       offset>uint64_t(stat.st_size) || bytes>uint64_t(stat.st_size)-offset)
      throw std::invalid_argument("mapping outside regular weight file");
    const auto page=uint64_t(sysconf(_SC_PAGESIZE));
    const auto aligned=offset/page*page;
    state->delta=std::size_t(offset-aligned);
    state->bytes=bytes;
    state->mapped=(state->delta+bytes+page-1)/page*page;
    state->host=mmap(nullptr,state->mapped,PROT_READ|PROT_WRITE,MAP_PRIVATE,state->fd,off_t(aligned));
    if(state->host==MAP_FAILED) {
      const int code=errno;
      throw std::runtime_error(std::string("mmap weight range failed: ")+std::strerror(code));
    }
    // mmap owns its kernel file reference. One retained descriptor per expert
    // projection exhausts RLIMIT_NOFILE long before a full base is resident.
    const int mapped_fd=state->fd;
    state->fd=-1;
    (void)::close(mapped_fd);
    // Host registration on HMM platforms is not a substitute for a Linux
    // non-swappable residency guarantee. Lock only this admitted payload; never
    // mlockall the interpreter or silently continue with pageable weights.
    if(mlock(state->host,state->mapped)!=0) {
      const int code=errno;
      throw std::runtime_error(std::string("mlock mapped expert failed (check memlock and host headroom): ")+std::strerror(code));
    }
    state->locked=true;
    locked_bytes.fetch_add(state->mapped);
    check(hipGetDevice(&state->device));
    check(hipHostRegister(state->host,state->mapped,hipHostRegisterPortable|hipHostRegisterMapped));
    state->registered=true;
    check(hipHostGetDevicePointer(&state->gpu,state->host,0));
    return new Handle(std::move(state));
  });
}
API void ds41_mapped_close(void *handle) noexcept {delete static_cast<Handle*>(handle);}
API void *ds41_mapped_dlpack(void *handle,const int64_t *shape,std::size_t rank) noexcept {
  return guard([&]() -> void* {
    if(!handle || !shape || !rank || rank>8) throw std::invalid_argument("invalid DLPack shape");
    auto state=*static_cast<Handle*>(handle);
    std::size_t count=1;
    for(std::size_t i=0;i<rank;++i) {
      if(shape[i]<=0 || uint64_t(shape[i])>state->bytes/count)
        throw std::invalid_argument("DLPack shape outside mapped payload");
      count*=std::size_t(shape[i]);
    }
    if(count!=state->bytes) throw std::invalid_argument("DLPack shape must cover payload bytes");
    auto view=std::make_unique<View>();
    view->mapping=state;
    view->shape.assign(shape,shape+rank);
    auto tensor=std::make_unique<DLManagedTensor>();
    tensor->dl_tensor.data=static_cast<char*>(state->gpu)+state->delta;
    tensor->dl_tensor.device={kDLROCM,state->device};
    tensor->dl_tensor.ndim=int(rank);
    tensor->dl_tensor.dtype={uint8_t(kDLUInt),8,1};
    tensor->dl_tensor.shape=view->shape.data();
    tensor->dl_tensor.strides=nullptr;
    tensor->dl_tensor.byte_offset=0;
    tensor->manager_ctx=view.release();
    tensor->deleter=drop;
    return tensor.release();
  });
}
API void ds41_mapped_dlpack_drop(void *ptr) noexcept {drop(static_cast<DLManagedTensor*>(ptr));}
