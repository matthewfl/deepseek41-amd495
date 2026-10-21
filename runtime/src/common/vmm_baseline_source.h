// Startup/worker-only original GGUF baseline range loader. The open FD is
// retained and its identity/size/timestamps checked; reload never reopens
// paths.
#pragma once
#include "vmm_baseline_catalog.h"
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
namespace luce::common {
class VmmBaselineSource {
public:
  struct LayerSpec {
    int layer = 0;
    size_t experts = 0;
    std::array<size_t, 3> bytes_per_expert{};
    std::array<uint64_t, 3> file_offset{};
    std::array<size_t, 3> tail_padding{};
  };
  static constexpr size_t metadata_bytes = 8u << 20, staging_bytes = 8u << 20;

private:
  struct Layer {
    LayerSpec spec;
    std::shared_ptr<VmmExpertArena> arena;
  };
  int fd_ = -1, device_ = 0;
  struct stat original_{};
  std::shared_ptr<PinnedOwnerPool> pool_;
  std::vector<Layer> layers_; // immutable worker-only source metadata
  PinnedExpertBudget physical_, staging_budget_{staging_bytes};
  std::shared_ptr<PinnedExpertStorage> staging_;
  void check_source() {
    struct stat now{};
    if (fstat(fd_, &now) || now.st_dev != original_.st_dev ||
        now.st_ino != original_.st_ino || now.st_size != original_.st_size ||
        now.st_mtim.tv_sec != original_.st_mtim.tv_sec ||
        now.st_mtim.tv_nsec != original_.st_mtim.tv_nsec ||
        now.st_ctim.tv_sec != original_.st_ctim.tv_sec ||
        now.st_ctim.tv_nsec != original_.st_ctim.tv_nsec)
      throw std::runtime_error("baseline source changed while resident");
  }
  static size_t total(const std::vector<LayerSpec> &specs) {
    size_t n = 0;
    for (auto &s : specs)
      for (size_t b : s.bytes_per_expert) {
        if (!s.experts || b > SIZE_MAX / s.experts ||
            b * s.experts > SIZE_MAX - n)
          throw std::invalid_argument("baseline source extent overflow");
        n += b * s.experts;
      }
    return n;
  }

public:
  VmmBaselineSource(const std::string &path, std::vector<LayerSpec> specs,
                    size_t group_experts, int device, size_t resident_limit=SIZE_MAX)
      : device_(device), pool_(PinnedOwnerPool::create(metadata_bytes)),
        physical_(std::min(total(specs),resident_limit)) {
    fd_ = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd_ < 0)
      throw std::runtime_error("baseline source open failed");
    try {
      if (fstat(fd_, &original_) || !S_ISREG(original_.st_mode) ||
          original_.st_size < 0)
        throw std::runtime_error("baseline source is not regular");
      if (hipSetDevice(device) != hipSuccess)
        throw std::runtime_error("baseline source device failed");
      for (auto &s : specs) {
        for (auto &l : layers_)
          if (l.spec.layer == s.layer)
            throw std::invalid_argument("duplicate baseline source layer");
        for (size_t i = 0; i < 3; i++) {
          const size_t n = s.bytes_per_expert[i] * s.experts;
          if (s.file_offset[i] > uint64_t(original_.st_size) ||
              n > uint64_t(original_.st_size) - s.file_offset[i])
            throw std::invalid_argument("baseline source range invalid");
        }
        auto arena = std::make_shared<VmmExpertArena>(
            device, s.experts, group_experts, s.bytes_per_expert, true, pool_,
            s.tail_padding);
        layers_.push_back({s, std::move(arena)});
      }
      staging_ = PinnedExpertStorage::allocate_and_fill(
          staging_budget_, std::array<size_t, 1>{staging_bytes},
          [](size_t, void *p, size_t n) { std::memset(p, 0, n); });
    } catch (...) {
      close(fd_);
      fd_ = -1;
      throw;
    }
  }
  ~VmmBaselineSource() {
    if (fd_ >= 0)
      close(fd_);
  }
  VmmBaselineSource(const VmmBaselineSource &) = delete;
  VmmBaselineSource &operator=(const VmmBaselineSource &) = delete;
  std::shared_ptr<PinnedOwnerPool> metadata_pool() const { return pool_; }
  size_t charged_baseline_bytes() const {
    size_t bytes = physical_.stats()[0];
    for (auto &l : layers_)
      bytes += l.arena->guard_bytes();
    return bytes;
  }
  std::shared_ptr<VmmExpertArena> arena(int layer) const {
    for (auto &l : layers_)
      if (l.spec.layer == layer)
        return l.arena;
    throw std::out_of_range("baseline source layer");
  }
  // CPU calibration worker only: read ORIGINAL canonical incumbent bytes
  // directly into the caller's already admitted pinned arena. GPU VMM virtual
  // addresses are not CPU-readable by default. This uses pread on the retained
  // validated FD, never the shared HIP upload staging area or a GPU copy.
  // Caller retains its incumbent/group generation lease across the operation.
  void read_expert_projection(int layer, size_t expert, size_t slot, void *dest,
                              size_t bytes) {
    if (!dest || slot >= 3)
      throw std::invalid_argument("invalid canonical projection destination");
    const Layer *found = nullptr;
    for (const auto &l : layers_)
      if (l.spec.layer == layer) {
        found = &l;
        break;
      }
    if (!found || expert >= found->spec.experts ||
        bytes != found->spec.bytes_per_expert[slot])
      throw std::invalid_argument(
          "canonical expert projection geometry mismatch");
    check_source();
    const uint64_t start = found->spec.file_offset[slot] + expert * bytes;
    size_t done = 0;
    while (done < bytes) {
      ssize_t got = pread(fd_, static_cast<char *>(dest) + done, bytes - done,
                          off_t(start + done));
      if (got < 0 && errno == EINTR)
        continue;
      if (got <= 0)
        throw std::runtime_error("canonical expert projection short read");
      done += size_t(got);
    }
    check_source();
  }
  // Serialized startup/background worker only. No inference-thread calls.
  std::shared_ptr<VmmExpertArena::Group> load(int layer, size_t group) {
    if (hipSetDevice(device_) != hipSuccess)
      throw std::runtime_error("baseline reload device failed");
    check_source();
    const Layer *found = nullptr;
    for (auto &l : layers_)
      if (l.spec.layer == layer) {
        found = &l;
        break;
      }
    if (!found)
      throw std::out_of_range("baseline reload layer");
    auto group_owner = found->arena->load(
        physical_, group, [&](size_t slot, void *dst, size_t n) {
          void *scratch = const_cast<void *>(staging_->projection(0));
          const uint64_t start = found->spec.file_offset[slot] + group * n;
          for (size_t done = 0; done < n;) {
            const size_t chunk = std::min(staging_bytes, n - done);
            size_t read = 0;
            while (read < chunk) {
              auto got = pread(fd_, static_cast<char *>(scratch) + read,
                               chunk - read, off_t(start + done + read));
              if (got < 0 && errno == EINTR)
                continue;
              if (got <= 0)
                throw std::runtime_error("baseline reload short read");
              read += size_t(got);
            }
            auto e = hipMemcpy(static_cast<char *>(dst) + done, scratch, chunk,
                               hipMemcpyHostToDevice);
            if (e != hipSuccess)
              throw std::runtime_error(hipGetErrorString(e));
            done += chunk;
          }
          // Completed staging copies do not require retaining the file cache.
          (void)posix_fadvise(fd_, off_t(start), off_t(n), POSIX_FADV_DONTNEED);
        });
    check_source();
    return group_owner;
  }
  // Blocking startup bootstrap only. Once serving, the catalog does all reload
  // work asynchronously and exposes degraded readiness until coverage is full.
  static std::shared_ptr<VmmBaselineCatalog>
  bootstrap(const std::shared_ptr<VmmBaselineSource> &source, size_t resident_limit=SIZE_MAX) {
    auto catalog = VmmBaselineCatalog::create_pinned(
        source->pool_, [source](int layer, size_t group) {
          return source->load(layer, group);
        });
    catalog->set_resident_limit(resident_limit);
    size_t used=0;
    for (auto &l : source->layers_)
      for (size_t g = 0; g < l.arena->group_count(); g++) {
        const size_t bytes=l.arena->group_bytes();
        if(bytes<=resident_limit-used){catalog->adopt(l.spec.layer,g,source->load(l.spec.layer,g));used+=bytes;}
        else catalog->adopt_missing(l.spec.layer,g,bytes);
      }
    catalog->start();
    return catalog;
  }
};
} // namespace luce::common
