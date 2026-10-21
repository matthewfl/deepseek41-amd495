#pragma once
#include "pinned_owner_pool.h"
#include <array>
#include <cerrno>
#include <fcntl.h>
#include <memory_resource>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace luce::common {
// Immutable canonical bytes are independent of optional GPU group residency.
// Only small range metadata is retained; reads use the caller's admitted arena.
class CanonicalExpertFile {
public:
  struct LayerSpec {
    int layer = 0;
    size_t experts = 0;
    std::array<size_t, 3> bytes_per_expert{};
    std::array<uint64_t, 3> file_offset{};
    std::array<size_t, 3> tail_padding{};
  };

private:
  std::shared_ptr<PinnedOwnerPool> pool_;
  std::pmr::vector<LayerSpec> layers_;
  int fd_ = -1;
  struct stat original_{};
  const LayerSpec &layer(int id, size_t expert) const {
    for (const auto &entry : layers_)
      if (entry.layer == id && expert < entry.experts)
        return entry;
    throw std::out_of_range("canonical expert file geometry");
  }

public:
  CanonicalExpertFile(int source_fd, const std::vector<LayerSpec> &layers,
                      std::shared_ptr<PinnedOwnerPool> pool)
      : pool_(std::move(pool)),
        layers_(pool_ ? pool_->resource() : std::pmr::null_memory_resource()) {
    if (!pool_)
      throw std::invalid_argument("canonical expert reader requires admitted metadata pool");
    layers_.assign(layers.begin(), layers.end());
    fd_ = fcntl(source_fd, F_DUPFD_CLOEXEC, 0);
    if (fd_ < 0)
      throw std::runtime_error("canonical expert FD duplication failed");
    try {
      if (fstat(fd_, &original_) || !S_ISREG(original_.st_mode) || original_.st_size < 0)
        throw std::runtime_error("canonical expert source is not regular");
      for (size_t i = 0; i < layers_.size(); ++i) {
        const auto &entry = layers_[i];
        for (size_t j = 0; j < i; ++j)
          if (layers_[j].layer == entry.layer)
            throw std::invalid_argument("duplicate canonical expert layer");
        for (size_t part = 0; part < 3; ++part) {
          const uint64_t bytes = entry.bytes_per_expert[part];
          if (!bytes || !entry.experts || entry.experts > UINT64_MAX / bytes ||
              entry.file_offset[part] > uint64_t(original_.st_size) ||
              bytes * entry.experts > uint64_t(original_.st_size) - entry.file_offset[part])
            throw std::invalid_argument("canonical expert source range invalid");
        }
      }
    } catch (...) {
      close(fd_);
      fd_ = -1;
      throw;
    }
  }
  ~CanonicalExpertFile() {
    if (fd_ >= 0)
      close(fd_);
  }
  CanonicalExpertFile(const CanonicalExpertFile &) = delete;
  CanonicalExpertFile &operator=(const CanonicalExpertFile &) = delete;
  void check() const {
    struct stat now{};
    if (fstat(fd_, &now) || now.st_dev != original_.st_dev || now.st_ino != original_.st_ino ||
        now.st_size != original_.st_size || now.st_mtim.tv_sec != original_.st_mtim.tv_sec ||
        now.st_mtim.tv_nsec != original_.st_mtim.tv_nsec ||
        now.st_ctim.tv_sec != original_.st_ctim.tv_sec ||
        now.st_ctim.tv_nsec != original_.st_ctim.tv_nsec)
      throw std::runtime_error("canonical expert source changed");
  }
  std::array<size_t,3> projection_bytes(int id, size_t expert) const {
    return layer(id,expert).bytes_per_expert;
  }
  void validate_geometry(int id, size_t expert, const std::array<size_t, 3> &bytes) const {
    if (layer(id, expert).bytes_per_expert != bytes)
      throw std::invalid_argument("canonical incumbent projection geometry mismatch");
  }
  void read(int id, size_t expert, size_t part, void *destination, size_t bytes) const {
    const auto &entry = layer(id, expert);
    if (!destination || part >= 3 || bytes != entry.bytes_per_expert[part])
      throw std::invalid_argument("canonical incumbent read geometry mismatch");
    check();
    const uint64_t start = entry.file_offset[part] + uint64_t(expert) * bytes;
    for (size_t done = 0; done < bytes;) {
      const ssize_t n =
          pread(fd_, static_cast<char *>(destination) + done, bytes - done, off_t(start + done));
      if (n < 0 && errno == EINTR)
        continue;
      if (n <= 0)
        throw std::runtime_error("canonical incumbent read failed");
      done += size_t(n);
    }
    check();
  }
};
} // namespace luce::common
