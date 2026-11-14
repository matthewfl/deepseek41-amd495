#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_set>
#include <vector>

namespace luce::common {

struct DiskKvBlockRef {
    std::string id; // lowercase SHA-256 of exact stored bytes
    uint64_t bytes = 0;
};

struct DiskKvBlockCollection {
    uint64_t removed_objects = 0;
    uint64_t removed_bytes = 0;
    uint64_t live_bytes = 0;
};

// Immutable content-addressed objects under <root>/blocks. All methods perform
// disk IO and belong on the disk-cache worker, never the inference owner.
// The caller serializes writes, reads and collection (including across process
// owners). collect() may run only between completed manifest transactions, with
// references from every live manifest included. A manifest owns its complete
// reference set; deleting an ancestor never invalidates a descendant.
// Failures throw std::runtime_error; references are untrusted until read verifies
// both length and digest. Block size/chunk boundaries are the serializer's policy.
class DiskKvBlockStore {
  public:
    explicit DiskKvBlockStore(std::string root);
    // Each new object is fdatasync-ed before publication. For a transaction
    // containing many objects, defer directory sync and call sync() once
    // before publishing the manifest that references them.
    DiskKvBlockRef put(const void *data, size_t bytes, bool sync_directory = true);
    void sync() const;
    std::vector<uint8_t> read(const DiskKvBlockRef &ref) const;
    DiskKvBlockCollection collect(const std::unordered_set<std::string> &live_ids);
    uint64_t bytes_on_disk() const;
    const std::string &directory() const { return directory_; }

  private:
    std::string directory_;
    uint64_t temp_sequence_ = 0;
};

} // namespace luce::common
