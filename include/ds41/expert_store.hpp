#pragma once
#include <compare>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stop_token>
#include <span>
#include <string>
#include <vector>

namespace ds41 {
enum class ExpertFamily { main, mtp };
struct ExpertId {
  ExpertFamily family{ExpertFamily::main};
  int layer{};
  int expert{};
  auto operator<=>(const ExpertId &) const = default;
};
struct ExpertPart {
  std::string name;
  std::string projection;
  std::string kind;
  std::string dtype;
  std::string shape;
  std::size_t offset{}; // within ExpertBlob::data, not within the source file
  std::size_t bytes{};
};
struct ExpertBlob {
  ExpertId id;
  std::string source_identity;
  std::string format{"e2m1_ue8m0_block32"};
  std::vector<ExpertPart> parts;
  std::vector<std::byte> data;
  std::string sha256;
};

struct TensorSlice {
  std::string name, dtype, shape, source_identity, sha256;
  std::size_t tensor_bytes{}, slice_offset{};
  std::vector<std::byte> data;
};
// Immutable native checkpoint reader. No dtype conversion, model-size mmap,
// source payload rewrite, or expert quantization occurs here. Thread-safe
// loads.
class ExpertStore {
public:
  explicit ExpertStore(const std::filesystem::path &catalog,
                       const std::filesystem::path &checkpoint_override = {});
  ~ExpertStore();
  ExpertStore(const ExpertStore &) = delete;
  ExpertStore &operator=(const ExpertStore &) = delete;
  std::shared_ptr<const ExpertBlob> load(ExpertId id,
                                         std::stop_token stop = {}) const;
  // Exact bounded byte-range reads also support individual disk-backed
  // Engram rows. A zero byte count means the remaining tensor, still bounded.
  TensorSlice read_tensor(const std::string &name, std::size_t offset = 0,
                          std::size_t bytes = 0,
                          std::stop_token stop = {}) const;
  // Ordered byte rows (including duplicates), returned as an owned U8 matrix.
  // Validate metadata once per bounded batch, not once per small disk row.
  TensorSlice read_rows(const std::string &name, std::size_t row_bytes,
                        std::span<const std::uint64_t> rows,
                        std::size_t workers = 1,
                        std::stop_token stop = {}) const;
  const std::string &source_identity() const;
  std::size_t expert_bytes(ExpertId id) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
std::string sha256(const void *data, std::size_t bytes);
} // namespace ds41
