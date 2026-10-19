#pragma once
#include <compare>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <stop_token>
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
  const std::string &source_identity() const;
  std::size_t expert_bytes(ExpertId id) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
std::string sha256(const void *data, std::size_t bytes);
} // namespace ds41
