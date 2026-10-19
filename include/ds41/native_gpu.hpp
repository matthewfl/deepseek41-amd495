#pragma once
#include "ds41/expert_cache.hpp"
#include <span>

namespace ds41 {
// HIP types stay private so schedulers and HTTP code need no HIP headers.
// Immutable device payload; upload completes before publication to callers.
class NativeDeviceExpert {
public:
  static std::shared_ptr<const NativeDeviceExpert> upload(ExpertLease source);
  ~NativeDeviceExpert();
  NativeDeviceExpert(const NativeDeviceExpert &) = delete;
  const RepresentationKey &key() const;
  const std::string &source_identity() const;
  std::size_t bytes() const;
  // Physical payload allocations only; workspace and HIP runtime are separate.
  static std::size_t allocated_payload_bytes();

private:
  struct Impl;
  explicit NativeDeviceExpert(std::unique_ptr<Impl>);
  std::unique_ptr<Impl> impl_;
  friend class NativeExpertRun;
};
// A submitted operation owns its workspace, stream, and immutable device
// version. Destruction drains the stream before releasing any allocation.
class NativeExpertRun {
public:
  NativeExpertRun(std::shared_ptr<const NativeDeviceExpert> expert,
                  std::span<const std::uint16_t> input_bf16,
                  float routing_weight);
  ~NativeExpertRun();
  NativeExpertRun(const NativeExpertRun &) = delete;
  bool ready() const;
  std::vector<std::uint16_t> result();

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
} // namespace ds41
