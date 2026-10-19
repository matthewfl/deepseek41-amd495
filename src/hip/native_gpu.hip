#include "ds41/native_formats.hpp"
#include "ds41/native_gpu.hpp"
#include "native_kernels.cuh"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <stdexcept>

namespace ds41 {
namespace {
std::atomic<std::size_t> allocated{0};
void checked(hipError_t e) {
  if (e != hipSuccess)
    throw std::runtime_error(hipGetErrorString(e));
}
struct Buffer {
  void *ptr{};
  explicit Buffer(std::size_t bytes) { checked(hipMalloc(&ptr, bytes)); }
  ~Buffer() {
    if (ptr)
      (void)hipFree(ptr);
  }
  Buffer(const Buffer &) = delete;
  template <class T> T *as() const { return static_cast<T *>(ptr); }
};
} // namespace
struct NativeDeviceExpert::Impl {
  RepresentationKey key;
  std::string identity;
  std::size_t size;
  Buffer buffer;
  std::array<std::size_t, 6> offsets{};
  explicit Impl(const ExpertBlob &blob, RepresentationKey k)
      : key(std::move(k)), identity(blob.source_identity),
        size(blob.data.size()), buffer(size) {
    allocated.fetch_add(size);
  }
  ~Impl() {
    // Publish release only after HIP has actually freed the allocation.
    if (hipFree(buffer.ptr) == hipSuccess) {
      buffer.ptr = nullptr;
      allocated.fetch_sub(size);
    }
  }
};
NativeDeviceExpert::NativeDeviceExpert(std::unique_ptr<Impl> impl)
    : impl_(std::move(impl)) {}
NativeDeviceExpert::~NativeDeviceExpert() = default;
const RepresentationKey &NativeDeviceExpert::key() const { return impl_->key; }
const std::string &NativeDeviceExpert::source_identity() const {
  return impl_->identity;
}
std::size_t NativeDeviceExpert::bytes() const { return impl_->size; }
std::size_t NativeDeviceExpert::allocated_payload_bytes() {
  return allocated.load();
}
std::shared_ptr<const NativeDeviceExpert>
NativeDeviceExpert::upload(ExpertLease source) {
  if (!source || source->key().format != "e2m1_ue8m0_block32" ||
      source->blob().format != source->key().format ||
      source->blob().id != source->key().expert ||
      source->blob().source_identity.empty())
    throw std::invalid_argument(
        "native GPU upload requires official FP4 expert");
  const auto &blob = source->blob();
  if (blob.data.size() != 18800640 || blob.parts.size() != 6)
    throw std::invalid_argument("unexpected native expert payload size");
  std::array<std::size_t, 6> offsets{};
  std::vector<std::pair<std::size_t, std::size_t>> ranges;
  std::array<bool, 6> found{};
  for (const auto &p : blob.parts) {
    int projection = p.projection == "w1"   ? 0
                     : p.projection == "w3" ? 1
                     : p.projection == "w2" ? 2
                                            : -1;
    int kind = p.kind == "weight" ? 0 : p.kind == "scale" ? 1 : -1;
    if (projection < 0 || kind < 0)
      throw std::invalid_argument("invalid expert part");
    const auto index = std::size_t(projection * 2 + kind);
    const std::size_t expected = 2304 * 5120 / (kind ? 32 : 2);
    if (found[index] || p.bytes != expected || p.offset > blob.data.size() ||
        p.bytes > blob.data.size() - p.offset)
      throw std::invalid_argument("invalid expert byte range");
    if (kind)
      for (std::size_t i = 0; i < p.bytes; ++i)
        if (blob.data[p.offset + i] == std::byte{255})
          throw std::invalid_argument("invalid native scale");
    ranges.emplace_back(p.offset, p.offset + p.bytes);
    found[index] = true;
    offsets[index] = p.offset;
  }
  for (bool f : found)
    if (!f)
      throw std::invalid_argument("missing expert part");
  std::sort(ranges.begin(), ranges.end());
  for (std::size_t i = 1; i < ranges.size(); ++i)
    if (ranges[i].first < ranges[i - 1].second)
      throw std::invalid_argument("overlapping expert ranges");
  auto impl = std::make_unique<Impl>(blob, source->key());
  impl->offsets = offsets;
  checked(hipMemcpy(impl->buffer.ptr, blob.data.data(), blob.data.size(),
                    hipMemcpyHostToDevice));
  return std::shared_ptr<const NativeDeviceExpert>(
      new NativeDeviceExpert(std::move(impl)));
}
struct NativeExpertRun::Impl {
  std::shared_ptr<const NativeDeviceExpert> expert;
  hipStream_t stream{};
  Buffer workspace{5120 * 2 + 2304 * 2 * 3 + 5120 * 2 + 5120 + 160 + 2304 + 72};
  // Keep original host input alive until the async copy has completed.
  std::vector<std::uint16_t> input;
  explicit Impl(std::shared_ptr<const NativeDeviceExpert> e,
                std::span<const std::uint16_t> x)
      : expert(std::move(e)), input(x.begin(), x.end()) {
    checked(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
  }
  ~Impl() {
    if (stream) {
      (void)hipStreamSynchronize(stream);
      (void)hipStreamDestroy(stream);
    }
  }
  std::uint16_t *output() const {
    return workspace.as<std::uint16_t>() + 5120 + 2304 * 3;
  }
};
NativeExpertRun::NativeExpertRun(
    std::shared_ptr<const NativeDeviceExpert> expert,
    std::span<const std::uint16_t> input, float route) {
  if (!expert || input.size() != 5120 || !std::isfinite(route) || route < 0)
    throw std::invalid_argument("invalid native expert invocation");
  for (auto value : input)
    if (!std::isfinite(native::bf16_to_float(value)))
      throw std::invalid_argument("nonfinite expert input");
  impl_ = std::make_unique<Impl>(std::move(expert), input);
  auto &p = *impl_;
  auto *x = p.workspace.as<std::uint16_t>(), *g = x + 5120, *u = g + 2304,
       *h = u + 2304, *y = h + 2304;
  auto *qx = reinterpret_cast<std::uint8_t *>(y + 5120), *sx = qx + 5120,
       *qh = sx + 160, *sh = qh + 2304;
  auto *weights = p.expert->impl_->buffer.as<std::uint8_t>();
  const auto &offset = p.expert->impl_->offsets;
  checked(hipMemcpyAsync(x, p.input.data(), 5120 * 2, hipMemcpyHostToDevice,
                         p.stream));
  hipLaunchKernelGGL(gpu::activation_quant, dim3(40), dim3(128), 0, p.stream, x,
                     qx, sx, 160);
  hipLaunchKernelGGL(gpu::fp4_matvec, dim3(576), dim3(128), 0, p.stream, qx, sx,
                     weights + offset[0], weights + offset[1], g, 2304, 5120);
  hipLaunchKernelGGL(gpu::fp4_matvec, dim3(576), dim3(128), 0, p.stream, qx, sx,
                     weights + offset[2], weights + offset[3], u, 2304, 5120);
  hipLaunchKernelGGL(gpu::swiglu, dim3(18), dim3(128), 0, p.stream, g, u, h,
                     2304, route, 10.0f);
  hipLaunchKernelGGL(gpu::activation_quant, dim3(18), dim3(128), 0, p.stream, h,
                     qh, sh, 72);
  hipLaunchKernelGGL(gpu::fp4_matvec, dim3(1280), dim3(128), 0, p.stream, qh,
                     sh, weights + offset[4], weights + offset[5], y, 5120,
                     2304);
  checked(hipGetLastError());
}
NativeExpertRun::~NativeExpertRun() = default;
bool NativeExpertRun::ready() const {
  auto status = hipStreamQuery(impl_->stream);
  if (status == hipErrorNotReady)
    return false;
  checked(status);
  return true;
}
std::vector<std::uint16_t> NativeExpertRun::result() {
  checked(hipStreamSynchronize(impl_->stream));
  std::vector<std::uint16_t> output(5120);
  checked(hipMemcpy(output.data(), impl_->output(), 5120 * 2,
                    hipMemcpyDeviceToHost));
  return output;
}
} // namespace ds41
