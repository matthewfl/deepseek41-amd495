#include "ds41/native_formats.hpp"
#include "rocmfpx.h"
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <thread>
#include <vector>

namespace {
thread_local std::string error;
bool dimensions(std::size_t rows, std::size_t cols) {
  return rows && rows <= (1u << 20) && cols && cols <= 8192 && cols % 32 == 0;
}
}
#define EXPORT extern "C" __attribute__((visibility("default")))
EXPORT const char *ds41_quantize_error() { return error.c_str(); }
EXPORT int ds41_quantize_fp2(const std::uint8_t *weights,
                            const std::uint8_t *scales, std::uint8_t *out,
                            std::size_t rows, std::size_t cols,
                            const float *importance, unsigned workers) noexcept {
  error.clear();
  if (!weights || !scales || !out || !dimensions(rows, cols) ||
      !workers || workers > 32) {
    error = "invalid FP2 quantizer buffers/dimensions/workers";
    return 1;
  }
  if (importance) {
    for (std::size_t k = 0; k < cols; ++k)
      if (!std::isfinite(importance[k]) || importance[k] < 0) {
        error = "importance must be finite and nonnegative";
        return 1;
      }
  }
  try {
    std::atomic_size_t next{0};
    std::atomic_bool failed{false};
    {
      std::vector<std::jthread> threads;
      for (unsigned worker = 0; worker < std::min<std::size_t>(workers, rows); ++worker) {
        threads.emplace_back([&] {
          try {
            std::vector<float> row(cols);
            while (!failed.load()) {
              const auto n = next.fetch_add(1);
              if (n >= rows) break;
              for (std::size_t k = 0; k < cols; ++k) {
                unsigned code = (weights[n*(cols/2)+k/2] >> (4*(k%2))) & 15;
                row[k] = ds41::native::e2m1_to_float(std::uint8_t(code)) *
                         ds41::native::e8m0_to_float(scales[n*(cols/32)+k/32]);
                if (!std::isfinite(row[k])) { failed = true; return; }
              }
              // Reuse the existing two-codebook fitter. The second sorted
              // book is the negated first book in reverse code order. Convert
              // its indices back to ROCMFP2S signed-half scale semantics.
              constexpr std::uint16_t books[8] = {
                  0xbf80, 0, 0x3f80, 0x4000, 0xc000, 0xbf80, 0, 0x3f80};
              auto *blocks = reinterpret_cast<block_rocmfp2 *>(out+n*(cols/32)*10);
              if (!rocmfpx_quantize_row_fp2_mix_ref(row.data(), blocks,
                      static_cast<std::int64_t>(cols), books, importance)) {
                failed = true;
                return;
              }
              for (std::size_t block = 0; block < cols/32; ++block)
                for (int half = 0; half < 2; ++half)
                  if (blocks[block].e[half] & 128)
                    for (int byte = half*4; byte < (half+1)*4; ++byte)
                      blocks[block].qs[byte] ^= 255;
            }
          } catch (...) { failed = true; }
        });
      }
    } // joins before publication/failure reporting
    if (failed) {
      error = "FP2 quantization failed (invalid source or worker allocation)";
      return 1;
    }
    return 0;
  } catch (const std::exception &exc) {
    error = exc.what();
    return 1;
  }
}
EXPORT int ds41_decode_fp2(const std::uint8_t *weights, float *out,
                          std::size_t rows, std::size_t cols) noexcept {
  error.clear();
  if (!weights || !out || !dimensions(rows, cols)) {
    error = "invalid FP2 decode buffers/dimensions";
    return 1;
  }
  // UE4M3 0x7f is invalid; bit 7 selects the signed codebook.
  for (std::size_t block = 0; block < rows*(cols/32); ++block)
    if ((weights[block*10+8] & 127) == 127 ||
        (weights[block*10+9] & 127) == 127) {
      error = "invalid FP2 scale code";
      return 1;
    }
  for (std::size_t n = 0; n < rows; ++n)
    rocmfpx_dequantize_row_fp2(
        reinterpret_cast<const block_rocmfp2 *>(weights+n*(cols/32)*10),
        out+n*cols, static_cast<std::int64_t>(cols));
  return 0;
}
