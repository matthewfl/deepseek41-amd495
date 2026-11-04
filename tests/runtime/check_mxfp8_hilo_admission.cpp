#include "deepseek4/mxfp8_hilo_admission.h"
#include "ggml-ds41-mxfp8-hilo.h"
#include <array>
#include <cassert>
#include <bit>
#include <cmath>
int main() {
    using luce::deepseek4::mxfp8_hilo_payload_admissible;
    std::array<unsigned char, 264> block{};
    for (int j = 0; j < 8; ++j) block[j] = 120;
    for (int j = 0; j < 256; ++j) block[8 + j] = (j % 127) | (j & 128);
    assert(mxfp8_hilo_payload_admissible(block.data(), block.size()));
    assert(!mxfp8_hilo_payload_admissible(nullptr, block.size()));
    assert(!mxfp8_hilo_payload_admissible(block.data(), 263));
    block[8] = 127; assert(!mxfp8_hilo_payload_admissible(block.data(), block.size()));
    block[8] = 255; assert(!mxfp8_hilo_payload_admissible(block.data(), block.size()));
    block[8] = 1; block[0] = 0; assert(!mxfp8_hilo_payload_admissible(block.data(), block.size()));
    block[8] = 0; block[0] = 255; assert(!mxfp8_hilo_payload_admissible(block.data(), block.size()));
    // Independent physical FP64 decode exhausts all scale/code pairs. Check
    // float representability and BF16 bit alignment rather than the scan formula.
    for (int scale = 0; scale < 256; ++scale) for (int code = 0; code < 256; ++code) {
        block.fill(0); block[0] = scale; block[8] = code;
        const int mag = code & 127, ex = mag >> 3, man = mag & 7;
        const double exact = std::ldexp(double(ex ? 8 + man : man) * (code & 128 ? -1 : 1), scale + (ex ? ex - 137 : -136));
        const float value = float(exact); const auto bits = std::bit_cast<unsigned>(value);
        const bool expected = scale <= 246 && mag != 127 && std::isfinite(value) && double(value) == exact &&
            !(bits & 65535) && (value == 0 || (bits & 0x7f800000));
        assert(mxfp8_hilo_payload_admissible(block.data(), block.size()) == expected);
    }
    assert(ggml_ds41_mxfp8_hilo_scratch_bytes(2, 8192, 5120, 12) == 393216);
    assert(ggml_ds41_mxfp8_hilo_scratch_bytes(2, 8192, 5120, 8)==262144);
    assert(!ggml_ds41_mxfp8_hilo_scratch_bytes(2, 8192, 5120, 7));
    assert(!ggml_ds41_mxfp8_hilo_scratch_bytes(2, 8192, 5120, 13));
    assert(!ggml_ds41_mxfp8_hilo_scratch_bytes(1, 8192, 5120, 12));
}
