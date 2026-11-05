#!/usr/bin/env python3
"""CPU proof for finite IQ2 scale/sign arithmetic; does not qualify GPU code."""
import json

import numpy as np


def bf16_bits(values):
    bits = values.view(np.uint32)
    return ((bits + np.uint32(0x7FFF) + ((bits >> 16) & 1)) >> 16).astype(np.uint16)


def main():
    encodings = np.arange(65536, dtype=np.uint16)
    finite = encodings[(encodings & 0x7C00) != 0x7C00]
    half_scales = finite.view(np.float16).astype(np.float32)
    subscales = np.arange(16, dtype=np.float32) + np.float32(0.5)
    # Same two explicitly rounded F32 operations as the original decoder.
    scale = (half_scales[:, None] * subscales[None, :]) * np.float32(0.25)
    stored_scale = scale.copy()
    magnitudes = np.array([8, 25, 43], dtype=np.float32)
    positive = scale[:, :, None] * magnitudes
    counts = dict(finite_f16_encodings=int(finite.size), subscales=16,
                  magnitudes=3, signs=2, cases=0, f32_mismatches=0,
                  bf16_mismatches=0, bf16_lut_sign_mismatches=0,
                  signed_zero_cases=0)
    positive_bf16 = bf16_bits(positive)
    for sign in [np.float32(1), np.float32(-1)]:
        original = positive * sign
        transformed = stored_scale[:, :, None] * (magnitudes * sign)
        counts['cases'] += original.size
        counts['f32_mismatches'] += int(np.count_nonzero(
            original.view(np.uint32) != transformed.view(np.uint32)))
        counts['bf16_mismatches'] += int(np.count_nonzero(
            bf16_bits(original) != bf16_bits(transformed)))
        # A second candidate stores positive-magnitude BF16 values per scale
        # group, then flips the sign bit after lookup. Check that boundary too.
        sign_bit = np.uint16(0x8000 if sign < 0 else 0)
        counts['bf16_lut_sign_mismatches'] += int(np.count_nonzero(
            bf16_bits(original) != (positive_bf16 ^ sign_bit)))
        counts['signed_zero_cases'] += int(np.count_nonzero(original == 0))
    assert counts['cases'] == 6_094_848
    assert counts['f32_mismatches'] == counts['bf16_mismatches'] == 0
    assert counts['bf16_lut_sign_mismatches'] == 0
    print(json.dumps(dict(scope='CPU arithmetic only; excludes NaN/Inf F16 scales, '
                               'GPU lowering, packing, and serving performance',
                          numpy=np.__version__, **counts), indent=2))


if __name__ == '__main__':
    main()
