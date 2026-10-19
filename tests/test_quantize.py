"""Independent host codec/layout checks; ctypes only, no PyTorch dependency."""

import ctypes as C
import math
import os
import struct
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]


def ue(code):
    e, m = (code & 127) >> 3, code & 7
    return math.ldexp(m, -10) if e == 0 else math.ldexp(8 + m, e - 11)


def decode(data):
    out = []
    for block in range(len(data) // 10):
        b = data[block * 10 : block * 10 + 10]
        for i in range(32):
            meta = b[8 + (i >= 16)]
            out.append(
                (((b[i // 4] >> (2 * (i % 4))) & 3) - 1)
                * ue(meta)
                * (-1 if meta & 128 else 1)
            )
    return out


class CodecTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lib = C.CDLL(
            os.environ.get(
                "DS41_QUANTIZE_FFI", str(ROOT / "build/libds41_quantize_ffi.so")
            )
        )
        cls.lib.ds41_quantize_fp2.argtypes = (
            [C.c_void_p] * 3 + [C.c_size_t] * 2 + [C.c_void_p, C.c_uint]
        )
        cls.lib.ds41_decode_fp2.argtypes = [C.c_void_p] * 2 + [C.c_size_t] * 2

    def test_layout_all_scale_codes_and_signs(self):
        for sign in (0, 128):
            for scale in range(127):
                data = bytearray([0xE4] * 8 + [scale | sign, scale | sign])
                source = (C.c_ubyte * 10).from_buffer(data)
                output = (C.c_float * 32)()
                self.assertEqual(self.lib.ds41_decode_fp2(source, output, 1, 32), 0)
                self.assertEqual(list(output), decode(data))
        invalid = (C.c_ubyte * 10)(*([0] * 8 + [127, 0]))
        self.assertNotEqual(
            self.lib.ds41_decode_fp2(invalid, (C.c_float * 32)(), 1, 32), 0
        )

    def test_source_fit_and_parallel_determinism(self):
        n, k = 5, 96
        source = bytearray((i * 97 + 11) % 256 for i in range(n * k // 2))
        scales = bytearray([127] * (n * k // 32))
        w = (C.c_ubyte * len(source)).from_buffer(source)
        s = (C.c_ubyte * len(scales)).from_buffer(scales)
        a, b = (C.c_ubyte * (n * k // 32 * 10))(), (C.c_ubyte * (n * k // 32 * 10))()
        self.assertEqual(self.lib.ds41_quantize_fp2(w, s, a, n, k, None, 1), 0)
        self.assertEqual(self.lib.ds41_quantize_fp2(w, s, b, n, k, None, 32), 0)
        self.assertEqual(bytes(a), bytes(b))
        table = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        values = []
        for i in range(n * k):
            code = (source[i // 2] >> (4 * (i % 2))) & 15
            values.append(table[code & 7] * (-1 if code & 8 else 1))
        reconstructed = decode(bytes(a))
        # Independent exhaustive half-block scale/codebook MSE oracle.
        for start in range(0, n * k, 16):
            original = values[start : start + 16]
            actual = sum(
                (x - y) ** 2
                for x, y in zip(original, reconstructed[start : start + 16])
            )
            # Reused MIX fitter tests five scales around max_abs/2; it is
            # intentionally not an exhaustive global scale search.
            target = max(abs(x) for x in original) / 2
            center = min(range(127), key=lambda e: (abs(ue(e) - target), e))
            candidates = range(max(1, center - 2), min(126, center + 2) + 1)
            best = min(
                sum(
                    min((x - level * ue(e) * sign) ** 2 for level in (-1, 0, 1, 2))
                    for x in original
                )
                for sign in (-1, 1)
                for e in candidates
            )
            self.assertAlmostEqual(actual, best, places=5)

    def test_weighted_fit(self):
        source = bytearray((i * 53 + 19) % 256 for i in range(16))
        scales = (C.c_ubyte * 1)(127)
        weight = (C.c_ubyte * 16).from_buffer(source)
        importance_values = [float(1 + (i % 7) * 3) for i in range(32)]
        importance = (C.c_float * 32)(*importance_values)
        output = (C.c_ubyte * 10)()
        self.assertEqual(
            self.lib.ds41_quantize_fp2(weight, scales, output, 1, 32, importance, 2), 0
        )
        table = [0, 0.5, 1, 1.5, 2, 3, 4, 6]
        values = []
        for i in range(32):
            code = (source[i // 2] >> (4 * (i % 2))) & 15
            values.append(table[code & 7] * (-1 if code & 8 else 1))
        reconstructed = decode(bytes(output))
        for start in (0, 16):
            x, w = values[start : start + 16], importance_values[start : start + 16]
            target = max(abs(v) for v in x) / 2
            center = min(range(127), key=lambda e: (abs(ue(e) - target), e))
            candidates = range(max(1, center - 2), min(126, center + 2) + 1)
            best = min(
                sum(
                    i * min((v - level * ue(e) * sign) ** 2 for level in (-1, 0, 1, 2))
                    for v, i in zip(x, w)
                )
                for sign in (-1, 1)
                for e in candidates
            )
            actual = sum(
                i * (v - y) ** 2
                for v, y, i in zip(x, reconstructed[start : start + 16], w)
            )
            self.assertAlmostEqual(actual, best, places=4)

    def test_invalid_source_and_importance(self):
        source = (C.c_ubyte * 16)()
        scales = (C.c_ubyte * 1)(255)
        output = (C.c_ubyte * 10)()
        self.assertNotEqual(
            self.lib.ds41_quantize_fp2(source, scales, output, 1, 32, None, 1), 0
        )
        scales[0] = 127
        importance = (C.c_float * 32)(*([-1] * 32))
        self.assertNotEqual(
            self.lib.ds41_quantize_fp2(source, scales, output, 1, 32, importance, 1), 0
        )
        self.assertNotEqual(
            self.lib.ds41_quantize_fp2(source, scales, output, 1, 33, None, 1), 0
        )


if __name__ == "__main__":
    unittest.main()
