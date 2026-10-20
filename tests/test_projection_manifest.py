"""CPU-only generated-wrapper provenance matching, without compiling kernels."""

from pathlib import Path
from types import SimpleNamespace
import tempfile
import unittest
from unittest.mock import patch
from ds41_f32_projection import FixedF32Projection


class ProjectionManifestTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.op = FixedF32Projection.__new__(FixedF32Projection)
        self.op.rows = 128

    def wrapper(self, filename, n, variant="a"):
        path = Path(self.temp.name) / filename
        path.write_text(
            f"""# aten.bmm.dtype, *bf16
def call(args):
    assert_size_stride(arg0, (128, 5120), (5120, 1))
    assert_size_stride(arg1, ({n}, 5120), (5120, 1))
    kernel.run(arg0, arg1, output, 1, 1, 1)
kernel = async_compile.triton('kernel', '# *fp32 geometry {n} variant {variant}')
"""
        )
        return SimpleNamespace(__file__=str(path))

    def test_equal_row_expert_dimensions_require_two_inputs(self):
        modules = [self.wrapper("target.py", 384), self.wrapper("mtp.py", 128)]
        with patch(
            "torch._inductor.codecache.PyCodeCache.modules", modules, create=True
        ):
            mtp = self.op._compiled_manifest(128, 5120)
            target = self.op._compiled_manifest(384, 5120)
        self.assertNotEqual(mtp["sha256"], target["sha256"])
        self.assertEqual(mtp["shape"], [128, 128, 5120])
        self.assertEqual(target["shape"], [128, 384, 5120])

    def test_duplicate_cache_paths_do_not_change_choice(self):
        first = self.wrapper("first.py", 128)
        second = self.wrapper("duplicate.py", 128)
        with patch(
            "torch._inductor.codecache.PyCodeCache.modules", [first], create=True
        ):
            original = self.op._compiled_manifest(128, 5120)
        with patch(
            "torch._inductor.codecache.PyCodeCache.modules",
            [first, second],
            create=True,
        ):
            repeated = self.op._compiled_manifest(128, 5120)
        self.assertEqual(original, repeated)

    def test_missing_and_distinct_choices_fail_closed(self):
        with patch("torch._inductor.codecache.PyCodeCache.modules", [], create=True):
            with self.assertRaisesRegex(RuntimeError, "found0"):
                self.op._compiled_manifest(128, 5120)
        modules = [
            self.wrapper("first.py", 128),
            self.wrapper("other.py", 128, "different"),
        ]
        with patch(
            "torch._inductor.codecache.PyCodeCache.modules", modules, create=True
        ):
            with self.assertRaisesRegex(RuntimeError, "found2"):
                self.op._compiled_manifest(128, 5120)


if __name__ == "__main__":
    unittest.main()
