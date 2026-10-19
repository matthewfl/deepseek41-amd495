"""Bounded external-release geometry, payload identity and mutation rejection."""

import hashlib
from pathlib import Path
import struct
import tempfile
import unittest
from ds41_compact_gguf import CompactHeader


def fixture(path, *, dtype=107, truncate=0):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 3, 0))
    size = 128 * 128 // 32 * 10
    for i, surface in enumerate(("gate", "up", "down")):
        name = f"blk.0.ffn_{surface}_exps.weight".encode()
        header.extend(struct.pack("<Q", len(name)) + name)
        header.extend(struct.pack("<IQQQIQ", 3, 128, 128, 1, dtype, i * size))
    start = (len(header) + 31) // 32 * 32
    payload = b"".join(bytes([i]) * size for i in range(3))
    data = bytes(header) + b"\0" * (start - len(header)) + payload
    path.write_bytes(data[:-truncate] if truncate else data)
    return start, size


class CompactReleaseTests(unittest.TestCase):
    def test_layout_and_payload_hashes(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "release.gguf"
            start, size = fixture(path)
            header = CompactHeader(path)
            try:
                for i, name in enumerate(("w1", "w3", "w2")):
                    part = header.expert(0, 0)[name]
                    self.assertEqual(part["file_offset"], start + i * size)
                    self.assertEqual(
                        part["sha256"], hashlib.sha256(bytes([i]) * size).hexdigest()
                    )
                    self.assertEqual(part["shape"], (128, 4, 10))
                with self.assertRaises(ValueError):
                    header.expert_layout(0, 1)
                with self.assertRaises(ValueError):
                    header.expert_layout(0, -1)
            finally:
                header.close()

    def test_mutated_or_replaced_file_rejected(self):
        for replace in (False, True):
            with self.subTest(replace=replace), tempfile.TemporaryDirectory() as root:
                path = Path(root) / "release.gguf"
                fixture(path)
                header = CompactHeader(path)
                try:
                    if replace:
                        other = path.with_suffix(".new")
                        fixture(other)
                        other.replace(path)
                    else:
                        with path.open("r+b") as stream:
                            stream.seek(-1, 2)
                            stream.write(b"\xff")
                    with self.assertRaisesRegex(ValueError, "changed"):
                        header.expert_layout(0, 0)
                finally:
                    header.close()

    def test_bad_format_and_truncated_payload_rejected(self):
        for options in ({"dtype": 106}, {"truncate": 1}):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as root:
                path = Path(root) / "release.gguf"
                fixture(path, **options)
                header = CompactHeader(path)
                try:
                    with self.assertRaises(ValueError):
                        header.expert_layout(0, 0)
                finally:
                    header.close()


if __name__ == "__main__":
    unittest.main()
