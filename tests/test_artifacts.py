"""Atomic sidecar persistence, corruption and provenance contracts."""

from dataclasses import replace
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch
from ds41_artifacts import ArtifactKey, SidecarStore


class ArtifactTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.store = SidecarStore(self.directory.name)
        self.key = ArtifactKey("a" * 64, "b" * 64, "main", 0, 7, "test-v1")
        self.shapes = dict(w1=(32, 64), w2=(64, 32), w3=(32, 64))
        self.payloads = {
            name: bytes([0xE4] * 8 + [64, 192]) * (n * k // 32)
            for name, (n, k) in self.shapes.items()
        }

    def test_roundtrip_versions_and_restart(self):
        self.assertIsNone(self.store.get(self.key))
        version = self.store.put(self.key, self.shapes, self.payloads)
        recovered = SidecarStore(self.directory.name).get(self.key)
        self.assertEqual(recovered.payloads, self.payloads)
        self.assertEqual(recovered.record_id, version)
        self.assertEqual(self.store.put(self.key, self.shapes, self.payloads), version)
        changed = dict(self.payloads)
        changed["w1"] = bytes([0x55] * 8 + [64, 192]) * 64
        updated = self.store.put(self.key, self.shapes, changed)
        self.assertNotEqual(version, updated)
        self.assertEqual(self.store.get(self.key).record_id, updated)
        self.assertEqual(
            self.store.read_record(self.key, version).payloads, self.payloads
        )

    def test_interrupted_reference_preserves_old_version(self):
        old = self.store.put(self.key, self.shapes, self.payloads)
        changed = dict(self.payloads)
        changed["w1"] = bytes([0x55] * 8 + [64, 192]) * 64
        with patch(
            "ds41_artifacts.os.replace",
            side_effect=OSError("injected crash before ref replacement"),
        ):
            with self.assertRaises(OSError):
                self.store.put(self.key, self.shapes, changed)
        self.assertEqual(self.store.get(self.key).record_id, old)
        self.assertFalse(list(Path(self.directory.name).rglob(".pending-*")))
        self.assertEqual(len(list(self.store.records.glob("*.dse"))), 2)

    def test_corruption_and_provenance(self):
        version = self.store.put(self.key, self.shapes, self.payloads)
        with self.assertRaises(ValueError):
            self.store.read_record(replace(self.key, source_sha256="c" * 64), version)
        self.assertIsNone(
            self.store.get(replace(self.key, calibration_sha256="d" * 64))
        )
        path = self.store.records / (version + ".dse")
        value = bytearray(path.read_bytes())
        value[-1] ^= 1
        path.write_bytes(value)
        with self.assertRaises(ValueError):
            self.store.get(self.key)

    def test_disk_quota_counts_retained_versions(self):
        version = self.store.put(self.key, self.shapes, self.payloads)
        used = sum(p.stat().st_size for p in self.store.records.iterdir())
        limited = SidecarStore(self.directory.name, max_store_bytes=used)
        self.assertEqual(limited.put(self.key, self.shapes, self.payloads), version)
        changed = dict(self.payloads)
        changed["w1"] = bytes([0x55] * 8 + [64, 192]) * 64
        with self.assertRaises(OSError):
            limited.put(self.key, self.shapes, changed)
        self.assertEqual(limited.get(self.key).record_id, version)

    def test_bounds_and_reserved_codes(self):
        with self.assertRaises(MemoryError):
            SidecarStore(self.directory.name, max_record_bytes=100).put(
                self.key, self.shapes, self.payloads
            )
        bad = dict(self.payloads)
        value = bytearray(bad["w1"])
        value[8] = 255
        bad["w1"] = bytes(value)
        with self.assertRaises(ValueError):
            self.store.put(self.key, self.shapes, bad)
        with self.assertRaises(ValueError):
            self.store.put(
                replace(self.key, source_identity="../oops"), self.shapes, self.payloads
            )
        with self.assertRaises(ValueError):
            self.store.put(self.key, dict(self.shapes, w2=(32, 32)), self.payloads)
        (self.store.refs / self.key.id).write_text("../outside\n")
        with self.assertRaises(ValueError):
            self.store.get(self.key)


if __name__ == "__main__":
    unittest.main()
