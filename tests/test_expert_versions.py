"""Transaction view immutability independent of GPU cache lifetime."""

import unittest
from ds41_artifacts import ArtifactKey
from ds41_expert_versions import ExpertVersion, PrecisionManifest, PrecisionSnapshot


class VersionTests(unittest.TestCase):
    def test_snapshot_stability_and_compare_publish(self):
        manifest = PrecisionManifest()
        key = ("main", 0, 7)
        native = ExpertVersion(key)
        low = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
        )
        before = manifest.snapshot()
        self.assertEqual(before.version(key), native)
        self.assertTrue(manifest.publish(low, expected=native))
        during = manifest.snapshot()
        self.assertEqual(before.version(key), native)
        self.assertEqual(during.version(key), low)
        self.assertEqual(during.epoch, 1)
        self.assertFalse(manifest.publish(native, expected=native))
        self.assertTrue(manifest.publish(native, expected=low))
        self.assertEqual(during.version(key), low)
        self.assertEqual(manifest.snapshot().epoch, 2)
        with self.assertRaises(TypeError):
            during.versions[key] = native

    def test_snapshot_defensively_copies_input(self):
        key = ("main", 1, 3)
        versions = {key: ExpertVersion(key)}
        snapshot = PrecisionSnapshot(0, versions)
        versions.clear()
        self.assertIn(key, snapshot.versions)

    def test_expert_and_record_identity(self):
        with self.assertRaises(ValueError):
            ExpertVersion(("main", 0, 1), record_id="a" * 64)
        key = ArtifactKey("a" * 64, "b" * 64, "main", 0, 2, "codec-v1")
        with self.assertRaises(ValueError):
            ExpertVersion(("main", 0, 1), key, "c" * 64)
        with self.assertRaises(ValueError):
            ExpertVersion(("main", 0, 2), key, "../x")


if __name__ == "__main__":
    unittest.main()
