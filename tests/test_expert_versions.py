"""Transaction view immutability independent of GPU cache lifetime."""

import unittest
from ds41_artifacts import ArtifactKey
from ds41_expert_versions import ExpertVersion, PrecisionManifest, PrecisionSnapshot


class VersionTests(unittest.TestCase):
    def test_batch_publication_is_atomic_and_one_epoch(self):
        manifest = PrecisionManifest()
        keys = [("main", 0, e) for e in (0, 1)]
        native = [ExpertVersion(k) for k in keys]
        compact = [
            ExpertVersion(k, ArtifactKey("a" * 64, "b" * 64, *k, "codec-v1"), "c" * 64)
            for k in keys
        ]
        old = manifest.snapshot()
        self.assertTrue(manifest.publish_many(zip(compact, native)))
        self.assertEqual(manifest.epoch, 1)
        self.assertEqual([manifest.snapshot().version(k) for k in keys], compact)
        self.assertEqual([old.version(k) for k in keys], native)
        self.assertFalse(
            manifest.publish_many([(native[0], compact[0]), (native[1], native[1])])
        )
        self.assertEqual([manifest.snapshot().version(k) for k in keys], compact)
        with self.assertRaises(ValueError):
            manifest.publish_many([(native[0], compact[0]), (native[0], compact[0])])
        self.assertEqual(manifest.epoch, 1)
        self.assertTrue(manifest.publish_many(zip(compact, compact)))
        self.assertEqual(manifest.epoch, 1)

    def test_batch_bad_clock_does_not_change_any_version(self):
        now = [100.0]
        manifest = PrecisionManifest(clock=lambda: now[0])
        key = ("main", 0, 0)
        native = ExpertVersion(key)
        compact = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
        )
        now[0] = 99
        with self.assertRaises(ValueError):
            manifest.publish_many([(compact, native)])
        self.assertEqual(manifest.epoch, 0)
        self.assertEqual(manifest.snapshot().version(key), native)

    def test_residence_timestamp_changes_only_on_successful_version_change(self):
        now = [100.0]
        manifest = PrecisionManifest(clock=lambda: now[0])
        key = ("main", 0, 7)
        native = ExpertVersion(key)
        low = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
        )
        self.assertEqual(manifest.changed_at(key), 100)
        now[0] = 110
        self.assertTrue(manifest.publish(low, expected=native))
        now[0] = 120
        self.assertTrue(manifest.publish(low, expected=low))
        self.assertFalse(manifest.publish(native, expected=native))
        self.assertEqual(manifest.changed_at(key), 110)
        for invalid in (float("nan"), 109):
            now[0] = invalid
            with self.assertRaises(ValueError):
                manifest.publish(native, expected=low)
            self.assertEqual(manifest.snapshot().version(key), low)
            self.assertEqual(manifest.snapshot().epoch, 1)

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
