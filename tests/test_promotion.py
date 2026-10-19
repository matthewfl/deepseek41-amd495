import unittest
from types import SimpleNamespace
from ds41_artifacts import ArtifactKey
from ds41_expert_versions import ExpertVersion, PrecisionManifest
from ds41_promotion import NativePromotions


class PromotionTests(unittest.TestCase):
    def test_known_zero_error_does_not_trigger_a_native_upgrade(self):
        key = ("main", 0, 1)
        manifest = PrecisionManifest()
        compact = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
        )
        manifest.publish(compact, expected=ExpertVersion(key))
        transitions = SimpleNamespace(
            paused=False,
            pending={},
            max_pending=1,
            stage=lambda *args, **options: self.fail("zero-benefit upgrade"),
        )
        retention = SimpleNamespace(
            preferred=lambda count: [ExpertVersion(key)], scores=lambda: {(0, 1): 1}
        )
        policy = NativePromotions(
            retention, manifest, transitions, quality_estimator=lambda version: 0.0
        )
        policy.tick()
        self.assertEqual(policy.stats()["zero_benefit_skips"], 1)

    def test_native_upgrade_waits_for_compact_publication_residence(self):
        now = [100.0]
        key = ("main", 0, 1)
        manifest = PrecisionManifest(clock=lambda: now[0])
        compact = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
        )
        manifest.publish(compact, expected=ExpertVersion(key))
        calls = []
        transitions = SimpleNamespace(
            paused=False,
            pending={},
            max_pending=1,
            stage=lambda *args, **options: calls.append(args) or object(),
        )
        policy = NativePromotions(
            SimpleNamespace(preferred=lambda count: [ExpertVersion(key)]),
            manifest,
            transitions,
            clock=lambda: now[0],
            min_residence_seconds=60,
        )
        now[0] = 159.0
        policy.tick()
        self.assertFalse(calls)
        now[0] = 161.0
        policy.tick()
        self.assertEqual(calls, [(ExpertVersion(key),)])

    def test_quality_benefit_reorders_within_memory_hot_set(self):
        from ds41_retention import RequestRetention
        from ds41_routes import Route

        retention = RequestRetention()
        retention.observe(
            [
                Route("request", 0, i, 0, (e,), "decode", i)
                for i, e in enumerate([1] * 9 + [2])
            ]
        )
        manifest = PrecisionManifest()
        for expert in (1, 2):
            key = ("main", 0, expert)
            manifest.publish(
                ExpertVersion(
                    key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
                ),
                expected=ExpertVersion(key),
            )
        calls = []
        transitions = SimpleNamespace(paused=False, pending={}, max_pending=1)

        def stage(target, **options):
            calls.append((target, options))
            transitions.pending[target.key] = object()
            return object()

        transitions.stage = stage
        policy = NativePromotions(
            retention,
            manifest,
            transitions,
            quality_estimator=lambda v: 0.01 if v.key[2] == 1 else 1.0,
        )
        policy.tick(capacity=2)
        self.assertEqual(
            calls, [(ExpertVersion(("main", 0, 2)), {"require_resident": True})]
        )
        transitions.pending.clear()
        policy.tick(capacity=1)
        self.assertEqual(calls[-1][0].key, ("main", 0, 1))
        self.assertEqual(manifest.snapshot().epoch, 2)

    def test_estimator_errors_fall_back_without_failing_staging(self):
        from ds41_retention import RequestRetention
        from ds41_routes import Route

        key = ("main", 0, 1)
        retention = RequestRetention()
        retention.observe([Route("request", 0, 0, 0, (1,), "decode", 0)])
        manifest = PrecisionManifest()
        manifest.publish(
            ExpertVersion(
                key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
            ),
            expected=ExpertVersion(key),
        )
        for invalid in (float("nan"), -1, True):
            transitions = SimpleNamespace(
                paused=False,
                pending={},
                max_pending=1,
                stage=lambda *args, **kwargs: object(),
            )
            policy = NativePromotions(
                retention, manifest, transitions, quality_estimator=lambda v: invalid
            )
            policy.tick()
            self.assertEqual(policy.staged, 1)
            self.assertEqual(policy.quality_errors, 1)

    def test_only_compact_hot_versions_stage_and_pause_stops_work(self):
        manifest = PrecisionManifest()
        key = ("main", 0, 1)
        compact = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
        )
        manifest.publish(compact, expected=ExpertVersion(key))
        calls = []

        def stage(target, **options):
            calls.append((target, options))
            return object()

        transitions = SimpleNamespace(
            paused=False, pending={}, max_pending=2, stage=stage
        )
        retention = SimpleNamespace(
            preferred=lambda count: [ExpertVersion(("main", 0, 0)), ExpertVersion(key)]
        )
        policy = NativePromotions(retention, manifest, transitions)
        policy.tick()
        self.assertEqual(calls, [(ExpertVersion(key), {"require_resident": True})])
        self.assertEqual(manifest.snapshot().version(key), compact)
        transitions.paused = True
        policy.tick()
        self.assertEqual(len(calls), 1)
        transitions.paused = False
        transitions.pending[key] = object()
        policy.tick()
        self.assertEqual(len(calls), 1)

    def test_stage_failure_is_background_and_retries_are_bounded(self):
        key = ("main", 0, 1)
        manifest = PrecisionManifest()
        compact = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
        )
        manifest.publish(compact, expected=ExpertVersion(key))

        def failed(*args, **kwargs):
            raise MemoryError("no transient headroom")

        transitions = SimpleNamespace(
            paused=False, pending={}, max_pending=1, stage=failed
        )
        now = [0]
        policy = NativePromotions(
            SimpleNamespace(preferred=lambda n: [ExpertVersion(key)]),
            manifest,
            transitions,
            clock=lambda: now[0],
        )
        policy.tick()
        policy.tick()
        self.assertEqual(policy.failed, 1)
        now[0] = 31
        policy.tick()
        self.assertEqual(policy.failed, 2)
        self.assertEqual(manifest.snapshot().version(key), compact)

    def test_memory_hot_set_capacity_excludes_lower_ranked_experts(self):
        from ds41_retention import RequestRetention
        from ds41_routes import Route

        retention = RequestRetention()
        retention.observe(
            [
                Route("request", 0, i, 0, (expert,), "decode", i)
                for i, expert in enumerate((1, 1, 2))
            ]
        )
        key = ("main", 0, 2)
        manifest = PrecisionManifest()
        compact = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
        )
        manifest.publish(compact, expected=ExpertVersion(key))
        calls = []

        def stage(target, **kwargs):
            calls.append(target)
            return object()

        transitions = SimpleNamespace(
            paused=False, pending={}, max_pending=1, stage=stage
        )
        policy = NativePromotions(retention, manifest, transitions)
        policy.tick(capacity=0)
        policy.tick(capacity=1)
        self.assertEqual(calls, [])
        policy.tick(capacity=2)
        self.assertEqual(calls, [ExpertVersion(key)])

    def test_cold_source_is_skipped(self):
        key = ("main", 0, 1)
        compact = ExpertVersion(
            key, ArtifactKey("a" * 64, "b" * 64, *key, "codec-v1"), "c" * 64
        )
        manifest = PrecisionManifest()
        manifest.publish(compact, expected=ExpertVersion(key))
        transitions = SimpleNamespace(
            paused=False, pending={}, max_pending=1, stage=lambda *args, **kwargs: None
        )
        policy = NativePromotions(
            SimpleNamespace(preferred=lambda n: [ExpertVersion(key)]),
            manifest,
            transitions,
        )
        policy.tick()
        self.assertEqual(policy.staged, 0)


if __name__ == "__main__":
    unittest.main()
