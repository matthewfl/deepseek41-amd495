from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
from qualify_native_cache import assess_restores, assess_shared_prefix


class NativeCacheAssessmentTests(unittest.TestCase):
    def test_ram_hit_is_not_disk_restore_evidence(self):
        results = [{"usage": {"timings": {"cached_prefix_tokens": 1000}}}]
        metrics = {"enabled": True, "loads": 0, "load_failures": 0}
        self.assertTrue(assess_restores(results, metrics, metrics, 512))

    def test_requires_every_continuation_and_unchanged_failure_counter(self):
        results = [{"usage": {"timings": {"cached_prefix_tokens": 1000}}}] * 3
        before = {"enabled": True, "loads": 4, "load_failures": 2}
        after = {"enabled": True, "loads": 7, "load_failures": 2}
        self.assertFalse(assess_restores(results, before, after, 512))
        self.assertTrue(assess_restores(results, before, dict(after, loads=6), 512))
        self.assertTrue(assess_restores(results, before, dict(after, load_failures=3), 512))
        self.assertTrue(assess_restores(results + [{}], before, dict(after, loads=8), 512))
        self.assertTrue(assess_restores(results, before, dict(after, backpressure_waits=1), 512))

    def test_shared_prefix_requires_concurrency_and_real_ram_reuse(self):
        results=[{"usage":{"prompt_tokens":2460,"timings":{"cached_prefix_tokens":0}}}]
        results += [{"usage":{"prompt_tokens":2460,"timings":{"cached_prefix_tokens":2450}}} for _ in range(2)]
        metrics={"enabled":True,"loads":3}
        self.assertFalse(assess_shared_prefix(results,metrics,metrics,2))
        self.assertFalse(assess_shared_prefix(results,dict(metrics,enabled=False),dict(metrics,enabled=False),2))
        self.assertTrue(assess_shared_prefix(results,{}, {},2))
        self.assertTrue(assess_shared_prefix(results,metrics,dict(metrics,loads=5),2))
        self.assertTrue(assess_shared_prefix(results,metrics,metrics,1))
        results[2]["usage"]["timings"]["cached_prefix_tokens"]=0
        self.assertTrue(assess_shared_prefix(results,metrics,metrics,2))


if __name__ == "__main__":
    unittest.main()
