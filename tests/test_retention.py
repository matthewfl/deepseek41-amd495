"""Soft preferences must preserve budget enforcement and in-flight safety."""

from collections import OrderedDict
from types import SimpleNamespace
import threading
import unittest
from ds41_gpu_experts import GpuExpertPool, _Version
from ds41_expert_versions import ExpertVersion


class RetentionTests(unittest.TestCase):
    def pool(self):
        p = GpuExpertPool.__new__(GpuExpertPool)
        p._lock = threading.RLock()
        p._closed = False
        p.checkpoint = SimpleNamespace(
            tensors={f"layers.0.ffn.experts.{i}.w1.weight": {} for i in range(3)},
            metadata={},
        )
        p._versions = OrderedDict(
            (("main", 0, i), _Version(object(), 1, 0)) for i in range(3)
        )
        p._preferred_versions = set()
        p._resident, p._reserved, p.budget, p.evictions = 3, 0, 2, 0
        return p

    def test_resident_acquire_never_loads_or_evicts(self):
        p = self.pool()
        p.hits = 0
        self.assertIsNone(p.acquire_resident_version(ExpertVersion(("main", 0, 99))))
        lease = p.acquire_resident_version(ExpertVersion(("main", 0, 0)))
        self.assertEqual(p._versions[("main", 0, 0)].pins, 1)
        self.assertEqual(p.hits, 1)
        lease.close()
        self.assertEqual(p._versions[("main", 0, 0)].pins, 0)
        self.assertEqual(len(p._versions), 3)

    def test_cold_lru_first_and_budget_can_evict_hot(self):
        p = self.pool()
        p.set_preferred_versions([ExpertVersion(("main", 0, 0))])
        p._trim()
        self.assertEqual(list(p._versions), [("main", 0, 0), ("main", 0, 2)])
        p.budget = 0
        p._trim()
        self.assertEqual(p._resident, 0)
        self.assertEqual(len(p._versions), 0)

    def test_leases_and_events_override_preferences(self):
        p = self.pool()
        p.set_preferred_versions([ExpertVersion(("main", 0, 0))])
        p._versions[("main", 0, 1)].pins = 1
        p._versions[("main", 0, 2)].events = [SimpleNamespace(query=lambda: False)]
        p._trim()
        self.assertNotIn(("main", 0, 0), p._versions)
        self.assertEqual(p._resident, 2)

    def test_default_lru_and_invalid_update_atomic(self):
        p = self.pool()
        p._trim()
        self.assertNotIn(("main", 0, 0), p._versions)
        original = p._preferred_versions.copy()
        with self.assertRaises(ValueError):
            p.set_preferred_versions([ExpertVersion(("main", 0, 1)), "invalid"])
        self.assertEqual(p._preferred_versions, original)
        with self.assertRaises(ValueError):
            p.set_preferred_versions([ExpertVersion(("main", 0, 99))])


if __name__ == "__main__":
    unittest.main()
