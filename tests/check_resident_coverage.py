"""CPU control-state tests: admission, no-IO snapshots, pressure safety."""

import unittest
from collections import OrderedDict
import threading
from ds41_gpu_experts import GpuExpertPool, _Version
from ds41_resident_coverage import ResidentCoverage, storage_key
from ds41_expert_versions import ExpertVersion, PrecisionSnapshot
from ds41_artifacts import ArtifactKey


def compact(expert):
    return ExpertVersion(
        ("main", 0, expert),
        ArtifactKey("a" * 64, "b" * 64, "main", 0, expert, "fixture"),
        "c" * 64,
    )


def fixture():
    pool = object.__new__(GpuExpertPool)
    pool._lock = threading.RLock()
    pool._closed = False
    pool.budget = 100
    pool._resident = 30
    pool._reserved = 0
    pool.evictions = pool.hits = 0
    pool._preferred_versions = set()
    pool._versions = OrderedDict(
        (storage_key(compact(e)), _Version(object(), 10, 0)) for e in range(3)
    )
    pool.coverage = ResidentCoverage(pool, clock=lambda: 100)
    return pool


class CoverageTests(unittest.TestCase):
    def test_admission_is_complete_atomic_and_bounded(self):
        p = fixture()
        refs = [compact(e) for e in range(3)]
        with self.assertRaises(ValueError):
            p.coverage.admit(refs[:2], required_keys=[v.key for v in refs])
        self.assertFalse(p.coverage.baselines)
        p.budget = 20
        with self.assertRaises(MemoryError):
            p.coverage.admit(refs, required_keys=[v.key for v in refs])
        self.assertFalse(p.coverage.baselines)
        p.budget = 100
        self.assertEqual(
            p.coverage.admit(refs, required_keys=[v.key for v in refs]), 30
        )
        p.set_budget(0, reclaim=False)
        self.assertEqual(p._resident, 30)
        self.assertEqual(p.evictions, 0)

    def test_snapshot_pins_upgrades_and_uses_fallback_without_io(self):
        p = fixture()
        refs = [compact(e) for e in range(3)]
        p.coverage.admit(refs, required_keys=[v.key for v in refs])
        upgrade = ExpertVersion(refs[0].key)
        value = _Version(object(), 20, 0)
        p._versions[storage_key(upgrade)] = value
        p._resident += 20
        view = p.coverage.snapshot(PrecisionSnapshot(4, {}))
        self.assertEqual(view.snapshot.version(refs[0].key), upgrade)
        self.assertEqual(view.snapshot.version(refs[1].key), refs[1])
        self.assertEqual(value.pins, 1)
        result = p.handle_memory_pressure(severe=True, target_bytes=0)
        self.assertEqual(result["evicted"], [])
        self.assertEqual(p._resident, 50)
        view.close()
        view.close()
        self.assertEqual(value.pins, 0)
        self.assertEqual(p.coverage.active_snapshots, 0)
        p.handle_memory_pressure(severe=False, target_bytes=0)
        self.assertEqual(p._resident, 50)

    def test_severe_pressure_evicts_cold_rare_after_other_allocations(self):
        p = fixture()
        refs = [compact(e) for e in range(3)]
        p.coverage.admit(refs, required_keys=[v.key for v in refs])
        p.coverage.observe([refs[0].key] * 9, request_id="hot")
        p.coverage.observe([refs[1].key], request_id="recent")
        result = p.handle_memory_pressure(severe=True, target_bytes=20)
        self.assertEqual(result["evicted"], [refs[2].key])
        self.assertEqual(p._resident, 20)
        with self.assertRaises(MemoryError):
            p.coverage.snapshot(PrecisionSnapshot(1, {}))
        self.assertEqual(p.coverage.stats()["routed_occurrences"], 10)

    def test_inflight_baseline_not_freed(self):
        p = fixture()
        refs = [compact(e) for e in range(3)]
        p.coverage.admit(refs, required_keys=[v.key for v in refs])

        class Pending:
            def query(self):
                return False

        for value in p._versions.values():
            value.events.append(Pending())
        result = p.handle_memory_pressure(severe=True, target_bytes=0)
        self.assertEqual(result["unreclaimed_bytes"], 30)
        self.assertEqual(p._resident, 30)


if __name__ == "__main__":
    unittest.main()
