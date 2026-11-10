"""CPU-only evidence gate tests, including plausible wrong-unit counter data."""
import copy
import importlib.util
from pathlib import Path
import unittest

spec = importlib.util.spec_from_file_location(
    "umc_calibration_gate", Path(__file__).parents[1] / "tools/umc_calibration_gate.py")
gate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(gate)


def phase(name, kind, footprint, logical, seconds=1.0):
    # Evenly striped known traffic plus a small read/write background.
    reads = 1024 * 1024 + (logical if kind in {"read", "cache_read"} else 0)
    if kind == "cache_read":
        reads = 1024 * 1024 + logical // 100
    writes = 1024 * 1024 + (logical if kind == "write" else 0)
    metadata = {"phase": name, "traffic_kind": kind, "buffer_bytes": footprint}
    return {
        "phase": name, "READY": metadata,
        "DONE": {**metadata, "gpu_ms": seconds * 1000,
                 "child_wall_ns": int(seconds * 1e9),
                 "logical_read_bytes": logical if kind in {"read", "cache_read"} else 0,
                 "logical_write_bytes": logical if kind == "write" else 0},
        "window_common_lower_ns": int(seconds * 1e9),
        "window_outer_upper_ns": int(seconds * 1e9) + 100_000,
        "delta": [{"umc": u, "mode": mode, "value": value // 16 // 64}
                  for u in range(16) for mode, value in
                  (("all", reads + writes), ("read", reads), ("write", writes))],
    }


def good_job():
    mib = 1024**2
    return {"phases": [phase("idle_before", "idle", 0, 0),
                       phase("read_small", "read", 512*mib, 128*1024*mib),
                       phase("read_large", "read", 1024*mib, 256*1024*mib, 2),
                       phase("write_small", "write", 512*mib, 128*1024*mib),
                       phase("write_large", "write", 1024*mib, 256*1024*mib, 2),
                       phase("cache", "cache_read", 8*mib, 128*1024*mib),
                       phase("idle_after", "idle", 0, 0)]}


class CalibrationGateTests(unittest.TestCase):
    def assertFails(self, job, text):
        result = gate.check_calibration(job)
        self.assertFalse(result["pass"])
        self.assertIn(text, "\n".join(result["failures"]))

    def test_known_traffic_and_cache_contrast_pass_without_mutation(self):
        job = good_job()
        original = copy.deepcopy(job)
        self.assertTrue(gate.check_calibration(job)["pass"])
        self.assertEqual(job, original)

    def test_wrong_32_byte_unit_does_not_pass_as_64(self):
        job = good_job()
        for p in job["phases"]:
            for c in p["delta"]:
                c["value"] *= 2
        self.assertFails(job, "64B/CAS")

    def test_direction_masks_cannot_both_count_all_traffic(self):
        job = good_job()
        for p in job["phases"]:
            totals = {c["umc"]: c["value"] for c in p["delta"] if c["mode"] == "all"}
            for c in p["delta"]:
                c["value"] = totals[c["umc"]]
        self.assertFails(job, "all != read + write")

    def test_missing_umc_and_duplicate_mode_fail(self):
        job = good_job()
        job["phases"][1]["delta"].pop()
        self.assertFails(job, "Missing counter")
        job = good_job()
        job["phases"][1]["delta"].append(job["phases"][1]["delta"][0])
        self.assertFails(job, "duplicate")

    def test_byte_ratio_changes_with_footprint_fail(self):
        job = good_job()
        for c in job["phases"][2]["delta"]:
            c["value"] = int(c["value"] * 0.7)
        self.assertFails(job, "64B/CAS")

    def test_cache_reuse_must_reduce_downstream_reads(self):
        job = good_job()
        job["phases"][-2] = phase("cache", "read", 8*1024**2, 128*1024**3)
        job["phases"][-2]["READY"]["traffic_kind"] = "cache_read"
        job["phases"][-2]["DONE"]["traffic_kind"] = "cache_read"
        self.assertFails(job, "no strong cache/DRAM")

    def test_busy_background_fails(self):
        job = good_job()
        for p in (job["phases"][0], job["phases"][-1]):
            for c in p["delta"]:
                c["value"] *= 100_000
        self.assertFails(job, "idle background exceeds")

    def test_short_or_skewed_windows_fail(self):
        job = good_job()
        job["phases"][1]["DONE"]["gpu_ms"] = 1
        self.assertFails(job, "measurement shorter")
        job = good_job()
        job["phases"][1]["window_outer_upper_ns"] *= 2
        self.assertFails(job, "snapshot skew")

    def test_missing_idle_bracket_fails(self):
        job = good_job()
        job["phases"].pop()
        self.assertFails(job, "bracketing idle")

    def test_nan_and_unknown_phase_fail(self):
        job = good_job()
        job["phases"][1]["DONE"]["gpu_ms"] = float("nan")
        self.assertFails(job, "invalid value")
        job = good_job()
        job["phases"][1]["READY"]["traffic_kind"] = "GEMM"
        self.assertFails(job, "Unknown calibration")


if __name__ == "__main__":
    unittest.main()
