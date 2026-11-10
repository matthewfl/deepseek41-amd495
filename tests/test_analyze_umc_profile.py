import copy
import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from analyze_umc_profile import analyze, markdown
from test_umc_calibration_gate import good_job, phase


def receipt():
    calibration = good_job()
    calibration.update(name="calibration", PASS={"type": "PASS"}, exitcode=0)
    stage = phase("stage", "read", 1024**3, 16*1024**3, 2)
    for cell in stage["delta"]:
        cell["value"] = {"all": 4_000_000, "read": 3_000_000, "write": 1_000_000}[cell["mode"]]
    stage["DONE"].update(repeats=8, useful_flops_per_call=500_000_000_000)
    return {"status": "completed", "restoration": {"verified": True, "errors": []},
            "calibration_gate": {"pass": True}, "jobs": [calibration,
                {"name": "fixture", "PASS": {"type": "PASS"}, "exitcode": 0, "phases": [stage]}]}


class ProfileAnalysisTests(unittest.TestCase):
    def test_decimal_bytes_and_matched_duration(self):
        source = receipt()
        original = copy.deepcopy(source)
        result = analyze(source)
        row = result["rows"][0]
        self.assertEqual(row["event_ms_per_call"], 250)
        self.assertEqual(row["GB_per_call"]["read"], .384)
        self.assertEqual(row["GB_per_call"]["write"], .128)
        self.assertEqual(row["GB_per_event_second"]["all"], 2.048)
        self.assertEqual(row["useful_TF_per_event_second"], 2)
        self.assertIn("0.38400|0.12800|2.05|2.000", markdown(result))
        self.assertEqual(source, original)

    def test_missing_completion_or_restoration_rejected(self):
        for patch in ({"status": "terminal_failure"}, {"restoration": {"verified": False}}):
            source = receipt()
            source.update(patch)
            with self.assertRaises(ValueError):
                analyze(source)

    def test_calibration_failure_and_nonzero_child_rejected(self):
        source = receipt()
        source["calibration_gate"]["pass"] = False
        with self.assertRaises(ValueError):
            analyze(source)
        source = receipt()
        source["jobs"][-1]["exitcode"] = 1
        with self.assertRaises(ValueError):
            analyze(source)

    def test_counter_masks_must_close_in_stage_too(self):
        source = receipt()
        source["jobs"][-1]["phases"][0]["delta"][0]["value"] *= 10
        with self.assertRaisesRegex(ValueError, "direction-mask"):
            analyze(source)


if __name__ == "__main__":
    unittest.main()
