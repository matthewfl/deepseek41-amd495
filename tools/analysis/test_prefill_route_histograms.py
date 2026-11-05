#!/usr/bin/env python3
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

spec = importlib.util.spec_from_file_location("hist", Path(__file__).with_name("prefill_route_histograms.py"))
hist = importlib.util.module_from_spec(spec)
spec.loader.exec_module(hist)


def sample(band=65536, layer=0):
    return {"schema": 1, "diagnostic_only": True, "band_anchor": band,
            "coordinator_position": band, "layer": layer, "epoch": 5, "tokens": 6,
            "routes": 6, "experts": 6, "threshold": 65, "total_routes": 36,
            "native_routes": 18, "compact_routes": 18, "readback_bytes": 34,
            "members": [{"slot": 2, "packed_offset": 0, "first_position": band + 2, "rows": 6}],
            "expert_counts": [6] * 6, "formats": [4, 16, 4, 16, 4, 16]}


class HistogramTests(unittest.TestCase):
    def test_validate_and_padding(self):
        r = hist.validate(sample())
        self.assertEqual(r["all"]["routes"], 36)
        self.assertEqual(r["all"]["k16_padded_rows"], 96)
        self.assertEqual(r["all"]["bn_staging_padded_rows"], 384)
        self.assertEqual(r["native"]["routes"], 18)
        self.assertEqual(r["all"]["top"]["8"]["route_fraction"], 1)
        d = hist.distribution([(129, 16), (64, 4), (0, 16)], 65)
        self.assertEqual((d["k16_padded_rows"], d["bn_staging_padded_rows"]), (208, 320))
        self.assertEqual((d["big_descriptors"], d["small_descriptors"]), (2, 1))

    def test_malformed(self):
        for key, value in [("native_routes", 17), ("total_routes", 35), ("formats", [3] * 6),
                           ("expert_counts", [7, 5, 6, 6, 6, 6]), ("threshold", 66),
                           ("readback_bytes", 0), ("layer", 40), ("tokens", True)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                d = sample(); d[key] = value; hist.validate(d)
        for key, value in [("packed_offset", 1), ("rows", 5), ("first_position", 65535)]:
            with self.subTest(key=key), self.assertRaises(ValueError):
                d = sample(); d["members"][0][key] = value; hist.validate(d)

    def test_nonaligned_members_recorded(self):
        d = sample(); d["tokens"] = 12; d["total_routes"] = 72
        d["expert_counts"] = [12] * 6; d["native_routes"] = d["compact_routes"] = 36
        d["members"].append({"slot": 0, "packed_offset": 6, "first_position": 65540, "rows": 6})
        self.assertFalse(hist.validate(d)["member_positions_aligned"])
        d["members"][1]["slot"] = 2
        with self.assertRaises(ValueError): hist.validate(d)

    def test_partial_hashes_invalid_and_complete(self):
        with tempfile.TemporaryDirectory() as name:
            path = Path(name)
            a = hist.analyze(path)
            self.assertEqual(a["coverage"]["status"], "partial")
            self.assertEqual(len(a["coverage"]["missing_keys"]), 120)
            for b in hist.BANDS:
                for layer in range(40):
                    (path / f"band{b}-layer{layer}.json").write_text(json.dumps(sample(b, layer)))
            a = hist.analyze(path)
            self.assertTrue(a["coverage"]["all_120_keys_present"])
            self.assertEqual(a["whole_observed"]["all"]["routes"], 120 * 36)
            self.assertEqual(len(a["inputs"][0]["sha256"]), 64)
            (path / "incomplete.json").write_text("{")
            a = hist.analyze(path)
            self.assertEqual(a["coverage"]["status"], "partial")
            self.assertEqual(len(a["coverage"]["invalid_files"]), 1)

    def test_aggregate_top_is_sum_of_per_record(self):
        a = hist.validate(sample()); b = copy.deepcopy(a)
        self.assertEqual(hist.aggregate([a, b])["all"]["top"]["8"]["routes"], 72)


if __name__ == "__main__": unittest.main()
