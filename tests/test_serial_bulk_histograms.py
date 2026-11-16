import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / "tools/analysis/serial_bulk_histograms.py"
SPEC = importlib.util.spec_from_file_location("serial_bulk_histograms", PATH)
M = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(M)


def capture(tokens=64, layer=0):
    counts = [tokens] * 6
    return dict(schema=1, diagnostic_only=True, serial=True, tokens=tokens,
                experts=6, routes=6, expert_counts=counts, formats=[1, 4, 16, 1, 4, 16],
                threshold=65, total_routes=tokens*6, native_routes=tokens*2, iq1_routes=tokens*2,
                iq2_routes=tokens*2, layer=layer, request_hash=991,
                quantum_position=65536, first_position=65536, epoch=7)


class HistogramAnalysisTests(unittest.TestCase):
    def test_fragment_boundaries(self):
        counts = [1, 15, 16, 17, 64, 65, 127, 128, 129]
        rounded = [16, 16, 16, 32, 64, 80, 128, 128, 144]
        for n, expected in zip(counts, rounded):
            with self.subTest(n=n):
                d = M.distribution([n])
                self.assertEqual(d["wmma_fragment_columns"], expected)
                self.assertEqual(d["wmma_column_math_utilization"], n/expected)
                for threshold in M.THRESHOLDS:
                    # Independently enumerate the actual per-tile jact guard.
                    bn = 128 if n >= threshold else 64
                    fragment_columns = sum(16 for first in range(0, n, bn)
                                           for j in range(bn//16) if j*16 < n-first)
                    self.assertEqual(fragment_columns, expected)

    def test_bn_padding_is_not_wmma_padding(self):
        payload = M.payload_bytes(256, 256, 16)
        big = M.tile_policy([65], 65, payload)
        small = M.tile_policy([65], 96, payload)
        self.assertEqual(big["bn_staging_columns"], 128)
        self.assertEqual(small["bn_staging_columns"], 128)
        self.assertEqual(big["weight_stream_passes"], 1)
        self.assertEqual(small["weight_stream_passes"], 2)
        self.assertEqual(M.distribution([65])["wmma_fragment_columns"], 80)
        self.assertEqual(small["logical_payload_stream_lower_bound_bytes"]["total"],
                         2*big["logical_payload_stream_lower_bound_bytes"]["total"])
        buckets = M.tile_policy([1, 15, 129], 65, payload)["bucket_streams"]
        self.assertEqual(buckets["1_15"]["weight_stream_passes"], 2)
        self.assertEqual(buckets["1_15"]["wmma_fragment_columns"], 32)
        self.assertEqual(buckets["129_256"]["weight_stream_passes"], 2)
        self.assertEqual(buckets["129_256"]["logical_payload_stream_lower_bound_bytes"],
                         buckets["1_15"]["logical_payload_stream_lower_bound_bytes"])
        for t in M.THRESHOLDS:
            a = M.tile_policy([64, 65, 127, 128, 129], t, payload)
            self.assertEqual((a["big_descriptors"], a["small_descriptors"]),
                             {65: (5, 1), 96: (4, 3), 128: (3, 5)}[t])

    def test_payload_sizes_from_source_blocks(self):
        # 256x256 comprises256 blocks; IQ1_S50,IQ2_XXS66,Q2_K84.
        self.assertEqual(M.payload_bytes(256, 256, 1),
                         dict(gate_up=25600, down=12800, total=38400))
        self.assertEqual(M.payload_bytes(256, 256, 16),
                         dict(gate_up=33792, down=21504, total=55296))
        # 32768 nibble bytes +2048 exponent bytes per native projection.
        self.assertEqual(M.payload_bytes(256, 256, 4),
                         dict(gate_up=69632, down=34816, total=104448))
        self.assertEqual(M.payload_bytes(5120, 2304, 4)["total"], 18800640)
        with self.assertRaises(ValueError):
            M.payload_bytes(513, 256, 4)

    def test_zero_and_cold_hot_distributions(self):
        d = M.distribution([0, 1, 15, 16, 17, 128, 129])
        self.assertEqual(d["active_expert_observations"], 6)
        self.assertEqual(d["buckets"]["1_15"], dict(experts=2, routes=16))
        self.assertEqual(d["count_histogram"]["0"], 1)
        empty = M.tile_policy([0], 65, M.payload_bytes(256, 256, 1))
        self.assertEqual(empty["logical_payload_stream_lower_bound_bytes"]["total"], 0)
        self.assertIsNone(empty["stream_passes_per_active_expert"])
        self.assertIsNone(M.distribution([])["wmma_column_math_utilization"])

    def test_layer_specific_causal_cone_rows(self):
        full, clipped = capture(64), capture(17, 1)
        clipped["first_position"] = 65583
        report = M.analyze([("full", full), ("clipped", clipped)], 256, 256)
        self.assertEqual(report["aggregate"]["layer_tokens"], 81)
        self.assertEqual(report["aggregate"]["all"]["useful_route_columns"], 486)
        self.assertEqual(report["aggregate"]["all"]["wmma_fragment_columns"], 576)
        self.assertEqual(report["records"][1]["formats"]["1"]["useful_route_columns"], 34)
        for t in M.THRESHOLDS:
            key = "logical_payload_stream_lower_bound_bytes"
            combined = report["aggregate"]["thresholds"][str(t)][key]["total"]
            summed = sum(r["thresholds"][str(t)][key]["total"] for r in report["records"])
            self.assertEqual(combined, summed)

    def test_reject_bad_captures(self):
        for key, value in (("tokens", True), ("native_routes", 0), ("expert_counts", [65]*6),
                           ("formats", [0]*6), ("routes", 5), ("serial", False)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                bad = capture(); bad[key] = value; M.validate(bad)
        with self.assertRaises(ValueError):
            M.analyze([("a", capture()), ("duplicate", capture())])


if __name__ == "__main__":
    unittest.main()
