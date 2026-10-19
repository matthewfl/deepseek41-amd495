"""Coverage must separate training information from held-out oracle knowledge."""

import unittest
from copy import deepcopy
from ds41_locality import resident_coverage, validate_pilot


class LocalityTests(unittest.TestCase):
    def rows(self):
        return [
            dict(request_hash=req, layer=0, experts=choices, phase=phase)
            for req, choices, phase in [
                ("a", [0, 1], "prefill"),
                ("a", [0, 1], "prefill"),
                ("b", [1, 2], "prefill"),
                ("b", [1, 2], "prefill"),
                ("a", [2], "decode"),
                ("b", [2], "decode"),
            ]
        ]

    def test_heldout_does_not_fill_unused_capacity(self):
        curve = resident_coverage(
            self.rows(), ["a"], ["b"], [0, 10, 20, 40], expert_bytes=10, phase="prefill"
        )
        self.assertEqual(
            [r["heldout_selection_coverage"] for r in curve], [0, 0, 0.5, 0.5]
        )
        self.assertEqual(curve[2]["heldout_oracle_coverage"], 1)
        self.assertEqual(curve[3]["selected_bytes"], 20)

    def test_same_request_only_allows_past_prefill_to_decode(self):
        row = resident_coverage(
            self.rows(),
            ["a"],
            ["a"],
            [10],
            expert_bytes=10,
            training_phase="prefill",
            evaluation_phase="decode",
        )[0]
        self.assertEqual(row["heldout_selection_coverage"], 0)
        self.assertEqual(row["heldout_oracle_coverage"], 1)
        with self.assertRaises(ValueError):
            resident_coverage(
                self.rows(),
                ["a"],
                ["a"],
                [10],
                expert_bytes=10,
                training_phase="decode",
                evaluation_phase="prefill",
            )

    def test_phase_filter_and_no_observations(self):
        row = resident_coverage(
            self.rows(), ["a"], ["b"], [10], expert_bytes=10, phase="decode"
        )[0]
        self.assertEqual(row["heldout_selection_coverage"], 1)
        empty = resident_coverage([], ["a"], ["b"], [10], expert_bytes=10)[0]
        self.assertIsNone(empty["heldout_selection_coverage"])

    def pilot(self):
        cases = [
            dict(
                topic=str(i),
                request_hash=str(i) * 32,
                input_token_ids=[10],
                output_token_ids=[1],
            )
            for i in range(2)
        ]
        rows = [
            dict(
                request_hash=c["request_hash"],
                layer=0,
                position=0,
                epoch=0,
                phase="prefill",
                experts=list(range(6)),
            )
            for c in cases
        ]
        return dict(
            status="COMPLETE",
            source_identity="a" * 64,
            kernel_profile="reference; no MTP",
            cases=cases,
            routes=rows,
            journal=dict(
                source_identity="a" * 64,
                retained_by_layer=[2],
                accepted_route_rows=2,
                committed=2,
                retained=2,
            ),
        )

    def test_complete_capture_and_missing_or_duplicate_rows(self):
        validate_pilot(self.pilot())
        for changed in (
            "missing",
            "duplicate",
            "compacted",
            "epoch",
            "phase",
            "source",
        ):
            data = deepcopy(self.pilot())
            if changed == "missing":
                data["routes"].pop()
            elif changed == "duplicate":
                data["routes"].append(data["routes"][0])
            elif changed == "compacted":
                data["journal"]["staging_evicted"] = 1
            elif changed == "epoch":
                data["routes"][0]["epoch"] = 1
            elif changed == "phase":
                data["routes"][0]["phase"] = "decode"
            elif changed == "source":
                data["source_identity"] = "b" * 64
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                validate_pilot(data)

    def test_overlap_and_invalid_budgets_reject(self):
        with self.assertRaises(ValueError):
            resident_coverage([], ["a"], ["a"], [10], expert_bytes=10)
        with self.assertRaises(ValueError):
            resident_coverage([], ["a"], ["b"], [-1], expert_bytes=10)
        with self.assertRaises(ValueError):
            validate_pilot(dict(status="RUNNING"))


if __name__ == "__main__":
    unittest.main()
