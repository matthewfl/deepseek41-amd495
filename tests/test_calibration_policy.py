"""Coverage and held-out acceptance rules never publish precision themselves."""

from dataclasses import replace
import unittest
from ds41_samples import ExpertSample
from ds41_calibration_policy import CalibrationLimits


class PolicyTests(unittest.TestCase):
    def test_initial_tier_selection_is_distinct_from_refinement(self):
        limits = CalibrationLimits()

        def error(value):
            return dict(all=value, older=value, recent=value)

        self.assertEqual(limits.initial_choice(error(0), error(0)), "baseline")
        self.assertEqual(limits.initial_choice(error(0.04), error(0.03)), "candidate")
        self.assertEqual(limits.initial_choice(error(0.03), error(0.04)), "baseline")
        self.assertIsNone(limits.initial_choice(error(0.2), error(0.1)))
        self.assertEqual(limits.initial_choice(error(0.2), error(0.03)), "candidate")

    def rows(self, split):
        return tuple(
            ExpertSample(
                ("main", 0, 0),
                split + str(i % 2),
                i,
                0,
                "prefill",
                split,
                32,
                bytes([i + (0 if split == "training" else 20)]) * 64,
                1.0,
                i,
                100.0,
            )
            for i in range(8)
        )

    def test_coverage_and_leakage(self):
        limits = CalibrationLimits()
        train, valid = self.rows("training"), self.rows("validation")
        self.assertIsNone(limits.coverage(("main", 0, 0), train, valid, now=101))
        self.assertEqual(
            limits.coverage(("main", 0, 0), train[:1], valid, now=101),
            "insufficient_rows",
        )
        mixed = (replace(valid[0], request_hash=train[0].request_hash), *valid[1:])
        self.assertEqual(
            limits.coverage(("main", 0, 0), train, mixed, now=101), "request_leakage"
        )
        mixed = (replace(valid[0], values=train[0].values), *valid[1:])
        self.assertEqual(
            limits.coverage(("main", 0, 0), train, mixed, now=101), "input_leakage"
        )
        self.assertEqual(
            limits.coverage(("main", 0, 0), train, valid, now=100000),
            "invalid_or_stale_samples",
        )

    def test_reject_bad_improvement_and_cohort_regression(self):
        limits = CalibrationLimits()
        baseline = dict(all=0.04, older=0.04, recent=0.04)
        self.assertEqual(
            limits.decide(baseline, dict(all=0.03, older=0.03, recent=0.03)),
            "local_candidate",
        )
        self.assertEqual(
            limits.decide(baseline, dict(all=0.0399, older=0.04, recent=0.0398)),
            "reject_no_improvement",
        )
        self.assertEqual(
            limits.decide(baseline, dict(all=0.03, older=0.049, recent=0.01)),
            "reject_heldout_regression",
        )
        self.assertEqual(
            limits.decide(baseline, dict(all=0.08, older=0.08, recent=0.08)),
            "reject_absolute_error",
        )
        self.assertEqual(
            limits.decide(baseline, dict(all=float("nan"), older=0.03, recent=0.03)),
            "reject_nonfinite_error",
        )

    def test_nonfinite_sample_timestamps_and_clock_cannot_pass_coverage(self):
        limits = CalibrationLimits()
        training, validation = self.rows("training"), self.rows("validation")
        for value in (float("nan"), float("inf"), float("-inf")):
            with self.subTest(value=value):
                self.assertEqual(
                    limits.coverage(("main", 0, 0), training, validation, now=value),
                    "invalid_or_stale_samples",
                )
                for split in ("training", "validation"):
                    changed = tuple(
                        replace(s, captured_at=value) if i == 0 else s
                        for i, s in enumerate(
                            training if split == "training" else validation
                        )
                    )
                    self.assertEqual(
                        limits.coverage(
                            ("main", 0, 0),
                            changed if split == "training" else training,
                            changed if split == "validation" else validation,
                            now=101,
                        ),
                        "invalid_or_stale_samples",
                    )


if __name__ == "__main__":
    unittest.main()
