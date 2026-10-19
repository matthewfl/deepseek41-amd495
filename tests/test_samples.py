"""Global sample budget, stratification, deduplication and lazy-copy contract."""

import hashlib
import struct
import unittest
from ds41_samples import SampleBank, OVERHEAD


def vector(value, width=32):
    return struct.pack("<H", 0x3F00 + value) * width


class SampleTests(unittest.TestCase):
    def test_incomplete_focus_expires_without_provisional_rotation(self):
        from unittest.mock import patch

        bank = SampleBank(budget_bytes=1 << 20, sample_every=1, calibration_focus=True)
        with patch("ds41_samples.time.monotonic", return_value=10):
            bank.offer(
                ("main", 0, 1),
                "request",
                0,
                0,
                32,
                lambda: (vector(1), 1.0),
                phase="decode",
            )
        with patch("ds41_samples.time.monotonic", return_value=311):
            self.assertTrue(bank.capture_allowed(("main", 0, 2)))
            self.assertEqual(bank.stats()["focus_targets"], [("main", 0, 1)])
            bank.offer(
                ("main", 0, 2),
                "request",
                1,
                0,
                32,
                lambda: (vector(2), 1.0),
                phase="decode",
            )
            self.assertEqual(bank.stats()["focus_targets"], [("main", 0, 2)])
            self.assertFalse(bank.samples(("main", 0, 1), "training"))
            self.assertFalse(bank.capture_allowed(("main", 0, 1)))

    def test_focused_cohort_builds_request_separated_coverage(self):
        from ds41_calibration_policy import CalibrationLimits

        bank = SampleBank(
            budget_bytes=40 * 2 * 8 * (64 + OVERHEAD),
            sample_every=1,
            per_stratum=8,
            calibration_focus=True,
        )
        requests = []
        for split in ("training", "validation"):
            requests.extend(
                [
                    str(i)
                    for i in range(1000)
                    if bank.request_identity(str(i))[1] == split
                ][:2]
            )
        key = ("main", 0, 1)
        for request_index, request in enumerate(requests):
            for position in range(20):
                bank.offer(
                    key,
                    request,
                    position,
                    0,
                    32,
                    lambda value=request_index * 100 + position: (vector(value), 1.0),
                    phase="prefill",
                )
        train, valid = bank.samples(key, "training"), bank.samples(key, "validation")
        self.assertEqual((len(train), len(valid)), (8, 8))
        self.assertIsNone(CalibrationLimits().coverage(key, train, valid))
        called = []
        self.assertFalse(
            bank.offer(
                ("main", 0, 2),
                requests[0],
                1,
                0,
                32,
                lambda: called.append(True),
                phase="decode",
            )
        )
        self.assertFalse(called)
        self.assertFalse(
            bank.select_rows(("main", 0, 2), requests[0], 0, 0, 20, phase="decode")
        )
        self.assertLessEqual(bank.stats()["charged_bytes"], bank.budget)
        bank.retire_focus(key)
        self.assertEqual(bank.stats()["retained"], 0)
        self.assertFalse(bank.capture_allowed(key))
        self.assertTrue(
            bank.offer(
                ("main", 0, 2),
                requests[0],
                0,
                0,
                32,
                lambda: (vector(900), 1.0),
                phase="decode",
            )
        )
        bank.clear()
        self.assertEqual(bank.stats()["focus_targets"], [])

    def test_focus_assignment_requires_accepted_payload(self):
        from ds41_sample_transactions import SampleTransactions

        bank = SampleBank(budget_bytes=1 << 20, sample_every=1, calibration_focus=True)
        tx = SampleTransactions(bank)
        tx.begin("discard", "request")
        stage = tx.observer("discard")
        self.assertTrue(
            stage.offer(
                ("main", 0, 1),
                "request",
                0,
                0,
                32,
                lambda: (vector(1), 1.0),
                phase="decode",
            )
        )
        self.assertEqual(bank.stats()["focus_targets"], [])
        tx.abort("discard")
        self.assertEqual(bank.stats()["focus_targets"], [])
        tx.begin("accepted", "request")
        self.assertTrue(
            tx.observer("accepted").offer(
                ("main", 0, 2),
                "request",
                1,
                0,
                32,
                lambda: (vector(2), 1.0),
                phase="decode",
            )
        )
        tx.commit("accepted")
        self.assertEqual(bank.stats()["focus_targets"], [("main", 0, 2)])
        tx.begin("new", "request")
        called = []
        self.assertFalse(
            tx.observer("new").offer(
                ("main", 0, 1),
                "request",
                2,
                0,
                32,
                lambda: called.append(True),
                phase="decode",
            )
        )
        self.assertFalse(called)
        tx.close()

    def request(self, bank, split):
        return next(
            str(i) for i in range(1000) if bank.request_identity(str(i))[1] == split
        )

    def test_budget_and_per_stratum_priority(self):
        bank = SampleBank(
            budget_bytes=2 * (OVERHEAD + 64), per_stratum=2, sample_every=1
        )
        key = ("main", 0, 1)
        request = self.request(bank, "training")
        for position in range(100):
            bank.offer(
                key,
                request,
                position,
                0,
                32,
                lambda p=position: (vector(p), 0.5),
                phase="prefill",
            )
            self.assertLessEqual(bank.stats()["charged_bytes"], bank.budget)
        request_hash, _ = bank.request_identity(request)
        ranked = []
        for position in range(100):
            encoded = repr((key, request_hash, position, 0, "prefill")).encode()
            priority = int.from_bytes(
                hashlib.blake2b(b"495" + encoded, digest_size=24).digest()[8:16],
                "little",
            )
            ranked.append((priority, position))
        expected = {p for _, p in sorted(ranked, reverse=True)[:2]}
        self.assertEqual({s.position for s in bank.samples(key, "training")}, expected)
        self.assertLess(bank.stats()["copied"], 100)

    def test_request_split_and_content_dedup(self):
        bank = SampleBank(budget_bytes=100000, sample_every=1)
        key = ("main", 2, 7)
        train, val = self.request(bank, "training"), self.request(bank, "validation")
        self.assertTrue(
            bank.offer(key, train, 0, 3, 32, lambda: (vector(1), 0.5), phase="decode")
        )
        self.assertFalse(
            bank.offer(key, val, 0, 3, 32, lambda: (vector(1), 0.8), phase="decode")
        )
        self.assertTrue(
            bank.offer(key, val, 1, 3, 32, lambda: (vector(2), 0.8), phase="decode")
        )
        training, validation = bank.samples(key, "training"), bank.samples(
            key, "validation"
        )
        self.assertNotEqual(training[0].request_hash, validation[0].request_hash)
        self.assertNotEqual(training[0].values, validation[0].values)
        self.assertEqual(training[0].precision_epoch, 3)

    def test_global_admission_and_pause_clear(self):
        bank = SampleBank(
            budget_bytes=3 * (OVERHEAD + 64), per_stratum=2, sample_every=1
        )
        for position in range(100):
            bank.offer(
                ("main", position % 4, position % 7),
                "request",
                position,
                0,
                32,
                lambda p=position: (vector(p), 1.0),
                phase="prefill",
            )
            self.assertLessEqual(bank.stats()["charged_bytes"], bank.budget)
        self.assertEqual(bank.stats()["retained"], 3)
        bank.pause(clear=True)
        self.assertEqual(bank.stats()["charged_bytes"], 0)
        called = []
        bank.offer(
            ("main", 0, 0), "next", 0, 0, 32, lambda: called.append(1), phase="prefill"
        )
        self.assertFalse(called)
        bank.resume()
        self.assertTrue(
            bank.offer(
                ("main", 0, 0),
                "next",
                0,
                0,
                32,
                lambda: (vector(0), 1.0),
                phase="prefill",
            )
        )

    def test_producer_failure_keeps_prior_samples(self):
        bank = SampleBank(budget_bytes=100000, sample_every=1)
        self.assertTrue(
            bank.offer(
                ("main", 0, 1),
                "request",
                0,
                0,
                32,
                lambda: (vector(1), 1.0),
                phase="prefill",
            )
        )
        self.assertFalse(
            bank.offer(
                ("main", 0, 2),
                "request",
                0,
                0,
                32,
                lambda: (b"bad", 1.0),
                phase="prefill",
            )
        )
        self.assertEqual(bank.stats()["retained"], 1)
        self.assertEqual(bank.stats()["errors"], 1)

    def test_pressure_recovery_preserves_manual_pause(self):
        bank = SampleBank()
        bank.pause()
        bank.pause(reason="pressure")
        bank.resume(reason="pressure")
        self.assertTrue(bank.paused)
        bank.resume()
        self.assertFalse(bank.paused)

    def test_large_batch_preselection_is_bounded(self):
        bank = SampleBank(sample_every=1024)
        rows = bank.select_rows(
            ("main", 0, 0), "request", 0, 0, 100000, phase="prefill"
        )
        self.assertLessEqual(len(rows), 98)
        self.assertEqual(bank.stats()["observations"], 100000 - len(rows))
        self.assertEqual(bank.stats()["copied"], 0)

    def test_probability_rejection_does_not_call_producer(self):
        bank = SampleBank(sample_every=10**9)
        called = []
        for position in range(100):
            bank.offer(
                ("main", 0, 0),
                "request",
                position,
                0,
                32,
                lambda: called.append(1),
                phase="prefill",
            )
        self.assertFalse(called)
        self.assertEqual(bank.stats()["observations"], 100)


if __name__ == "__main__":
    unittest.main()
