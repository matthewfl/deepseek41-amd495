"""CPU adapter test: large batches copy only preselected, admitted rows."""

import unittest
import torch
from ds41_samples import SampleBank
from ds41_sample_capture import capture_inputs


class CaptureTests(unittest.TestCase):
    def test_large_batch_single_sampling_rate(self):
        bank = SampleBank(sample_every=1024)
        inputs = (
            torch.arange(100000, dtype=torch.float32)
            .to(torch.bfloat16)[:, None]
            .repeat(1, 32)
        )
        routing = torch.ones((100000, 1), dtype=torch.float32)
        capture_inputs(
            bank,
            ("main", 0, 0),
            "request",
            range(100000),
            0,
            inputs,
            routing,
            phase="prefill",
        )
        stats = bank.stats()
        self.assertEqual(stats["observations"], 100000)
        self.assertEqual(stats["retained"], 32)
        self.assertGreaterEqual(stats["copied"], 32)
        self.assertLessEqual(stats["copied"], 98)
        snapshot = tuple(bank.slots.values())
        for sample in snapshot:
            decoded = torch.frombuffer(bytearray(sample.values), dtype=torch.bfloat16)
            self.assertTrue(torch.equal(decoded, inputs[sample.position]))
            self.assertEqual(sample.routing, 1.0)
        self.assertTrue(
            all(
                sample.position % 1024 == snapshot[0].position % 1024
                for sample in snapshot
            )
        )

    def test_failed_copy_does_not_change_generation_input(self):
        bank = SampleBank(sample_every=1)
        inputs = torch.full((1, 32), float("nan"), dtype=torch.bfloat16)
        capture_inputs(
            bank,
            ("main", 0, 0),
            "request",
            [0],
            0,
            inputs,
            torch.ones((1, 1)),
            phase="prefill",
        )
        self.assertEqual(bank.stats()["retained"], 0)
        self.assertEqual(bank.stats()["errors"], 1)
        self.assertTrue(torch.isnan(inputs).all())


if __name__ == "__main__":
    unittest.main()
