import unittest
from ds41_samples import SampleBank
from ds41_sample_transactions import SampleTransactions


class SampleTransactionTests(unittest.TestCase):
    def setup_stage(self, **kwargs):
        parent = SampleBank(budget_bytes=100000, sample_every=1)
        transactions = SampleTransactions(parent, **kwargs)
        transactions.begin("a", "request")
        return parent, transactions, transactions.observer("a")

    def offer(self, stage, position=0):
        return stage.offer(
            ("main", 0, 1),
            "request",
            position,
            2,
            32,
            lambda: (bytes([position + 1, 63]) * 32, 0.5),
            phase="decode",
            _selected=True,
        )

    def test_only_commit_publishes_and_preserves_metadata(self):
        parent, tx, stage = self.setup_stage()
        self.assertTrue(self.offer(stage))
        self.assertEqual(parent.stats()["retained"], 0)
        tx.commit("a")
        self.assertEqual(parent.stats()["retained"], 1)
        sample = next(iter(parent.slots.values()))
        self.assertEqual(
            (sample.position, sample.precision_epoch, sample.phase), (0, 2, "decode")
        )
        self.assertEqual(tx.stats()["reserved_bytes"], 0)

    def test_rollback_replay_and_abort(self):
        parent, tx, stage = self.setup_stage()
        self.offer(stage)
        tx.rollback("a")
        self.assertEqual(stage.bank.stats()["retained"], 0)
        self.offer(stage, 1)
        tx.commit("a")
        self.assertEqual({s.position for s in parent.slots.values()}, {1})
        tx.begin("b", "request")
        self.offer(tx.observer("b"), 2)
        tx.abort("b")
        self.assertEqual(parent.stats()["retained"], 1)
        self.assertEqual(tx.stats()["reserved_bytes"], 0)

    def test_budget_and_pause_prevent_copy(self):
        parent, tx, stage = self.setup_stage(budget_bytes=1088, per_transaction=1088)
        tx.begin("b", "request")
        self.assertIsNone(tx.observer("b"))
        self.offer(stage)
        parent.pause(clear=True, reason="pressure")
        called = []
        self.assertFalse(
            stage.offer(
                ("main", 0, 1),
                "request",
                1,
                0,
                32,
                lambda: called.append(True),
                phase="decode",
            )
        )
        self.assertFalse(called)
        self.assertEqual(tx.stats()["charged_bytes"], 0)
        tx.commit("a")
        self.assertEqual(parent.stats()["retained"], 0)
        self.assertTrue(parent.paused)
        tx.close()
        self.assertEqual(tx.stats()["reserved_bytes"], 0)

    def test_pressure_clear_preserves_transaction_for_replay(self):
        parent, tx, stage = self.setup_stage()
        self.offer(stage)
        quota = tx.stats()["reserved_bytes"]
        tx.clear_pending()
        self.assertEqual(tx.stats()["charged_bytes"], 0)
        self.assertEqual(tx.stats()["reserved_bytes"], quota)
        self.assertIs(tx.observer("a"), stage)
        self.offer(stage, 1)
        tx.commit("a")
        self.assertEqual({s.position for s in parent.slots.values()}, {1})

    def test_wrong_request_rejected(self):
        _, _, stage = self.setup_stage()
        with self.assertRaises(ValueError):
            stage.offer(
                ("main", 0, 0),
                "other",
                0,
                0,
                32,
                lambda: (bytes(64), 0.5),
                phase="decode",
            )


if __name__ == "__main__":
    unittest.main()
