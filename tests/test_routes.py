"""Routing windows and transactional accepted-only publication."""

import unittest
from ds41_routes import RouteJournal
from ds41_expert_versions import SnapshotExpertPool
from types import SimpleNamespace


class RouteTests(unittest.TestCase):
    def journal(self, **options):
        return RouteJournal(layers=2, experts=4, topk=2, per_layer=2, **options)

    def put(self, journal, position, *, layer=0, choices=(0, 1), transaction=None):
        return journal.record(
            "private-request",
            3,
            position,
            layer,
            choices,
            phase="decode",
            transaction=transaction,
        )

    def test_rollback_then_prefix_replay(self):
        j = self.journal()
        j.begin("verification")
        for position in range(3):
            self.put(j, position, transaction="verification")
        self.assertEqual(j.snapshot(), [])
        j.rollback("verification")
        self.put(j, 0, transaction="verification")
        j.commit("verification")
        self.assertEqual([r["position"] for r in j.snapshot()], [0])
        self.assertEqual(j.stats()["discarded"], 3)
        self.assertEqual(j.stats()["pending"], 0)
        self.assertEqual(j.stats()["transactions"], 0)

    def test_layer_windows_and_counts(self):
        j = self.journal()
        self.put(j, 0, layer=1)
        self.put(j, 0, choices=(0, 2))
        self.put(j, 1, choices=(1, 2))
        self.put(j, 2, choices=(1, 3))
        self.assertEqual(j.stats()["retained"], 3)
        self.assertEqual(j.stats()["evicted"], 1)
        self.assertNotIn((0, 0), j.counts)
        self.assertEqual(j.counts[(0, 1)], 2)
        self.assertEqual(j.counts[(1, 0)], 1)
        self.assertNotIn("private-request", str(j.snapshot()))

    def test_global_pending_cap_and_abort(self):
        j = self.journal(max_pending=2, max_transactions=2)
        j.begin("a")
        j.begin("b")
        self.put(j, 0, transaction="a")
        self.put(j, 1, transaction="b")
        self.assertFalse(self.put(j, 2, layer=1, transaction="b"))
        with self.assertRaises(OverflowError):
            j.begin("c")
        j.abort("a")
        self.assertTrue(self.put(j, 2, layer=1, transaction="b"))
        j.commit("b")
        self.assertEqual([r["position"] for r in j.snapshot()], [1, 2])
        self.assertEqual(j.stats()["dropped"], 1)

    def test_large_layer_major_prefill_keeps_each_layer_tail(self):
        j = self.journal(max_pending=4)
        j.begin("prefill")
        for layer in range(2):
            for position in range(20):
                self.assertTrue(
                    self.put(j, position, layer=layer, transaction="prefill")
                )
        self.assertEqual(j.stats()["pending"], 4)
        self.assertEqual(j.stats()["dropped"], 0)
        j.commit("prefill")
        self.assertEqual(j.stats()["retained_by_layer"], [2, 2])
        self.assertEqual([r["position"] for r in j.snapshot()], [18, 19, 18, 19])
        self.assertEqual(j.stats()["accepted_route_rows"], 40)
        self.assertEqual(j.stats()["staging_evicted"], 36)
        self.assertEqual(j.stats()["committed"], 4)
        self.assertEqual(j.stats()["observed_route_rows"], 40)
        self.assertEqual(j.stats()["provisional_route_rows"], 0)

    def test_publication_order_survives_per_layer_storage(self):
        j = self.journal()
        self.put(j, 0, layer=1)
        self.put(j, 1, layer=0)
        self.put(j, 2, layer=1)
        self.assertEqual([r["layer"] for r in j.snapshot()], [1, 0, 1])
        self.assertEqual([r["ordinal"] for r in j.snapshot()], [0, 1, 2])

    def test_runtime_proxy_binds_request_epoch_and_positions(self):
        j = self.journal()
        proxy = SnapshotExpertPool(None)
        proxy.routes, proxy.route_transaction = j, "forward"
        proxy.snapshot = SimpleNamespace(epoch=7)
        proxy.request_id, proxy.start_position = "request", 10
        j.begin("forward")
        proxy.record_routes(1, [(0, 1), (2, 3)])
        self.assertEqual(j.snapshot(), [])
        j.commit("forward")
        self.assertEqual([r["position"] for r in j.snapshot()], [10, 11])
        self.assertTrue(
            all(r["epoch"] == 7 and r["phase"] == "decode" for r in j.snapshot())
        )
        proxy.route_transaction = None
        with self.assertRaises(RuntimeError):
            proxy.record_routes(1, [(0, 1)])

    def test_source_binding_prevents_cross_checkpoint_history(self):
        j = self.journal()
        j.bind_source("a" * 64)
        j.bind_source("a" * 64)
        self.put(j, 0)
        with self.assertRaises(ValueError):
            j.bind_source("b" * 64)
        self.assertEqual(j.stats()["source_identity"], "a" * 64)
        unbound = self.journal()
        self.put(unbound, 0)
        with self.assertRaises(ValueError):
            unbound.bind_source("a" * 64)

    def test_metadata_and_transaction_validation(self):
        j = self.journal()
        with self.assertRaises(ValueError):
            j.begin(None)
        with self.assertRaises(ValueError):
            self.put(j, 0, choices=(1, 1))
        with self.assertRaises(ValueError):
            self.put(j, 0, transaction="missing")
        self.assertEqual(j.stats()["committed"], 0)
        with self.assertRaises(ValueError):
            j.stats(hottest=-1)


if __name__ == "__main__":
    unittest.main()
