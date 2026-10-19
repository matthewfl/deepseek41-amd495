import unittest
from ds41_retention import RequestRetention
from ds41_routes import Route, RouteJournal


class RequestRetentionTests(unittest.TestCase):
    def row(self, ordinal, expert, phase="prefill", request="a"):
        return Route(request, 0, ordinal, 0, (expert,), phase, ordinal)

    def test_recent_decode_and_balanced_phases(self):
        p = RequestRetention(rows_per_layer=2)
        p.observe([self.row(0, 1), self.row(1, 1), self.row(2, 2, "decode")])
        self.assertEqual({v.key[2] for v in p.preferred(2)}, {1, 2})
        p.observe([self.row(3, 3, "decode"), self.row(4, 3, "decode")])
        self.assertEqual({v.key[2] for v in p.preferred(2)}, {1, 3})
        p.release("a")
        self.assertEqual(p.preferred(10), [])
        self.assertEqual(p.stats()["active_requests"], 0)
        self.assertEqual(p.stats()["retained_rows"], 0)

    def test_layer_major_prefill_keeps_each_layer(self):
        p = RequestRetention(rows_per_layer=2)
        rows = [
            Route("a", 0, i, layer, (layer,), "prefill", layer * 10 + i)
            for layer in range(3)
            for i in range(10)
        ]
        p.observe(rows)
        self.assertEqual({v.key[1] for v in p.preferred(3)}, {0, 1, 2})
        self.assertTrue(all(len(w) == 2 for w in p.requests["a"]["prefill"].values()))

    def test_each_request_has_equal_total_weight(self):
        p = RequestRetention()
        p.observe(
            [
                self.row(0, 2, request="a"),
                self.row(1, 2, phase="decode", request="a"),
                self.row(2, 1, request="b"),
            ]
        )
        # Both requests contribute total weight one; deterministic key breaks tie.
        self.assertEqual(p.preferred(1)[0].key[2], 1)

    def test_validation_atomic_and_bounded_requests(self):
        p = RequestRetention(max_requests=1)
        p.observe([self.row(0, 1)])
        with self.assertRaises(OverflowError):
            p.observe([self.row(1, 2, request="b")])
        with self.assertRaises(ValueError):
            p.observe([self.row(1, 2), self.row(0, 3)])
        self.assertEqual(p.last_ordinal, 0)
        self.assertEqual(p.preferred(1)[0].key[2], 1)

    def test_layer_floor_precedes_global_popularity(self):
        p = RequestRetention()
        rows = [self.row(i, i % 2) for i in range(20)]
        rows.append(Route("a", 0, 20, 39, (383,), "prefill", 20))
        p.observe(rows)
        self.assertEqual(
            [v.key for v in p.preferred(2)], [("main", 0, 0), ("main", 39, 383)]
        )
        self.assertEqual(len(p.preferred(3)), 3)
        self.assertEqual(p.preferred(0), [])
        # A tiny cache cannot cover both layers and keeps the stronger winner.
        self.assertEqual(p.preferred(1)[0].key, ("main", 0, 0))
        old = RequestRetention(min_per_layer=0)
        old.observe(rows)
        self.assertEqual([v.key[1] for v in old.preferred(2)], [0, 0])

    def test_multiple_floor_rounds_and_validation(self):
        p = RequestRetention(min_per_layer=2)
        p.observe(
            [
                Route("a", 0, i, layer, (expert,), "decode", i)
                for i, (layer, expert) in enumerate(
                    ((0, 0), (0, 1), (0, 2), (39, 0), (39, 1))
                )
            ]
        )
        self.assertEqual([v.key[1] for v in p.preferred(4)], [0, 39, 0, 39])
        for value in (-1, 385, True):
            with self.assertRaises(ValueError):
                RequestRetention(min_per_layer=value)

    def test_journal_excludes_provisional_and_aborted(self):
        j = RouteJournal(layers=1, experts=4, topk=1)
        j.begin("tx")
        j.record("a", 0, 0, 0, [1], phase="decode", transaction="tx")
        self.assertEqual(j.accepted_after(-1), ())
        j.rollback("tx")
        j.record("a", 0, 0, 0, [2], phase="decode", transaction="tx")
        j.commit("tx")
        p = RequestRetention()
        p.observe(j.accepted_after(-1))
        self.assertEqual(p.preferred(1)[0].key[2], 2)
        self.assertEqual(j.accepted_after(0), ())


if __name__ == "__main__":
    unittest.main()
