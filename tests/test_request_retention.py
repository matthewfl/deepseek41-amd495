import unittest
from ds41_retention import RequestRetention
from ds41_routes import Route, RouteJournal


class RequestRetentionTests(unittest.TestCase):
    def row(self, ordinal, expert, phase="prefill", request="a"):
        return Route(request, 0, ordinal, 0, (expert,), phase, ordinal)

    def test_recent_decode_and_balanced_phases(self):
        p = RequestRetention(rows_per_phase=2)
        p.observe([self.row(0, 1), self.row(1, 1), self.row(2, 2, "decode")])
        self.assertEqual({v.key[2] for v in p.preferred(2)}, {1, 2})
        p.observe([self.row(3, 3, "decode"), self.row(4, 3, "decode")])
        self.assertEqual({v.key[2] for v in p.preferred(2)}, {1, 3})
        p.release("a")
        self.assertEqual(p.preferred(10), [])

    def test_validation_atomic_and_bounded_requests(self):
        p = RequestRetention(max_requests=1)
        p.observe([self.row(0, 1)])
        with self.assertRaises(OverflowError):
            p.observe([self.row(1, 2, request="b")])
        with self.assertRaises(ValueError):
            p.observe([self.row(1, 2), self.row(0, 3)])
        self.assertEqual(p.last_ordinal, 0)
        self.assertEqual(p.preferred(1)[0].key[2], 1)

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
