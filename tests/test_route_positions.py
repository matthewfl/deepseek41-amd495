import unittest
from types import SimpleNamespace
from ds41_expert_versions import SnapshotExpertPool


class RoutePositionTests(unittest.TestCase):
    def test_scopes_preserve_prefill_phase_and_restore_on_failure(self):
        view = SnapshotExpertPool(object())
        calls = []
        view.routes = SimpleNamespace(record=lambda *a, **kw: calls.append((a, kw)))
        view.snapshot = SimpleNamespace(epoch=7)
        view.request_id = "request"
        view.route_transaction = "transaction"
        with view.routed_positions(1000, "prefill"):
            view.record_routes(30, [(1, 2), (2, 3)])
            with self.assertRaises(RuntimeError):
                with view.routed_positions(1500, "decode"):
                    view.record_routes(31, [(4, 5)])
                    raise RuntimeError("cancelled")
            self.assertEqual(
                (view.start_position, view.phase_override), (1000, "prefill")
            )
        self.assertEqual((view.start_position, view.phase_override), (0, None))
        self.assertEqual([c[0][2] for c in calls], [1000, 1001, 1500])
        self.assertEqual(
            [c[1]["phase"] for c in calls], ["prefill", "prefill", "decode"]
        )

    def test_invalid(self):
        view = SnapshotExpertPool(object())
        for start, phase in ((-1, "prefill"), (0, "other"), (0.5, "decode")):
            with self.assertRaises(ValueError):
                with view.routed_positions(start, phase):
                    pass


if __name__ == "__main__":
    unittest.main()
