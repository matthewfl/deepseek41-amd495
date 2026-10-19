"""Serving budget, buffered acceptance and cancellation without GPU inference."""

import unittest
import threading
from types import SimpleNamespace
from unittest.mock import patch
import torch
from ds41_serving_backend import TargetBackend, Sequence
from ds41_routes import RouteJournal
from ds41_model import TargetRuntime
from ds41_expert_versions import PrecisionManifest
from ds41_calibration_policy import CalibrationLimits


class FakeRuntime:
    def __init__(self):
        self.position = 0
        self.args = SimpleNamespace(dspark_block_size=5, max_seq_len=128)
        self.active = None
        self.events = []
        self.tokenizer = SimpleNamespace(eos_token_id=99)

    def activate_context(self, key):
        self.active = key
        self.events.append(("activate", key))

    def poll_idle_precision(self):
        self.events.append(("idle_precision",))
        return []

    def forward(self, ids, position):
        self.position = position + ids.shape[1]
        self.events.append(("forward", position))
        return torch.tensor([10]), None, torch.zeros(1, ids.shape[1], 2)

    def seed_draft(self, hidden, position, *, initial_tail=False):
        self.events.append(("seed_tail" if initial_tail else "seed", position))

    def draft(self, ids, hidden):
        self.events.append(("draft", self.active))
        return torch.tensor([[10, 11, 12, 13, 14, 15]]), None, None

    def release_context(self, key):
        self.events.append(("release", key))


class ServingSpeculationTests(unittest.TestCase):
    def test_suffix_initial_features_use_explicit_tail_seed(self):
        backend = self.backend()
        sequence = Sequence(7, torch.tensor([[1, 2, 3, 4, 5, 6]]), remaining=3)
        original = backend.runtime.forward

        def suffix_forward(ids, position):
            token, logits, hidden = original(ids, position)
            return token, logits, hidden[:, -3:]

        backend.runtime.forward = suffix_forward
        backend.step(sequence)
        self.assertIn(("seed_tail", 0), backend.runtime.events)
        self.assertEqual(sequence.position, 6)
        self.assertEqual(sequence.hidden.shape, (1, 1, 2))

    def refinement_runtime(self):
        runtime = TargetRuntime.__new__(TargetRuntime)
        runtime._call_lock = threading.RLock()
        runtime._check_context = lambda: None
        runtime.local_refinements = runtime.precision_transitions = None
        runtime.local_initial_tiers = runtime.native_promotions = None
        runtime.retention_policy = SimpleNamespace(preferred=lambda count: [])
        runtime.compiled_math_enabled = runtime._failed = False
        runtime.position = 0
        runtime._transactions = {}
        runtime._contexts = SimpleNamespace(
            saved={}, contexts={0: SimpleNamespace(position=0, failed=False)}
        )
        runtime.pool = SimpleNamespace(sidecars=object())
        runtime.precision_manifest = PrecisionManifest()
        runtime.checkpoint = SimpleNamespace(metadata={"source_identity": "a" * 64})
        return runtime

    def test_idle_precision_publication_requires_no_request_or_verification_views(self):
        runtime = self.refinement_runtime()
        calls = []
        runtime._poll_precision = lambda: calls.append("poll") or ["published"]
        for field in ("requests", "transactions", "saved"):
            if field == "requests":
                runtime._contexts.contexts[1] = object()
            elif field == "transactions":
                runtime._transactions[1] = object()
            else:
                runtime._contexts.saved[1] = object()
            self.assertEqual(runtime.poll_idle_precision(), [])
            runtime._contexts.contexts.pop(1, None)
            runtime._transactions.clear()
            runtime._contexts.saved.clear()
        self.assertFalse(calls)
        self.assertEqual(runtime.poll_idle_precision(), ["published"])
        self.assertEqual(calls, ["poll"])

    def test_local_refinement_setup_is_explicit_and_requires_clean_contexts(self):
        runtime = self.refinement_runtime()
        runtime.enable_local_refinements(limits=CalibrationLimits())
        try:
            self.assertIs(
                runtime.local_refinements.transitions, runtime.precision_transitions
            )
            with self.assertRaisesRegex(RuntimeError, "already enabled"):
                runtime.enable_local_refinements(limits=CalibrationLimits())
        finally:
            runtime.precision_transitions.close()
        for field in ("position", "failed", "saved", "compiled", "sidecars"):
            runtime = self.refinement_runtime()
            if field == "position":
                runtime._contexts.contexts[0].position = 1
            elif field == "failed":
                runtime._contexts.contexts[0].failed = True
            elif field == "saved":
                runtime._contexts.saved = {1: object()}
            elif field == "compiled":
                runtime.compiled_math_enabled = True
            else:
                runtime.pool.sidecars = None
            with self.subTest(field=field), self.assertRaises(
                (RuntimeError, ValueError)
            ):
                runtime.enable_local_refinements(limits=CalibrationLimits())
            self.assertIsNone(runtime.precision_transitions)

    def test_initial_tier_setup_reuses_transitions_and_requires_retention(self):
        runtime = self.refinement_runtime()
        runtime.enable_local_refinements(limits=CalibrationLimits())
        runtime.native_promotions = SimpleNamespace(min_residence=0)
        transitions = runtime.precision_transitions
        try:
            runtime.enable_local_initial_tiers(
                limits=CalibrationLimits(), min_residence_seconds=60
            )
            self.assertIs(runtime.local_initial_tiers.transitions, transitions)
            self.assertEqual(runtime.native_promotions.min_residence, 60)
            with self.assertRaisesRegex(RuntimeError, "already enabled"):
                runtime.enable_local_initial_tiers(limits=CalibrationLimits())
        finally:
            transitions.close()
        runtime = self.refinement_runtime()
        runtime.retention_policy = None
        with self.assertRaisesRegex(ValueError, "retention"):
            runtime.enable_local_initial_tiers(limits=CalibrationLimits())
        self.assertIsNone(runtime.precision_transitions)

    def backend(self):
        backend = TargetBackend.__new__(TargetBackend)
        backend.runtime = FakeRuntime()
        backend.memory = None
        backend.speculation = True
        backend.generation = dict(
            draft_blocks=0, accepted_draft=0, verification_positions=0
        )
        return backend

    def test_accepted_block_drains_one_token_per_step(self):
        backend = self.backend()
        sequence = Sequence(7, torch.tensor([[1, 2, 3]]), remaining=3)
        self.assertEqual(backend.step(sequence), (10, False))

        def verify(runtime, known, hidden, proposals, *, max_tokens, eos_id):
            self.assertEqual(max_tokens, 2)
            self.assertEqual(runtime.active, 7)
            runtime.position += 2
            return SimpleNamespace(
                tokens=(11, 12),
                accepted_draft=2,
                target_steps=2,
                next_token=torch.tensor([12]),
                last_hidden=torch.zeros(1, 1, 2),
            )

        with patch(
            "ds41_serving_backend.verify_batched_greedy", side_effect=verify
        ) as verifier:
            self.assertEqual(backend.step(sequence), (11, False))
            self.assertEqual(backend.step(sequence), (12, False))
            self.assertEqual(verifier.call_count, 1)
            with self.assertRaises(ValueError):
                backend.step(sequence)
        self.assertEqual(sequence.remaining, 0)
        self.assertEqual(
            backend.generation,
            dict(draft_blocks=1, accepted_draft=2, verification_positions=2),
        )
        self.assertEqual(sequence.position, 5)
        self.assertEqual(
            [x for x in backend.runtime.events if x[0] == "seed"], [("seed", 0)]
        )

    def test_cancel_releases_context_with_buffered_tokens(self):
        backend = self.backend()
        sequence = Sequence(8, torch.tensor([[1]]), remaining=2)
        sequence.pending.extend([11, 12])
        sequence.hidden = torch.zeros(1, 1, 2)
        backend.release(sequence)
        self.assertEqual(backend.runtime.events, [("activate", 0), ("release", 8)])
        self.assertEqual(list(sequence.pending), [])
        self.assertIsNone(sequence.hidden)

    def test_generation_metrics_report_mode_and_verified_work(self):
        backend = self.backend()
        backend.generation.update(
            draft_blocks=3, accepted_draft=7, verification_positions=15
        )
        info = backend.maintenance()["generation"]
        self.assertEqual(info["mode"], "native_mtp_greedy")
        self.assertEqual(info["accepted_draft"], 7)
        backend.speculation = False
        self.assertEqual(backend.maintenance()["generation"]["mode"], "target_greedy")

    def test_route_metrics_are_opt_in_and_checkpoint_bound(self):
        backend = self.backend()
        self.assertNotIn("routes", backend.maintenance())
        journal = RouteJournal(layers=1, experts=2, topk=1)
        journal.bind_source("a" * 64)
        journal.record("request", 0, 0, 0, [1], phase="prefill")
        backend.runtime.route_journal = journal
        info = backend.maintenance()["routes"]
        self.assertEqual(info["source_identity"], "a" * 64)
        self.assertEqual(info["retained"], 1)
        self.assertEqual(info["hot"][0]["expert"], 1)

    def test_provisional_sample_metrics_are_exposed(self):
        from ds41_samples import SampleBank
        from ds41_sample_transactions import SampleTransactions

        backend = self.backend()
        self.assertNotIn("sample_transactions", backend.maintenance())
        staged = SampleTransactions(SampleBank())
        staged.begin("test", "request")
        backend.runtime.sample_transactions = staged
        info = backend.maintenance()["sample_transactions"]
        self.assertEqual(info["transactions"], 1)
        self.assertGreater(info["reserved_bytes"], 0)
        self.assertEqual(info["charged_bytes"], 0)

    def test_idle_work_respects_foreground_and_pressure_decision(self):
        backend = self.backend()
        calls = []
        retries = []
        backend.runtime.local_initial_tiers = SimpleNamespace(
            tick=lambda: retries.append("retry")
        )
        backend.idle_calibration = SimpleNamespace(tick=lambda **kw: calls.append(kw))
        backend.background(idle=True)
        self.assertEqual(calls[-1], dict(idle=True, allow_background=True))
        backend.memory = SimpleNamespace(last=None)
        backend.background(idle=True)
        self.assertFalse(calls[-1]["allow_background"])
        backend.memory.last = {"decision": {"allow_background": True}}
        backend.background(idle=False)
        self.assertEqual(calls[-1], dict(idle=False, allow_background=True))
        backend.memory.last = {"decision": {"allow_background": False}}
        backend.background(idle=True)
        self.assertFalse(calls[-1]["allow_background"])
        self.assertEqual(retries, ["retry"])
        self.assertEqual(
            sum(e[0] == "idle_precision" for e in backend.runtime.events), 3
        )

    def test_precision_publication_remaps_retention_before_work(self):
        from ds41_model import TargetRuntime

        runtime = TargetRuntime.__new__(TargetRuntime)
        events = []
        runtime.retention_policy = object()
        runtime._publish_retention = lambda: events.append("remapped")
        runtime.precision_transitions = SimpleNamespace(
            poll=lambda: [{"status": "published"}]
        )
        self.assertEqual(runtime._poll_precision(), [{"status": "published"}])
        self.assertEqual(events, ["remapped"])
        runtime.precision_transitions.poll = lambda: [{"status": "failed"}]
        runtime._poll_precision()
        self.assertEqual(events, ["remapped"])
        runtime.retention_policy = None
        runtime.precision_transitions.poll = lambda: [{"status": "published"}]
        runtime._poll_precision()
        self.assertEqual(events, ["remapped"])

    def test_router_metrics_distinguish_minimal_stability_from_native_controls(self):
        backend = self.backend()
        backend.runtime.stable_routing = True
        backend.runtime.deterministic_math = False
        backend.runtime.native_linear_kernel = "fp4_integer"
        self.assertEqual(backend.maintenance()["native_linear_kernel"], "fp4_integer")
        self.assertEqual(
            backend.maintenance()["routing"],
            dict(stable_ties=True, projection="source_f32", normalization="source_sum"),
        )
        backend.runtime.deterministic_math = True
        self.assertEqual(
            backend.maintenance()["routing"],
            dict(
                stable_ties=True, projection="native_bf16_f32", normalization="pairwise"
            ),
        )

    def test_buffered_eos_is_reported_without_new_gpu_work(self):
        backend = self.backend()
        sequence = Sequence(9, torch.tensor([[10]]), remaining=3)
        sequence.pending.append(99)
        self.assertEqual(backend.step(sequence), (99, True))
        self.assertEqual(sequence.remaining, 2)
        self.assertEqual(backend.runtime.events, [("activate", 9)])

    def test_verification_error_does_not_publish_tokens(self):
        backend = self.backend()
        sequence = Sequence(
            9,
            torch.tensor([[10]]),
            position=3,
            remaining=3,
            hidden=torch.zeros(1, 1, 2),
        )
        with patch(
            "ds41_serving_backend.verify_batched_greedy",
            side_effect=RuntimeError("IO failure"),
        ):
            with self.assertRaisesRegex(RuntimeError, "IO failure"):
                backend.step(sequence)
        self.assertEqual(sequence.remaining, 3)
        self.assertEqual(sequence.position, 3)
        self.assertEqual(list(sequence.pending), [])

    def test_context_boundary_falls_back_to_target(self):
        backend = self.backend()
        backend.runtime.position = 125
        sequence = Sequence(
            4,
            torch.tensor([[10]]),
            position=125,
            remaining=2,
            hidden=torch.zeros(1, 1, 2),
        )
        self.assertEqual(backend.step(sequence), (10, False))
        self.assertIn(("forward", 125), backend.runtime.events)
        self.assertIn(("seed", 125), backend.runtime.events)
        self.assertFalse(any(x[0] == "draft" for x in backend.runtime.events))

    def test_single_output_does_not_seed_or_draft(self):
        backend = self.backend()
        sequence = Sequence(4, torch.tensor([[1]]), remaining=1)
        self.assertEqual(backend.step(sequence), (10, False))
        self.assertIsNone(sequence.hidden)
        self.assertFalse(any(x[0] in ("seed", "draft") for x in backend.runtime.events))


if __name__ == "__main__":
    unittest.main()
