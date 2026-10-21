import hashlib
import importlib.util
import json
from pathlib import Path
import sys
import tempfile
import unittest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
sys.path.insert(0, str(TOOLS))
SPEC = importlib.util.spec_from_file_location("qualify_learning", TOOLS / "qualify_learning.py")
MODULE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = MODULE
SPEC.loader.exec_module(MODULE)


class QualificationEvidenceTests(unittest.TestCase):
    def test_cohort_waiting_is_not_numerical_evaluation(self):
        evidence = MODULE.Evidence()
        MODULE.update_evidence(evidence, {}, [{"backend": {
            "maintenance": {"samples_offered": 8, "idle_evaluated": 100},
            "expert_quality": {"outcome": "waiting_fresh_cohorts"}}}])
        self.assertTrue(evidence.sampling_observed)
        self.assertFalse(evidence.evaluation_observed)
        self.assertFalse(evidence.compact_publication_observed)

    def test_rejection_is_completed_evaluation_without_publication(self):
        evidence = MODULE.Evidence()
        MODULE.update_evidence(evidence, {}, [{"backend": {
            "expert_quality": {"outcome": "rejected_local"},
            "owner": {"published": 99, "compact_published": 0}}}])
        self.assertTrue(evidence.evaluation_observed)
        self.assertTrue(evidence.local_rejection_observed)
        self.assertFalse(evidence.compact_publication_observed)

    def test_artifact_revalidation_and_publication_are_separate_evidence(self):
        candidate = "a" * 64
        evidence = MODULE.Evidence()
        log = (f"[ds41-requantize] restart={candidate} calibration=old new_current=new\n"
               f"[ds41-requantize] layer=0 expert=2 sidecar={candidate} queued=1\n")
        MODULE.update_evidence(evidence, {"owner": {"compact_published": 7}},
                               [{"backend": {"owner": {"compact_published": 7}}}], log)
        self.assertTrue(evidence.artifact_revalidation_observed)
        self.assertFalse(evidence.compact_publication_observed)
        MODULE.update_evidence(evidence, {"owner": {"compact_published": 7}},
                               [{"backend": {"owner": {"compact_published": 8}}}], log)
        self.assertTrue(evidence.compact_publication_observed)

    def test_persistence_requires_manifest_and_payload_integrity(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            payload = b"real bounded payload"
            manifest = json.dumps({"weights": [{"bytes": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest()}] * 3}).encode()
            identity = hashlib.sha256(manifest).hexdigest()
            directory = root / identity
            directory.mkdir()
            (directory / "manifest.json").write_bytes(manifest)
            for i in range(3):
                (directory / f"{i}.bin").write_bytes(payload)
            self.assertEqual(MODULE.valid_artifacts(root), {identity})
            (directory / "1.bin").write_bytes(b"tampered")
            self.assertEqual(MODULE.valid_artifacts(root), set())

    def test_stale_initial_verdict_is_not_new_learning(self):
        evidence = MODULE.Evidence()
        old = {"expert_quality": {"sequence": 9, "outcome": "candidate_queued"}}
        MODULE.update_evidence(evidence, dict(old), [{"backend": old}])
        self.assertFalse(evidence.local_acceptance_observed)
        self.assertFalse(evidence.candidate_queue_observed)
        MODULE.update_evidence(evidence, {}, [{"backend": {"owner": {"compact_published": 15}}}])
        self.assertFalse(evidence.compact_publication_observed)

    def test_prompts_vary_at_start(self):
        prompts = [MODULE.prompt(i) for i in range(32)]
        self.assertEqual(len(set(prompts)), 32)
        self.assertGreater(len({p[:100] for p in prompts}), 24)


if __name__ == "__main__":
    unittest.main()
