import hashlib
import io
from contextlib import nullcontext, redirect_stdout
from unittest.mock import patch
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

    def test_strict_stop_requires_both_independent_observations(self):
        for publication in (False, True):
            for revalidated in (False, True):
                evidence = MODULE.Evidence(compact_publication_observed=publication,
                                           artifact_revalidation_observed=revalidated)
                self.assertEqual(MODULE.qualification_complete(evidence, False), publication)
                self.assertEqual(MODULE.qualification_complete(evidence, True),
                                 publication and revalidated)

    def test_newly_created_artifact_is_not_preexisting_revalidation(self):
        old, new = 'a' * 64, 'b' * 64
        evidence = MODULE.Evidence(compact_publication_observed=True)
        def log(candidate):
            return (f'[ds41-requantize] restart={candidate} calibration=old\n'
                    f'[ds41-requantize] layer=1 expert=85 sidecar={candidate} queued=1\n')
        MODULE.update_evidence(evidence, {}, [], log(new), {old})
        self.assertTrue(MODULE.qualification_complete(evidence, True))
        self.assertFalse(MODULE.qualification_complete(evidence, True, True))
        MODULE.update_evidence(evidence, {}, [], log(old), {old})
        self.assertFalse(MODULE.qualification_complete(evidence, True, True))
        evidence.distinct_cold_process_observed = True
        evidence.published_preexisting_candidate_ids = [old]
        self.assertTrue(MODULE.qualification_complete(evidence, True, True))
        self.assertEqual(evidence.revalidated_preexisting_candidate_ids, [old])

    def test_preexisting_cli_rejects_same_run_artifact_and_accepts_initial_id(self):
        class Clock:
            now = 0
            def monotonic(self): return self.now
            def sleep(self, seconds): self.now += seconds
        old, new = 'a' * 64, 'b' * 64
        for candidate, same_process, resident in ((new, False, new), (old, False, old),
                                                   (old, True, old), (old, False, new)):
            with self.subTest(candidate=candidate, same_process=same_process, resident=resident), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                output, log = directory/'result.json', directory/'server.log'
                previous = directory/'previous.json'
                identity = {'boot_id': 'boot', 'pid': 2000, 'start_ticks': 20}
                previous.write_text(json.dumps({'server_process_identity': {
                    'boot_id': 'boot', 'pid': 1000, 'start_ticks': 10},
                    'summary': {'persisted_candidate_ids': [old]}}))
                if same_process:
                    prior = json.loads(previous.read_text())
                    prior['server_process_identity'] = identity
                    previous.write_text(json.dumps(prior))
                (directory/old).mkdir()
                (directory/old/'manifest.json').write_text(json.dumps({'provenance': {'layer':1,'expert':85}}))
                log.write_text('')
                clock = Clock()
                initial = {'maintenance': {}, 'owner': {'compact_published': 0}}
                published = {'maintenance': {}, 'owner': {'compact_published': 1}}
                observations = iter([initial] + [published] * 30)
                def post(*_args):
                    log.write_text(f'[ds41-requantize] restart={candidate} calibration=old\n'
                                   f'[ds41-requantize] layer=1 expert=85 sidecar={candidate} queued=1\n')
                    usage = {'prompt_tokens': 100, 'completion_tokens': 2}
                    return io.BytesIO(('data: '+json.dumps({'usage': usage})+
                                       '\n\ndata: [DONE]\n\n').encode())
                argv = ['qualify', '--requests', '1', '--output-tokens', '2', '--deadline', '.03',
                        '--settle-seconds', '0', '--poll-seconds', '.01', '--output', str(output),
                        '--require-preexisting-artifact-revalidation', '--sidecars', str(directory),
                        '--server-log', str(log), '--server-pid', '2000', '--previous-run', str(previous)]
                with patch.object(sys, 'argv', argv), patch.object(MODULE, 'metrics',
                        side_effect=lambda *_args: next(observations)), patch.object(
                        MODULE, 'server_identity', return_value=identity), patch.object(
                        MODULE, 'expert_info', side_effect=iter([{'current_id':'', 'version':0}]+[{'current_id':resident,'version':1}]*30)), patch.object(
                        MODULE, 'post', side_effect=post), patch.object(MODULE, 'valid_artifacts',
                        return_value={old}), patch.object(MODULE, 'deadline',
                        side_effect=lambda *_args: nullcontext()), patch.object(
                        MODULE.time, 'monotonic', side_effect=clock.monotonic), patch.object(
                        MODULE.time, 'sleep', side_effect=clock.sleep), redirect_stdout(io.StringIO()):
                    code = MODULE.main()
                result = json.loads(output.read_text())
                self.assertEqual(code, 0 if candidate == old and not same_process and resident == old else 1)
                self.assertEqual(result['initial_candidate_ids'], [old])
                self.assertEqual(result['summary']['preexisting_artifact_revalidation_observed'],
                                 candidate == old and not same_process)

    def test_process_identity_rejects_pid_reuse_equivalence_and_nonowned_listener(self):
        old = {'boot_id': 'boot', 'pid': 4000, 'start_ticks': 10}
        self.assertEqual(MODULE.identity_key(old), MODULE.identity_key(dict(old)))
        self.assertNotEqual(MODULE.identity_key(old), MODULE.identity_key({**old, 'start_ticks': 11}))
        self.assertNotEqual(MODULE.identity_key(old), MODULE.identity_key({**old, 'boot_id': 'new'}))
        with tempfile.TemporaryDirectory() as temporary:
            proc = Path(temporary)
            target = proc/'4000'
            (target/'fd').mkdir(parents=True)
            (target/'net').mkdir()
            executable = proc/'ds41-server'
            executable.touch()
            (target/'exe').symlink_to(executable)
            (target/'stat').write_text('4000 (server name) ' + ' '.join(['S']+['0']*18+['10']))
            (target/'fd'/'3').symlink_to('socket:[123]')
            header = 'header\n'
            row = '0: 0100007F:1FCE 00000000:0000 0A 0 0 0 0 0 123\n'
            (target/'net'/'tcp').write_text(header+row)
            boot = proc/'sys/kernel/random'
            boot.mkdir(parents=True)
            (boot/'boot_id').write_text('boot')
            self.assertEqual(MODULE.server_identity(4000,'http://127.0.0.1:8142',proc)['start_ticks'],10)
            (target/'fd'/'3').unlink()
            with self.assertRaisesRegex(ValueError,'not owned'):
                MODULE.server_identity(4000,'http://127.0.0.1:8142',proc)

    def test_same_process_cannot_complete_strict_restart_even_with_restart_log(self):
        candidate = 'a'*64
        evidence = MODULE.Evidence(compact_publication_observed=True,
            published_preexisting_candidate_ids=[candidate])
        log = (f'[ds41-requantize] restart={candidate} calibration=old\n'
               f'[ds41-requantize] layer=1 expert=85 sidecar={candidate} queued=1\n')
        MODULE.update_evidence(evidence, {}, [], log, {candidate})
        self.assertFalse(MODULE.qualification_complete(evidence,True,True))
        evidence.distinct_cold_process_observed=True
        self.assertTrue(MODULE.qualification_complete(evidence,True,True))
        evidence.published_preexisting_candidate_ids=[]
        self.assertFalse(MODULE.qualification_complete(evidence,True,True))

    def test_strict_deadline_without_revalidation_is_inconclusive_nonzero(self):
        class Clock:
            now = 0
            def monotonic(self):
                return self.now
            def sleep(self, seconds):
                self.now += seconds
        for strict in (False, True):
            with self.subTest(strict=strict), tempfile.TemporaryDirectory() as temporary:
                clock = Clock()
                output = Path(temporary)/'result.json'
                initial = {'maintenance': {}, 'owner': {'compact_published': 0}}
                published = {'maintenance': {}, 'owner': {'compact_published': 1}}
                usage = {'prompt_tokens': 100, 'completion_tokens': 2}
                stream = ('data: '+json.dumps({'usage': usage})+'\n\ndata: [DONE]\n\n').encode()
                argv = ['qualify', '--requests', '1', '--output-tokens', '2', '--deadline', '.03',
                        '--settle-seconds', '0', '--poll-seconds', '.01', '--output', str(output)]
                if strict:
                    argv.append('--require-artifact-revalidation')
                observations = iter([initial]+[published]*20)
                with patch.object(sys, 'argv', argv), patch.object(MODULE, 'metrics',
                        side_effect=lambda *_args: next(observations)), patch.object(
                        MODULE, 'post', return_value=io.BytesIO(stream)), patch.object(
                        MODULE, 'deadline', side_effect=lambda *_args: nullcontext()), patch.object(
                        MODULE.time, 'monotonic', side_effect=clock.monotonic), patch.object(
                        MODULE.time, 'sleep', side_effect=clock.sleep), redirect_stdout(io.StringIO()):
                    code = MODULE.main()
                result = json.loads(output.read_text())
                self.assertEqual(code, 1 if strict else 0)
                self.assertTrue(result['summary']['compact_publication_observed'])
                self.assertFalse(result['summary']['artifact_revalidation_observed'])
                if strict:
                    self.assertEqual(result['qualification_status'], 'inconclusive')
                    self.assertEqual(result['stopped_reason'], 'deadline_reached')
                else:
                    self.assertEqual(result['stopped_reason'], 'compact_publication_observed')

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
