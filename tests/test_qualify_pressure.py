import copy
from contextlib import nullcontext
import importlib.util
import os
from pathlib import Path
import sys
import signal
import tempfile
import threading
import unittest

TOOLS = Path(__file__).resolve().parents[1] / 'tools'
sys.path.insert(0, str(TOOLS))
spec = importlib.util.spec_from_file_location('qualify_pressure', TOOLS / 'qualify_pressure.py')
pressure = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pressure)


def metrics():
    return {'readiness': {'ready': True}, 'server': {'active_requests': 0}, 'pending_jobs': False,
            'backend': {'memory': {'sample_valid': True, 'sample_age_ms': 10,
                                  'process_swap_bytes': 0, 'required_unallocated_bytes': 20 << 30,
                                  'reason': 'quiet', 'severe': False, 'blocks_admitted_maintenance': False},
                        'maintenance': {'poisoned': False, 'sampler_failed': False,
                                        'stopping': False, 'foreground': 0},
                        'baseline': {'missing_groups': 0, 'reloaded_bytes': 0},
                        'owner': {'hot_bytes': 64 << 20, 'optional_physical_bytes': 64 << 20}}}


class PressureTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.leaf = self.root / 'cgroup/system.slice/ds41-pressure-test.service/server'
        self.leaf.mkdir(parents=True)
        for name, value in {'memory.max': 'max', 'memory.high': 'max', 'memory.current': str(8 << 30),
                            'memory.events': 'high 0\noom 0\noom_kill 0\n',
                            'memory.pressure': 'some avg10=0\nfull avg10=0\n',
                            'cgroup.procs': '1234\n'}.items():
            (self.leaf / name).write_text(value)
        self.now = 0
        self.saved = []
        self.identity = {'pid': 1234, 'start_ticks': 100}

    def run_sample(self, phase='severe', seconds=2, recovery=2, fetch=metrics, identity=None, request=None, request_seconds=60, active=False, worker=None):
        return pressure.sample(self.leaf, phase, seconds, recovery, metrics=fetch,
            identity=identity or (lambda: self.identity.copy()),
            save=lambda value: self.saved.append(copy.deepcopy(value)),
            clock=lambda: self.now, sleep=self.sleep, phase_guard=lambda _seconds: nullcontext(),
            request_phase=request, request_seconds=request_seconds, active_request=active,
            **({'request_worker': worker} if worker else {}))

    def sleep(self, seconds):
        self.now += seconds

    def test_active_request_witness_precedes_limit_and_request_completes_after_restore(self):
        started, release, finished = threading.Event(), threading.Event(), threading.Event()
        workers = []
        self.addCleanup(release.set)
        def request(_timeout):
            started.set()
            try:
                if not release.wait(2):
                    raise RuntimeError('test worker was not released')
                return {'usage': {'completion_tokens': 8}}
            finally:
                finished.set()
        def start(fn, seconds, clock):
            worker = pressure._ActiveRequest(fn, seconds, clock)
            workers.append(worker)
            self.assertTrue(started.wait(1))
            return worker
        def fetch():
            value = metrics()
            value['backend']['owner_snapshot_valid'] = True
            if started.is_set() and not finished.is_set():
                value['server']['active_requests'] = 1
                value['backend']['maintenance']['foreground'] = 1
            if (self.leaf/'memory.high').read_text() != 'max':
                value['backend']['owner']['optional_physical_bytes'] = 0
                value['backend']['memory']['reason'] = 'moderate'
            return value
        def advance(seconds):
            self.now += seconds
            if self.now >= 2 and (self.leaf/'memory.high').read_text() == 'max':
                release.set()
                self.assertTrue(workers[0].done.wait(1))
        self.sleep = advance
        result = self.run_sample('moderate', recovery=0, fetch=fetch, request=request,
                                 request_seconds=10, active=True, worker=start)
        phases = [r['phase'] for r in result['records']]
        self.assertLess(phases.index('active_witness'), phases.index('moderate'))
        witness = next(r for r in result['records'] if r['phase'] == 'active_witness')
        self.assertEqual(witness['kernel']['memory.high'], 'max')
        self.assertTrue(result['restored'])
        self.assertEqual(result['evidence']['active_optional_retirement_scope'], 'observed')
        self.assertEqual(result['evidence']['optional_before_baseline_order'],
                         'not_established_by_aggregate_snapshots')

    def test_active_requires_physical_optional_and_rejects_fast_completed_request(self):
        def fetch():
            value = metrics()
            value['backend']['owner_snapshot_valid'] = True
            value['backend']['owner']['optional_physical_bytes'] = 0
            return value
        with self.assertRaisesRegex(ValueError, 'resident physical'):
            self.run_sample('moderate', fetch=fetch, request=lambda _: None, active=True)
        self.assertEqual((self.leaf/'memory.high').read_text(), 'max')
        self.assertGreater(metrics()['backend']['owner']['hot_bytes'], 0)
        # Positive booked bytes with zero physical bytes was rejected above.
        def legacy():
            value = metrics()
            value['backend']['owner_snapshot_valid'] = True
            del value['backend']['owner']['optional_physical_bytes']
            return value
        with self.assertRaisesRegex(ValueError, 'resident physical'):
            self.run_sample('moderate', fetch=legacy, request=lambda _: None, active=True)
        class Finished:
            done = threading.Event()
            done.set()
            def result(self): return {'usage': {'completion_tokens': 8}}
        def positive():
            value = metrics()
            value['backend']['owner_snapshot_valid'] = True
            return value
        with self.assertRaisesRegex(ValueError, 'completed before'):
            self.run_sample('moderate', fetch=positive, request=lambda _: None,
                            active=True, worker=lambda *_: Finished())
        self.assertFalse(any(r['kernel']['memory.high'] != 'max'
                             for r in self.saved[-1]['records']))

    def active_setup(self, *, holes=False):
        class Pending:
            done = threading.Event()
            def result(self): raise RuntimeError('HTTP request failed')
        pending = Pending()
        def fetch():
            value = metrics()
            value['backend']['owner_snapshot_valid'] = True
            if self.saved:  # The initial baseline is genuinely idle.
                value['server']['active_requests'] = 1
                value['backend']['maintenance']['foreground'] = 1
            if holes and (self.leaf/'memory.high').read_text() != 'max':
                value['backend']['baseline']['missing_groups'] = 1
            return value
        return pending, fetch

    def test_active_signal_and_http_error_restore_limit(self):
        pending, fetch = self.active_setup()
        def interrupt(_seconds): signal.raise_signal(signal.SIGTERM)
        self.sleep = interrupt
        with pressure.termination_signals(), self.assertRaises(KeyboardInterrupt):
            self.run_sample('moderate', fetch=fetch, request=lambda _: None,
                            active=True, worker=lambda *_: pending)
        self.assertTrue(self.saved[-1]['restored'])
        self.assertEqual((self.leaf/'memory.high').read_text(), 'max')
        self.sleep = lambda seconds: (setattr(self, 'now', self.now + seconds), pending.done.set())
        self.saved.clear()
        with self.assertRaisesRegex(RuntimeError, 'HTTP request failed'):
            self.run_sample('moderate', fetch=fetch, request=lambda _: None,
                            active=True, worker=lambda *_: pending)
        self.assertTrue(self.saved[-1]['restored'])

    def test_active_baseline_holes_fail_and_restore(self):
        pending, fetch = self.active_setup(holes=True)
        with self.assertRaisesRegex(ValueError, 'baseline holes increased'):
            self.run_sample('moderate', fetch=fetch, request=lambda _: None,
                            active=True, worker=lambda *_: pending)
        self.assertTrue(self.saved[-1]['restored'])

    def test_active_severe_allows_holes_and_still_restores_on_request_failure(self):
        pending, fetch = self.active_setup(holes=True)
        self.sleep = lambda seconds: (setattr(self, 'now', self.now + seconds), pending.done.set())
        with self.assertRaisesRegex(RuntimeError, 'HTTP request failed'):
            self.run_sample('severe', fetch=fetch, request=lambda _: None,
                            active=True, worker=lambda *_: pending)
        self.assertTrue(self.saved[-1]['restored'])
        self.assertEqual((self.leaf/'memory.high').read_text(), 'max')

    def test_source_grant_requires_new_empty_ledger_and_later_actual_reclaim(self):
        rows = self.run_sample()['records']
        grant = dict(sequence=1, optional_booked=0, optional_physical=0,
                     requested_bytes=1024, reclaimed_before=50)
        rows[1]['metrics']['backend']['owner']['baseline_reclaim_grant'] = grant
        rows[-1]['metrics']['backend']['baseline']['reclaimed_bytes'] = 51
        self.assertEqual(pressure.classify(rows)['optional_before_baseline_order'],
                         'empty_optional_ledger_at_source_grant_then_physical_reclaim')
        for field, value in [('optional_booked', 1), ('optional_physical', 1),
                             ('requested_bytes', 0), ('sequence', 0), ('reclaimed_before', 51)]:
            with self.subTest(field=field):
                original = grant[field]
                grant[field] = value
                self.assertEqual(pressure.classify(rows)['optional_before_baseline_order'],
                                 'not_established_by_aggregate_snapshots')
                grant[field] = original
        rows[0]['metrics']['backend']['owner']['baseline_reclaim_grant'] = dict(grant)
        self.assertEqual(pressure.classify(rows)['optional_before_baseline_order'],
                         'not_established_by_aggregate_snapshots')

    def test_active_entire_request_deadline_is_bounded_after_restore(self):
        pending, fetch = self.active_setup()
        with self.assertRaisesRegex(TimeoutError, 'entire wall deadline'):
            self.run_sample('moderate', recovery=0, fetch=fetch, request=lambda _: None,
                            request_seconds=4, active=True, worker=lambda *_: pending)
        self.assertLessEqual(self.now, 4.01)
        self.assertTrue(self.saved[-1]['restored'])
        self.assertEqual((self.leaf/'memory.high').read_text(), 'max')

    def test_active_witness_timeout_applies_no_limit(self):
        pending, _ = self.active_setup()
        def idle():
            value = metrics()
            value['backend']['owner_snapshot_valid'] = True
            return value
        with self.assertRaisesRegex(TimeoutError, 'not witnessed active'):
            self.run_sample('moderate', fetch=idle, request=lambda _: None,
                            active=True, worker=lambda *_: pending)
        self.assertLessEqual(self.now, 10.1)
        self.assertTrue(self.saved[-1]['restored'])
        self.assertTrue(all(r['kernel']['memory.high'] == 'max' for r in self.saved[-1]['records']))

    def test_moderate_then_recovery_preserves_full_snapshots(self):
        result = self.run_sample('moderate')
        self.assertTrue(result['restored'])
        self.assertEqual((self.leaf / 'memory.high').read_text(), 'max')
        self.assertEqual(result['records'][1]['kernel']['memory.high'], str((8 + 20) * pressure.GiB - (512 << 20)))
        self.assertEqual(result['records'][-1]['kernel']['memory.high'], 'max')
        self.assertTrue(result['evidence']['quiet_after_restore_observed'])
        self.assertFalse(result['evidence']['optional_charge_reduction_observed'])
        self.assertTrue(result['evidence']['soft_limit_observed'])
        self.assertFalse(result['evidence']['severe_decision_observed'])
        self.assertEqual(result['evidence']['routed_demand_restore'], 'not_tested')
        self.assertIn('memory.pressure', result['records'][0]['kernel'])

    def test_severe_is_bounded_and_recovery_only_changes_no_limit(self):
        result = self.run_sample()
        self.assertEqual(self.now, 4)
        self.assertEqual(result['records'][1]['kernel']['memory.high'], str(14 * pressure.GiB))
        self.now = 0
        result = self.run_sample('recovery')
        self.assertTrue(all(row['kernel']['memory.high'] == 'max' for row in result['records']))

    def test_request_only_after_restore_and_holes_reload_evidence_is_conservative(self):
        completed = False
        def fetch():
            value = metrics()
            if self.now >= 1:
                value['backend']['baseline']['missing_groups'] = 2
            if completed:
                value['backend']['baseline']['missing_groups'] = 1
                value['backend']['baseline']['reloaded_bytes'] = 4096
            return value
        def request(timeout):
            nonlocal completed
            self.assertEqual((self.leaf/'memory.high').read_text(), 'max')
            self.assertEqual(self.now, 2)  # Severe phase ended; recovery not started.
            self.assertEqual(timeout, .5)
            completed = True
            return {'usage': {'completion_tokens': 2}, 'wall_s': .1}
        result = self.run_sample(fetch=fetch, request=request, request_seconds=.5)
        evidence = result['evidence']
        self.assertEqual(evidence['http_request_completion'], 'completed')
        self.assertTrue(evidence['request_with_holes_and_reload_completed'])
        self.assertEqual(evidence['routed_demand_restore'], 'not_established_by_aggregate_metrics')
        self.assertEqual([row['phase'] for row in result['records']][3:5],
                         ['request_before', 'request_after'])
        self.assertTrue(result['restored'])

    def test_request_reports_real_catalog_demand_deltas_when_available(self):
        completed = False
        def fetch():
            value = metrics()
            value['backend']['baseline'].update(demand_wait_count=2+int(completed),
                demand_wait_ns=1000+5000*int(completed),
                demand_loaded_groups=4+int(completed), demand_loaded_bytes=256+64*int(completed))
            return value
        def request(_timeout):
            nonlocal completed
            completed = True
            return {'usage': {'completion_tokens': 2}}
        result = self.run_sample(fetch=fetch, request=request)
        self.assertEqual(result['evidence']['routed_demand_restore'], 'demand_wait_and_worker_load_observed')
        self.assertEqual(result['evidence']['request_demand_counter_deltas'], {
            'demand_wait_count':1, 'demand_wait_ns':5000, 'demand_loaded_groups':1, 'demand_loaded_bytes':64})

    def test_request_error_is_saved_not_retried_and_limit_stays_restored(self):
        calls = 0
        def request(_timeout):
            nonlocal calls
            calls += 1
            raise RuntimeError('server SSE error or incomplete stream')
        with self.assertRaises(RuntimeError): self.run_sample(request=request)
        self.assertEqual(calls, 1)
        self.assertEqual((self.leaf/'memory.high').read_text(), 'max')
        self.assertTrue(self.saved[-1]['request_phase']['attempted'])
        self.assertFalse(self.saved[-1]['request_phase']['completed'])
        self.assertIn('SSE', self.saved[-1]['error'])

    def test_completed_request_without_holes_does_not_prove_restore(self):
        result = self.run_sample(request=lambda _: {'usage': {'completion_tokens': 1}})
        self.assertEqual(result['evidence']['http_request_completion'], 'completed')
        self.assertFalse(result['evidence']['request_with_holes_and_reload_completed'])
        with self.assertRaises(ValueError): self.run_sample(request=lambda _: {}, request_seconds=601)

    def test_failure_and_keyboard_interrupt_restore_max(self):
        for error in [OSError('HTTP disappeared'), TimeoutError('early network timeout'), KeyboardInterrupt()]:
            with self.subTest(error=type(error).__name__):
                calls = 0
                def broken():
                    nonlocal calls
                    calls += 1
                    if calls > 1:
                        raise error
                    return metrics()
                with self.assertRaises(type(error)):
                    self.run_sample(fetch=broken)
                self.assertEqual((self.leaf / 'memory.high').read_text(), 'max')
                self.assertTrue(self.saved[-1]['restored'])
                self.assertIn(type(error).__name__, self.saved[-1]['error'])

    def test_sigterm_runs_restoration(self):
        calls = 0
        def interrupted():
            nonlocal calls
            calls += 1
            if calls > 1:
                signal.raise_signal(signal.SIGTERM)
            return metrics()
        old = signal.getsignal(signal.SIGTERM)
        with pressure.termination_signals(), self.assertRaises(KeyboardInterrupt):
            self.run_sample(fetch=interrupted)
        self.assertEqual(signal.getsignal(signal.SIGTERM), old)
        self.assertTrue(self.saved[-1]['restored'])

    def test_changed_pid_identity_restores(self):
        calls = 0
        def identity():
            nonlocal calls
            calls += 1
            return {'pid': 1234, 'start_ticks': 100 if calls <= 2 else 200}
        with self.assertRaisesRegex(ValueError, 'identity changed'):
            self.run_sample(identity=identity)
        self.assertTrue(self.saved[-1]['restored'])

    def test_kernel_oom_aborts_and_restores(self):
        def sleep(seconds):
            self.now += seconds
            (self.leaf / 'memory.events').write_text('oom 1\noom_kill 0\n')
        self.sleep = sleep
        with self.assertRaisesRegex(ValueError, 'kernel reported OOM'):
            self.run_sample()
        self.assertTrue(self.saved[-1]['restored'])

    def test_refuses_existing_limits_or_bad_baseline_without_mutation(self):
        for name in ['memory.high', 'memory.max']:
            (self.leaf / name).write_text('1024')
            with self.assertRaises(ValueError):
                self.run_sample()
            self.assertEqual((self.leaf / name).read_text(), '1024')
            (self.leaf / name).write_text('max')
        for kind in ['swap', 'stale', 'busy', 'pressure', 'failed']:
            def bad():
                value = metrics()
                if kind == 'swap': value['backend']['memory']['process_swap_bytes'] = 1
                if kind == 'stale': value['backend']['memory']['sample_age_ms'] = 3000
                if kind == 'busy': value['server']['active_requests'] = 1
                if kind == 'pressure': value['backend']['memory']['severe'] = True
                if kind == 'failed': value['backend']['maintenance']['sampler_failed'] = True
                return value
            with self.subTest(kind=kind), self.assertRaises(ValueError):
                self.run_sample(fetch=bad)
            self.assertEqual((self.leaf / 'memory.high').read_text(), 'max')

    def test_rejects_unbounded_duration(self):
        for phase, seconds in [('severe', 11), ('moderate', 31), ('recovery', 61)]:
            with self.assertRaises(ValueError): self.run_sample(phase, seconds)
        with self.assertRaises(ValueError): self.run_sample(recovery=61)

    def test_conservative_lifecycle_classification(self):
        result = self.run_sample()
        rows = result['records']
        rows[1]['metrics']['backend']['owner']['hot_bytes'] = 0
        rows[2]['metrics']['backend']['baseline']['missing_groups'] = 1
        rows[-1]['metrics']['backend']['baseline']['reloaded_bytes'] = 1024
        evidence = pressure.classify(rows)
        self.assertTrue(evidence['optional_charge_reduction_observed'])
        self.assertTrue(evidence['baseline_holes_observed'])
        self.assertTrue(evidence['baseline_reload_observed'])
        self.assertEqual(evidence['http_request_completion'], 'not_tested')

    def identity_fixture(self, leaf):
        proc = self.root / 'proc'
        target = proc / '1234'
        (target / 'fd').mkdir(parents=True)
        (target / 'net').mkdir()
        (proc / 'self').mkdir()
        (proc / 'self/cgroup').write_text('0::/shared-codex\n')
        (target / 'cgroup').write_text('0::/' + str(leaf.relative_to(self.root / 'cgroup')) + '\n')
        (target / 'status').write_text('Uid:\t' + '\t'.join([str(os.getuid())] * 4) + '\n')
        (target / 'stat').write_text('1234 (ds41-server) ' + ' '.join(['S'] + ['0'] * 18 + ['100']) + '\n')
        binary = self.root / 'ds41-server'
        binary.touch()
        (target / 'exe').symlink_to(binary)
        (target / 'fd/5').symlink_to('socket:[999]')
        (target / 'net/tcp').write_text('header\n0: 0100007F:1FCE 00000000:0000 0A 0 0 0 0 0 999\n')
        args = dict(proc=proc, cgroup=self.root / 'cgroup')
        return target, args

    def test_pid_leaf_and_http_listen_socket_identity(self):
        target, args = self.identity_fixture(self.leaf)
        identity = pressure.process_identity(1234, self.leaf, 'http://127.0.0.1:8142', **args)
        self.assertEqual(identity['start_ticks'], 100)
        (target / 'fd/5').unlink()
        with self.assertRaisesRegex(ValueError, 'socket'):
            pressure.process_identity(1234, self.leaf, 'http://127.0.0.1:8142', **args)
        (self.leaf / 'cgroup.procs').write_text('1234\n2345\n')
        with self.assertRaisesRegex(ValueError, 'exactly'):
            pressure.process_identity(1234, self.leaf, 'http://127.0.0.1:8142', **args)


    def test_dedicated_current_user_manager_units(self):
        uid = os.getuid()
        base = self.root / f'cgroup/user.slice/user-{uid}.slice/user@{uid}.service/app.slice'
        target, args = self.identity_fixture(self.leaf)
        for unit in ('ds41-pressure-test.service', 'ds41-mtp-test.service'):
            leaf = base / unit / 'server'
            leaf.mkdir(parents=True)
            (leaf / 'cgroup.procs').write_text('1234\n')
            member = '/' + str(leaf.relative_to(self.root / 'cgroup'))
            (target / 'cgroup').write_text('0::' + member + '\n')
            with self.subTest(unit=unit):
                identity = pressure.process_identity(1234, leaf, 'http://127.0.0.1:8142', **args)
                self.assertEqual(identity['cgroup'], member)
        # A dedicated-looking unit must still be distinct from the caller.
        (args['proc'] / 'self/cgroup').write_text((target / 'cgroup').read_text())
        with self.assertRaisesRegex(ValueError, 'shared'):
            pressure.process_identity(1234, leaf, 'http://127.0.0.1:8142', **args)

    def test_other_user_shared_scope_and_symlink_paths_are_rejected(self):
        uid = os.getuid()
        target, args = self.identity_fixture(self.leaf)
        for relative in (
            f'user.slice/user-{uid+1}.slice/user@{uid+1}.service/app.slice/ds41-mtp-test.service/server',
            f'user.slice/user-{uid}.slice/user@{uid}.service/app.slice/codex.scope/server',
            f'user.slice/user-{uid}.slice/user@{uid}.service/app.slice/ds41-mtp-test.service',
            'system.slice/ds41-mtp-test.service/server',
        ):
            leaf = args['cgroup'] / relative
            with self.subTest(relative=relative), self.assertRaisesRegex(ValueError, 'dedicated'):
                pressure.process_identity(1234, leaf, 'http://127.0.0.1:8142', **args)
        # Even an allowed lexical path cannot redirect to another cgroup.
        leaf = args['cgroup'] / f'user.slice/user-{uid}.slice/user@{uid}.service/app.slice/ds41-mtp-test.service/server'
        leaf.parent.mkdir(parents=True)
        leaf.symlink_to(self.leaf, target_is_directory=True)
        with self.assertRaisesRegex(ValueError, 'symlink'):
            pressure.process_identity(1234, leaf, 'http://127.0.0.1:8142', **args)


if __name__ == '__main__':
    unittest.main()
