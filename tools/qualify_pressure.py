#!/usr/bin/env python3
"""Bounded manual memory-pressure sampler for one isolated DS41 server.

Changes only the explicit server leaf's memory.high, then restores max. Sends
an optional explicit request only after restoring memory.high. Never changes
memory.max or starts competing workloads.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import signal
import time
from urllib.parse import urlsplit
from urllib.request import urlopen

from benchmark import deadline, post, read_stream

GiB = 1 << 30


@contextmanager
def termination_signals():
    def interrupted(number, _frame):
        raise KeyboardInterrupt(f'termination signal {number}')
    previous = {number: signal.signal(number, interrupted)
                for number in (signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for number, handler in previous.items():
            signal.signal(number, handler)


def process_identity(pid: int, leaf: Path, url: str, *, proc: Path = Path('/proc'),
                     cgroup: Path = Path('/sys/fs/cgroup')) -> dict:
    target = proc / str(pid)
    if pid <= 1 or pid == os.getpid():
        raise ValueError('target must be a different live server PID')
    uid = os.getuid()
    allowed = {cgroup / 'system.slice/ds41-pressure-test.service/server'}
    user_units = cgroup / f'user.slice/user-{uid}.slice/user@{uid}.service/app.slice'
    allowed.update(user_units / unit / 'server' for unit in
                   ('ds41-pressure-test.service', 'ds41-mtp-test.service'))
    if leaf not in allowed:
        raise ValueError('only an explicitly dedicated DS41 test server leaf for the current user is accepted')
    if leaf.is_symlink() or leaf.resolve() != leaf:
        raise ValueError('cgroup leaf must not contain symlinks')
    if set((leaf / 'cgroup.procs').read_text().split()) != {str(pid)}:
        raise ValueError('isolated server leaf must contain exactly the target PID')
    member = '/' + str(leaf.relative_to(cgroup))
    if f'0::{member}' not in (target / 'cgroup').read_text().splitlines():
        raise ValueError('target PID does not belong to the explicit leaf')
    if (proc / 'self/cgroup').read_text().splitlines() == (target / 'cgroup').read_text().splitlines():
        raise ValueError('refusing to constrain the sampler/shared Codex cgroup')
    executable = (target / 'exe').resolve(strict=True)
    if executable.name != 'ds41-server':
        raise ValueError('target executable must be ds41-server')
    uid_line = next(line for line in (target / 'status').read_text().splitlines()
                    if line.startswith('Uid:'))
    if any(int(value) != os.getuid() for value in uid_line.split()[1:]):
        raise ValueError('target must run as the current limited user')
    stat = (target / 'stat').read_text()
    start_ticks = int(stat[stat.rfind(')') + 2:].split()[19])
    endpoint = urlsplit(url)
    if endpoint.scheme != 'http' or endpoint.hostname != '127.0.0.1' or not endpoint.port:
        raise ValueError('use explicit http://127.0.0.1:PORT')
    if endpoint.username or endpoint.password or endpoint.path not in ('', '/') or endpoint.query or endpoint.fragment:
        raise ValueError('endpoint must be a bare local HTTP origin')
    sockets = set()
    for entry in (target / 'fd').iterdir():
        try:
            sockets.add(entry.readlink().name)
        except OSError:
            continue  # A worker may close an unrelated descriptor concurrently.
    listening = False
    for line in (target / 'net/tcp').read_text().splitlines()[1:]:
        fields = line.split()
        address, port = fields[1].split(':')
        if (fields[3] == '0A' and int(port, 16) == endpoint.port and
                address in ('0100007F', '00000000') and f'socket:[{fields[9]}]' in sockets):
            listening = True
    if not listening:
        raise ValueError('HTTP listening socket is not owned by the target PID')
    return {'pid': pid, 'start_ticks': start_ticks, 'executable': str(executable), 'cgroup': member}


def kernel_snapshot(leaf: Path) -> dict:
    return {name: (leaf / name).read_text().strip() for name in
            ('memory.current', 'memory.high', 'memory.max', 'memory.events', 'memory.pressure')}


def event_counts(text: str) -> dict[str, int]:
    return {name: int(value) for name, value in (line.split() for line in text.splitlines())}


def check_metrics(value: dict, *, baseline: bool = False) -> None:
    backend = value['backend']
    memory, maintenance = backend['memory'], backend['maintenance']
    if not value['readiness']['ready'] or maintenance['poisoned'] or maintenance['sampler_failed']:
        raise ValueError('server is unhealthy or poisoned')
    if not memory['sample_valid'] or not 0 <= memory['sample_age_ms'] <= 2500:
        raise ValueError('memory telemetry missing or stale')
    if memory['process_swap_bytes'] or maintenance['stopping']:
        raise ValueError('server swapped or is stopping')
    if baseline and (memory['severe'] or memory['blocks_admitted_maintenance']):
        raise ValueError('baseline is already under actual memory pressure')
    if baseline and (value['server']['active_requests'] or value.get('pending_jobs') or maintenance['foreground']):
        raise ValueError('baseline must be idle with no pending requests')


def classify(records: list[dict]) -> dict:
    first = records[0]['metrics']['backend']
    initial_hot = first.get('owner', {}).get('hot_bytes')
    initial_missing = first['baseline']['missing_groups']
    initial_reload = first['baseline']['reloaded_bytes']
    hot_reduction = holes = reloads = quiet = reserve_only = severe = False
    constraint_observed = False
    for record in records[1:]:
        backend = record['metrics']['backend']
        hot = backend.get('owner', {}).get('hot_bytes')
        hot_reduction |= initial_hot is not None and hot is not None and hot < initial_hot
        holes |= backend['baseline']['missing_groups'] > initial_missing
        reloads |= backend['baseline']['reloaded_bytes'] > initial_reload
        quiet |= record['phase'] == 'recovery' and backend['memory']['reason'] == 'quiet'
        reserve_only |= record['phase'] != 'baseline' and backend['memory'].get('reserve_only', False)
        severe |= record['phase'] != 'baseline' and backend['memory'].get('severe', False)
        constraint_observed |= record['kernel']['memory.high'] != 'max'
    before_request = next((r for r in records if r['phase'] == 'request_before'), None)
    after_request = next((r for r in records if r['phase'] == 'request_after'), None)
    request_completed = after_request is not None
    holes_before = bool(before_request and before_request['metrics']['backend']['baseline']['missing_groups'])
    reload_during = bool(before_request and after_request and
        after_request['metrics']['backend']['baseline']['reloaded_bytes'] >
        before_request['metrics']['backend']['baseline']['reloaded_bytes'])
    healthy_after = False
    if after_request:
        try:
            check_metrics(after_request['metrics'])
            healthy_after = after_request['kernel']['memory.high'] == 'max'
        except (KeyError, ValueError):
            pass
    demand_deltas = None
    if before_request and after_request:
        before_baseline = before_request['metrics']['backend']['baseline']
        after_baseline = after_request['metrics']['backend']['baseline']
        names = ('demand_wait_count', 'demand_wait_ns', 'demand_loaded_groups', 'demand_loaded_bytes')
        if all(name in before_baseline and name in after_baseline for name in names):
            deltas = {name: int(after_baseline[name]) - int(before_baseline[name]) for name in names}
            if all(value >= 0 for value in deltas.values()):
                demand_deltas = deltas
    demand_observed = bool(request_completed and healthy_after and demand_deltas
        and demand_deltas['demand_wait_count'] > 0 and demand_deltas['demand_wait_ns'] > 0
        and demand_deltas['demand_loaded_groups'] > 0 and demand_deltas['demand_loaded_bytes'] > 0)
    return {'optional_charge_reduction_observed': hot_reduction,
            'baseline_holes_observed': holes, 'baseline_reload_observed': reloads,
            'soft_limit_observed': constraint_observed,
            'reserve_only_decision_observed': reserve_only, 'severe_decision_observed': severe,
            'quiet_after_restore_observed': quiet,
            'routed_demand_restore': ('demand_wait_and_worker_load_observed' if demand_observed else
                                      'not_established_by_aggregate_metrics' if before_request else 'not_tested'),
            'request_demand_counter_deltas': demand_deltas,
            'http_request_completion': ('completed' if request_completed else
                                        'not_completed' if before_request else 'not_tested'),
            'baseline_holes_immediately_before_request': holes_before,
            'baseline_reload_during_request_observed': reload_during,
            'request_with_holes_and_reload_completed': request_completed and holes_before and reload_during and healthy_after,
            'healthy_after_request_observed': healthy_after,
            'optional_before_baseline_order': 'not_established_by_aggregate_snapshots',
            'scope': 'kernel constraint and lifecycle counters; optional real request recovery, no route-level attribution or induced PSI claim'}


def sample(leaf: Path, phase: str, seconds: float, recovery: float, *, metrics,
           identity, save, clock=time.monotonic, sleep=time.sleep,
           phase_guard=deadline, request_phase=None, request_seconds: float = 60) -> dict:
    if phase not in ('moderate', 'severe', 'recovery'):
        raise ValueError('unknown phase')
    maximum = {'moderate': 30, 'severe': 10, 'recovery': 60}[phase]
    if not 1 <= seconds <= maximum or not 0 <= recovery <= 60:
        raise ValueError('phase duration exceeds its finite bound')
    if request_phase is not None and not 0 < request_seconds <= 600:
        raise ValueError('request duration must be(0,600] seconds')
    original = identity()
    initial_kernel = kernel_snapshot(leaf)
    if initial_kernel['memory.max'] != 'max' or initial_kernel['memory.high'] != 'max':
        raise ValueError('memory.max and memory.high must both initially be max')
    if not os.access(leaf / 'memory.high', os.W_OK):
        raise PermissionError('dedicated memory.high is not writable')
    initial = metrics()
    check_metrics(initial, baseline=True)
    started = clock()
    result = {'started_utc': datetime.now(timezone.utc).isoformat(), 'identity': original,
              'phase': phase, 'seconds': seconds, 'recovery_seconds': recovery,
              'records': [], 'restored': False, 'error': None}
    baseline_events = event_counts(initial_kernel['memory.events'])

    def record(label: str, value: dict | None = None) -> None:
        if identity() != original:
            raise ValueError('target PID identity changed')
        value = metrics() if value is None else value
        kernel = kernel_snapshot(leaf)
        result['records'].append({'elapsed_s': clock() - started, 'phase': label,
                                  'kernel': kernel, 'metrics': value})
        result['evidence'] = classify(result['records'])
        save(result)  # Preserve the actual failing snapshot before rejecting it.
        check_metrics(value)
        if kernel['memory.max'] != 'max':
            raise ValueError('memory.max changed during qualification')
        events = event_counts(kernel['memory.events'])
        if any(events.get(key, 0) > baseline_events.get(key, 0) for key in ('oom', 'oom_kill')):
            raise ValueError('kernel reported OOM during qualification')

    record('baseline', initial)
    try:
        if phase != 'recovery':
            current = int(initial_kernel['memory.current'])
            reserve = initial['backend']['memory']['required_unallocated_bytes']
            allowance = max(9 * GiB, reserve - (512 << 20)) if phase == 'moderate' else 6 * GiB
            (leaf / 'memory.high').write_text(str(current + allowance))
        try:
            with phase_guard(seconds):
                end = clock() + seconds
                while clock() < end:
                    record(phase)
                    sleep(min(1, max(0, end - clock())))
        except TimeoutError:
            if clock() - started < seconds - 0.1:
                raise  # An early HTTP timeout is a failure, not the phase timer.
    except BaseException as error:
        result['error'] = f'{type(error).__name__}: {error}'
        raise
    finally:
        try:
            (leaf / 'memory.high').write_text('max')
            result['restored'] = True
        except OSError as error:
            result['restoration_error'] = f'{type(error).__name__}: {error}'
            raise
        finally:
            save(result)
    if request_phase is not None:
        # The severe constraint's timer/finally has ended before any request.
        # Never retry: a client error may still leave accepted server work.
        try:
            if (leaf / 'memory.high').read_text().strip() != 'max':
                raise ValueError('request phase requires restored memory.high=max')
            record('request_before')
            result['request_phase'] = {'attempted': True, 'completed': False,
                                       'deadline_s': request_seconds}
            save(result)
            request_end = clock() + request_seconds
            with phase_guard(request_seconds):
                measured = request_phase(request_seconds)
            if clock() > request_end:
                raise TimeoutError('post-restore request exceeded its wall deadline')
            usage = measured.get('usage', {})
            if int(usage.get('completion_tokens', 0)) <= 0:
                raise ValueError('request returned no generated tokens')
            result['request_phase'].update(completed=True, measurement=measured)
            record('request_after')
        except BaseException as error:
            result['error'] = f'{type(error).__name__}: {error}'
            save(result)
            raise
    if phase != 'recovery' and recovery:
        try:
            with phase_guard(recovery):
                end = clock() + recovery
                while clock() < end:
                    record('recovery')
                    sleep(min(1, max(0, end - clock())))
        except TimeoutError as error:
            if clock() < end - 0.1:
                result['error'] = f'{type(error).__name__}: {error}'
                save(result)
                raise
        except BaseException as error:
            result['error'] = f'{type(error).__name__}: {error}'
            save(result)
            raise
    result['evidence'] = classify(result['records'])
    save(result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--leaf', type=Path, required=True)
    parser.add_argument('--pid', type=int, required=True)
    parser.add_argument('--url', default='http://127.0.0.1:8142')
    parser.add_argument('--phase', choices=('moderate', 'severe', 'recovery'), required=True)
    parser.add_argument('--seconds', type=float, default=None)
    parser.add_argument('--recovery-seconds', type=float, default=45)
    parser.add_argument('--request-json', type=Path,
                        help='optional explicit chat request; sent once only after memory.high=max')
    parser.add_argument('--request-seconds', type=float, default=60,
                        help='separate post-restore request wall cap, at most600 seconds')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if os.getuid() == 0:
        parser.error('run as the limited server user, not root')
    seconds = args.seconds if args.seconds is not None else {'moderate': 15, 'severe': 10, 'recovery': 45}[args.phase]
    request_body = None
    if args.request_json:
        if not 0 < args.request_seconds <= 600:
            parser.error('request-seconds must be(0,600]')
        try:
            if args.request_json.stat().st_size > 1 << 20:
                parser.error('request JSON must be at most1MiB')
            request_body = json.loads(args.request_json.read_text())
        except (OSError, ValueError) as error:
            parser.error(f'cannot read request JSON: {error}')
        if (not isinstance(request_body, dict) or not isinstance(request_body.get('messages'), list)
                or not request_body['messages'] or type(request_body.get('max_tokens')) is not int
                or not 1 <= request_body['max_tokens'] <= 128):
            parser.error('request JSON needs explicit messages and max_tokens1..128')
        request_body = {**request_body, 'stream': True, 'stream_options': {'include_usage': True}}
    def send_request(timeout):
        started = time.monotonic()
        with post(args.url.rstrip('/') + '/v1/chat/completions', request_body, timeout) as response:
            measured = read_stream(response, started)
        return {**measured, 'request': request_body}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    def save(result):
        temporary = args.output.with_suffix(args.output.suffix + '.tmp')
        temporary.write_text(json.dumps(result, indent=2) + '\n')
        temporary.replace(args.output)
    def metrics():
        with urlopen(args.url.rstrip('/') + '/metrics', timeout=2) as response:
            return json.load(response)
    try:
        with termination_signals(), deadline(180 + (args.request_seconds if request_body else 0)):
            result = sample(args.leaf, args.phase, seconds, args.recovery_seconds,
                            metrics=metrics, identity=lambda: process_identity(args.pid, args.leaf, args.url), save=save,
                            request_phase=send_request if request_body else None,
                            request_seconds=args.request_seconds)
        print(json.dumps(result['evidence'], indent=2))
    except (OSError, ValueError, KeyError, TimeoutError, RuntimeError) as error:
        parser.exit(2, f'pressure qualification failed: {error}\n')


if __name__ == '__main__':
    main()
