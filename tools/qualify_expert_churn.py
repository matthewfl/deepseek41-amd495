#!/usr/bin/env python3
"""Real pi coding soak with seeded native-expert demotion/reload fault injection.

Launches a dedicated test server by default; stop any existing GPU server first.
Faults use the normal event/lease-safe publication and asynchronous loader paths.
"""
from __future__ import annotations
import argparse
from dataclasses import replace
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

from gpu_lock import exclusive_gpu
from server import ROOT, ServerConfig
from qualify_pi import wait_ready


def validate_pi_provider(url, settings=None):
    path = settings or Path.home()/'.pi/agent/models.json'
    data = json.loads(path.read_text())
    base = data.get('providers', {}).get('local-ds41', {}).get('baseUrl', '')
    if base.rstrip('/') != url.rstrip('/') + '/v1':
        raise ValueError('pi local-ds41 provider URL does not match the tested server')


def metrics(url):
    with urlopen(url.rstrip('/') + '/metrics', timeout=5) as response:
        return json.load(response)['backend']


def counter(value, section, key):
    item = value.get(section, {}).get(key)
    if type(item) is not int or item < 0:
        raise AssertionError(f'missing/invalid metric {section}.{key}')
    return item


def check_residency(initial, current):
    if current.get('baseline', {}).get('ready') is not True:
        raise AssertionError('resident fallback coverage lost; expert disk waits must not be required')
    if counter(current, 'baseline', 'missing_groups'):
        raise AssertionError('an expert has no resident fallback')
    for key in ('demand_wait_count', 'demand_wait_ns'):
        before, after = counter(initial, 'baseline', key), counter(current, 'baseline', key)
        if after != before:
            raise AssertionError(f'expert disk wait detected: {key} changed {before} -> {after}')


def check_coverage(initial, final, minimum, seed, native_observed=False):
    check_residency(initial, final)
    fault = final.get('expert_churn', {})
    if fault.get('enabled') is not True or fault.get('seed') != seed:
        raise AssertionError('server did not run the requested seeded fault injection')
    demotions = counter(final, 'expert_churn', 'demotions') - initial.get('expert_churn', {}).get('demotions', 0)
    if demotions < minimum or not counter(final, 'expert_churn', 'retirement_enqueued_bytes'):
        raise AssertionError(f'insufficient actual precision demotions: {demotions} < {minimum}')
    for key in ('loaded_bytes', 'reclaimed_bytes'):
        if counter(final, 'owner', key) <= initial.get('owner', {}).get(key, 0):
            raise AssertionError(f'no actual asynchronous expert {key} observed')
    if counter(final, 'owner', 'load_failures') != initial.get('owner', {}).get('load_failures', 0):
        raise AssertionError('expert loader failures during soak')
    if not native_observed and final.get('owner', {}).get('route_observations', {}).get('native', 0) <= 0:
        raise AssertionError('no actual native expert routing observed during churn')
    return {'demotions': demotions, 'retirement_enqueued_bytes': fault['retirement_enqueued_bytes']}


def stop(process):
    if process is None or process.poll() is not None:
        return
    # qualify_pi handles TERM by unwinding and cleaning up its pi/tool group.
    os.killpg(process.pid, signal.SIGTERM)
    try:
        process.wait(timeout=12)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()


def soak(args, out, server_log=None, server_process=None):
    url = args.url
    wait_ready(url, args.startup_seconds, server_process)
    initial = metrics(url)
    (out/'initial-metrics.json').write_text(json.dumps(initial, indent=2)+'\n')
    check_residency(initial, initial)  # fail before spending time on a degraded server
    report = {'passed': False, 'seed': args.seed, 'minimum_decode_tps': args.min_decode_tps,
              'minimum_demotions': args.min_demotions, 'initial': initial}
    client = None
    started = time.monotonic()
    native_observed = False
    try:
        command = [sys.executable, str(ROOT/'tools/qualify_pi.py'),
                   '--output', str(out/'pi'), '--min-seconds', str(args.seconds),
                   '--rounds', '2', '--timeout', str(args.turn_timeout),
                   '--min-decode-tps', str(args.min_decode_tps), '--server-url', url]
        if server_log:
            command += ['--server-log', str(server_log)]
        else:
            command += ['--journal-unit', args.journal_unit]
        with (out/'pi.stdout').open('w') as stdout, (out/'pi.stderr').open('w') as stderr, \
                (out/'metrics.jsonl').open('w') as evidence:
            client = subprocess.Popen(command, stdout=stdout, stderr=stderr, start_new_session=True)
            while True:
                if server_process is not None and server_process.poll() is not None:
                    raise AssertionError(f'test server exited ({server_process.returncode})')
                current = metrics(url)
                evidence.write(json.dumps({'seconds': time.monotonic()-started, 'backend': current})+'\n')
                evidence.flush()
                check_residency(initial, current)
                native_observed |= current.get('owner', {}).get('route_observations', {}).get('window_native', 0) > 0
                fault = current.get('expert_churn')
                if fault and (fault.get('enabled') is not True or fault.get('seed') != args.seed):
                    raise AssertionError('running server has incorrect/disabled fault injection')
                if client.poll() is not None:
                    if client.returncode:
                        raise AssertionError(f'pi coding/TPS test failed ({client.returncode}); see pi/report.json')
                    break
                if time.monotonic()-started > args.seconds + 2*args.turn_timeout:
                    raise TimeoutError('interactive soak exceeded its overall deadline')
                time.sleep(.5)
        final = metrics(url)
        report['final'] = final
        report['coverage'] = check_coverage(initial, final, args.min_demotions, args.seed, native_observed)
        pi = json.loads((out/'pi/report.json').read_text())
        if not pi.get('passed') or len(pi.get('turns', [])) < 6:
            raise AssertionError('missing successful multi-turn coding evidence')
        if time.monotonic()-started < args.seconds:
            raise AssertionError('soak did not run for the required duration')
        report['passed'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
    finally:
        stop(client)
        report['seconds'] = time.monotonic()-started
        (out/'report.json').write_text(json.dumps(report, indent=2)+'\n')
    if not report['passed']:
        raise AssertionError(report['error'])
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=ROOT/'config/local.toml')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=54593)
    parser.add_argument('--seconds', type=float, default=600)
    parser.add_argument('--min-decode-tps', type=float, default=17)
    parser.add_argument('--min-demotions', type=int, default=20)
    parser.add_argument('--startup-seconds', type=float, default=900)
    parser.add_argument('--turn-timeout', type=float, default=300)
    parser.add_argument('--url', default='http://127.0.0.1:8142')
    parser.add_argument('--attach', action='store_true', help='use an already fault-enabled service')
    parser.add_argument('--journal-unit', default='ds41-server')
    args = parser.parse_args()
    if not 0 <= args.seed < 2**64 or args.min_demotions < 1:
        parser.error('invalid seed or demotion count')
    for name in ('seconds', 'min_decode_tps', 'startup_seconds', 'turn_timeout'):
        if not math.isfinite(getattr(args,name)) or getattr(args,name) <= 0:
            parser.error(f'{name} must be finite and positive')
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    process = None
    try:
        validate_pi_provider(args.url)
        if args.attach:
            report = soak(args, out)
        else:
            config = ServerConfig.read(args.config)
            # Keep the tested configuration: do not silently downsize context/slots.
            if args.url.rstrip('/') != f'http://127.0.0.1:{config.port}':
                raise ValueError('--url must match the configured local port and pi provider')
            config = replace(config, host='127.0.0.1')
            binary = ROOT/'build/server/ds41-server'
            config = config.prepared(binary.parent/'ds41-checkpoint-converter')
            config.check_inputs(binary)
            env = config.environment(dict(os.environ))
            env['LUCE_DS41_TEST_EXPERT_CHURN_SEED'] = str(args.seed)
            with exclusive_gpu(), (out/'server.log').open('w') as log:
                process = subprocess.Popen(config.command(binary), env=env, stdout=log,
                                           stderr=log, start_new_session=True)
                try:
                    report = soak(args, out, out/'server.log', process)
                finally:
                    stop(process)
        print(json.dumps({'passed': report['passed'], 'coverage': report['coverage']}))
        return 0
    except Exception as error:
        # Preserve failures before the soak starts as well (e.g. missing baseline).
        if not (out/'report.json').exists():
            (out/'report.json').write_text(json.dumps({'passed': False, 'error': str(error)}, indent=2)+'\n')
        print(str(error), file=sys.stderr)
        return 1
    finally:
        stop(process)


if __name__ == '__main__':
    raise SystemExit(main())
