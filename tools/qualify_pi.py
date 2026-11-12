#!/usr/bin/env python3
"""Opt-in real-pi coding/continuation acceptance test; requires a running DS41 server.

Run: python3 tools/qualify_pi.py --output /tmp/ds41-pi-evidence
The output directory must not exist. It retains the workspace, session, per-turn
JSONL/stderr, independent checks and timings even when a turn fails.
"""
from __future__ import annotations

import argparse
import ast
import json
import hashlib
import os
import re
import math
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

PROMPTS = (
    "Read calc.py. Fix add(a, b) to return their sum. Create test_calc.py using "
    "Python unittest with positive, negative and zero cases. Run python3 -m unittest -v. "
    "Actually edit the files and run the tests; do not just describe a solution.",
    "Keep the previous work. Add clamp(value, lower, upper) to calc.py: return value "
    "bounded inclusively by lower and upper; raise ValueError when lower > upper. "
    "Extend test_calc.py with below, inside, above, equal-bound and reversed-bound "
    "cases. Run python3 -m unittest -v.",
    "Keep both existing functions and tests. Add sum_nonnegative(values), summing "
    "only values >= 0, returning zero for an empty input. Add tests for empty, mixed "
    "and all-negative inputs. Run python3 -m unittest -v and briefly report the result.",
)


def run_bounded(command, cwd, timeout, stdout, stderr):
    """Bound the entire client/tool process group, including on interruption."""
    started = time.monotonic()
    with stdout.open('w') as out, stderr.open('w') as err:
        process = subprocess.Popen(command, cwd=cwd, stdout=out, stderr=err,
                                   start_new_session=True)
        try:
            code = process.wait(timeout=timeout)
        finally:
            # Tools may outlive their immediate parent after cancellation.
            try:
                os.killpg(process.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
            # A tool can ignore TERM even after the client exits. Do not leave
            # such descendants running after a failed or completed test turn.
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
    if code:
        raise RuntimeError(f'command exited {code}; see {stderr}')
    return time.monotonic() - started


def verify(workspace, stage):
    # Execute in a fresh interpreter: no module cache or reliance on model tests.
    checks = '''import calc
assert calc.add(7, 4) == 11
assert calc.add(-3, 1) == -2
assert calc.add(0, 0) == 0
'''
    if stage >= 2:
        checks += '''assert calc.clamp(-4, 0, 3) == 0
assert calc.clamp(2, 0, 3) == 2
assert calc.clamp(8, 0, 3) == 3
assert calc.clamp(2, 1, 1) == 1
try:
    calc.clamp(0, 3, 1)
except ValueError:
    pass
else:
    raise AssertionError("reversed bounds must fail")
'''
    if stage >= 3:
        checks += '''assert calc.sum_nonnegative([]) == 0
assert calc.sum_nonnegative([-3, 0, 2, 5, -8]) == 7
assert calc.sum_nonnegative([-1, -2]) == 0
'''
    if stage > 3:
        tree = ast.parse((workspace / 'test_calc.py').read_text())
        if not any(isinstance(node, ast.FunctionDef) and node.name == f'test_continuation_{stage}'
                   for node in ast.walk(tree)):
            raise AssertionError('missing requested continuation test method')
    if not (workspace / 'test_calc.py').is_file():
        raise AssertionError('pi did not create test_calc.py')
    subprocess.run([sys.executable, '-I', '-c',
                    'import sys; sys.path.insert(0, ".");\n' + checks],
                   cwd=workspace, check=True, timeout=15, capture_output=True)
    result = subprocess.run([sys.executable, '-m', 'unittest', 'discover', '-v'],
                            cwd=workspace, check=True, timeout=30,
                            capture_output=True, text=True)
    if 'Ran 0 tests' in result.stderr:
        raise AssertionError('model tests did not discover any tests')
    return result.stdout + result.stderr


def validate_events(path):
    events = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not any(e.get('type') == 'tool_execution_start' for e in events):
        raise AssertionError('pi did not execute any tools')
    messages = [e.get('message', {}) for e in events if e.get('type') == 'message_end']
    errors = [m for m in messages if m.get('stopReason') in ('error', 'aborted')]
    if errors:
        raise AssertionError(f'pi returned an error/aborted message: {errors}')
    assistants = [m for m in messages if m.get('role') == 'assistant']
    if not assistants:
        raise AssertionError('missing completed assistant message')
    return len(assistants)


def journal_cursor(unit):
    result = subprocess.run(['journalctl', '--user', '-u', unit, '-n', '1',
                             '--show-cursor', '--no-pager'], check=True,
                            capture_output=True, text=True, timeout=10)
    match = re.search(r'-- cursor: (.+)', result.stdout)
    if not match:
        raise RuntimeError('cannot obtain server journal cursor for TPS checks')
    return match.group(1)


def completion_log(unit, cursor, source=None):
    if source is not None:
        with source.open() as stream:
            stream.seek(int(cursor))
            return stream.read()
    result = subprocess.run(['journalctl', '--user', '-u', unit,
                             '--after-cursor', cursor, '-o', 'cat', '--no-pager'],
                            check=True, capture_output=True, text=True, timeout=10)
    return result.stdout


def coding_prompt(stage):
    if stage <= len(PROMPTS):
        return PROMPTS[stage - 1]
    a, b = (stage * 37) % 199 - 100, (stage * 83) % 197 - 98
    return (f'Keep all functions and existing tests. Edit test_calc.py to add a new '
            f'unittest method named test_continuation_{stage} checking '
            f'add({a}, {b}) == {a+b}, clamp({a}, -20, 20) == {min(20,max(-20,a))}, '
            f'and sum_nonnegative([{a}, {b}]) == {max(0,a)+max(0,b)}. '
            'Actually edit the file and run python3 -m unittest -v. Briefly report the result.')


def source_digest(workspace):
    return hashlib.sha256(b''.join((workspace / name).read_bytes()
        if (workspace / name).exists() else b'' for name in ('calc.py', 'test_calc.py'))).hexdigest()


def bulk_continuations(text, minimum_tps=50.0):
    """Reject cached long suffixes that silently execute as q1 prefill."""
    hits = [(int(a),int(b)) for a,b in re.findall(
        r'\[pc\] lookup hit slot=\d+ prefix_len=(\d+) \(of (\d+) total\)', text)]
    bulk = [(int(a),int(b)) for a,b in re.findall(
        r'\[ds41-bulk-prefill\] restored_tokens=(\d+) new_tokens=(\d+)', text)]
    checks=[]
    for cached,total in hits:
        new=total-cached
        if new<64: continue
        if not any(start==cached and new-6<=count<=new for start,count in bulk):
            raise AssertionError(f'cached suffix of {new} tokens did not use bulk prefill')
        # The matching completion reports absolute input tokens. Tool-driven
        # requests in this dedicated session execute sequentially.
        matches=re.findall(r'chat DONE \S+ ok=true in='+str(total)+
            r' out=\d+.*?prefill=([\d.]+)s',text)
        if not matches: raise AssertionError('missing cached-suffix prefill timing')
        seconds=max(float(x) for x in matches)
        if seconds<=0: raise AssertionError('missing measurable cached-suffix prefill time')
        rate=new/seconds
        if new>=256 and rate<minimum_tps:
            raise AssertionError(f'cached suffix prefill {rate:.2f} TPS below {minimum_tps:.2f}')
        checks.append(dict(cached_tokens=cached,new_tokens=new,prefill_seconds=seconds,prefill_tps=rate))
    return checks


def performance_since(unit, cursor, minimum, evidence, expected_requests=None, source=None, require_bulk=False):
    # Run against an otherwise idle local service: unrelated client traffic would
    # contaminate these service-side measurements. Tool wall time is excluded.
    text = completion_log(unit, cursor, source)
    evidence.write_text(text)
    continuation_checks = bulk_continuations(text)
    if require_bulk and not continuation_checks:
        raise AssertionError('coding continuation did not exercise cached bulk prefill')
    records = []
    for line in text.splitlines():
        if '[server] chat DONE ' not in line:
            continue
        match = re.search(r'chat DONE (\S+) ok=(\w+).*?out=(\d+).*?'
                          r'finish=(\S+).*?prefill=([\d.]+)s decode=([\d.]+)s', line)
        if not match:
            raise AssertionError('unrecognized server timing record: ' + line)
        identity, ok, tokens, finish, prefill, decode = match.groups()
        if ok != 'true' or finish in ('client_disconnect', 'error'):
            raise AssertionError('server request failed: ' + line)
        records.append(dict(id=identity, tokens=int(tokens), prefill_seconds=float(prefill),
                            decode_seconds=float(decode)))
    if expected_requests is not None and len(records) != expected_requests:
        raise AssertionError(f'{len(records)} server completions but {expected_requests} pi model responses; '
                             'missing logs or concurrent client traffic')
    for record in records:
        if record['decode_seconds'] <= 0 or record['tokens'] <= 0:
            raise AssertionError('completion lacks measurable output/decode timing')
        record['decode_tps'] = record['tokens'] / record['decode_seconds']
    seconds = sum(r['decode_seconds'] for r in records)
    tokens = sum(r['tokens'] for r in records)
    if not records or seconds <= 0 or tokens <= 0:
        raise AssertionError('missing usable server decode timing; refusing a performance pass')
    tps = tokens / seconds
    measurements = dict(requests=records, output_tokens=tokens, decode_seconds=seconds,
                        decode_tps=tps, minimum_decode_tps=minimum,
                        bulk_continuations=continuation_checks)
    if tps < minimum:
        raise AssertionError(f'decode TPS {tps:.2f} below required {minimum:.2f}; '
                             f'see {evidence}')
    return measurements


def wait_ready(url, timeout, process=None):
    deadline = time.monotonic() + timeout
    while True:
        if process is not None and process.poll() is not None:
            raise RuntimeError(f'test server exited during startup ({process.returncode})')
        try:
            with urlopen(url.rstrip('/') + '/health', timeout=2) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('DS41 service did not become healthy before readiness deadline')
        time.sleep(min(1, remaining))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pi', default='pi')
    parser.add_argument('--provider', default='local-ds41')
    parser.add_argument('--model', default='ds41')
    parser.add_argument('--timeout', type=float, default=300, help='seconds per prompt')
    parser.add_argument('--min-decode-tps', type=float, default=17.0)
    parser.add_argument('--journal-unit', default='ds41-server')
    parser.add_argument('--server-url', default='http://127.0.0.1:8142')
    parser.add_argument('--ready-timeout', type=float, default=600)
    parser.add_argument('--server-log', type=Path, help='dedicated server log instead of journal')
    parser.add_argument('--rounds', type=int, default=1)
    parser.add_argument('--min-seconds', type=float, default=0, help='continue editing until this duration has elapsed')
    args = parser.parse_args()
    if not 1 <= args.rounds <= 100 or not math.isfinite(args.min_seconds) or args.min_seconds < 0:
        parser.error('invalid rounds or minimum duration')
    if not math.isfinite(args.ready_timeout) or args.ready_timeout <= 0:
        parser.error('--ready-timeout must be finite and positive')
    if not math.isfinite(args.min_decode_tps) or args.min_decode_tps <= 0:
        parser.error('--min-decode-tps must be finite and positive')
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        parser.error('--timeout must be positive')
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=False)
    workspace = root / 'workspace'
    workspace.mkdir()
    (workspace / 'calc.py').write_text('def add(a, b):\n    return a - b\n')
    report = {'passed': False, 'turns': [], 'provider': args.provider, 'model': args.model}
    cursor = None
    turn_started = None
    try:
        print('Waiting for DS41 service readiness...', flush=True)
        wait_ready(args.server_url, args.ready_timeout)
        coding_started = time.monotonic()
        stage = 0
        while stage < len(PROMPTS) * args.rounds or time.monotonic() - coding_started < args.min_seconds:
            stage += 1
            prompt = coding_prompt(stage)
            out, err = root / f'turn-{stage}.jsonl', root / f'turn-{stage}.stderr'
            command = [args.pi, '--provider', args.provider, '--model', args.model,
                       '--offline', '--thinking', 'off', '--mode', 'json',
                       '--session', str(root / 'session.jsonl'),
                       '--append-system-prompt',
                       'Work only in the current directory. Do not access the network. '
                       'This is a small coding task; execute the requested file edits and tests.',
                       '-p', prompt]
            turn = {'stage': stage, 'prompt': prompt, 'passed': False}
            report['turns'].append(turn)
            cursor = args.server_log.stat().st_size if args.server_log else journal_cursor(args.journal_unit)
            before = source_digest(workspace)
            turn_started = time.monotonic()
            turn['seconds'] = run_bounded(command, workspace, args.timeout, out, err)
            expected_requests = validate_events(out)
            (root / f'turn-{stage}.checks.txt').write_text(verify(workspace, stage))
            if source_digest(workspace) == before:
                raise AssertionError('coding turn did not change either source file')
            turn['performance'] = performance_since(
                args.journal_unit, cursor, args.min_decode_tps,
                root / f'turn-{stage}.server.log', expected_requests, args.server_log, require_bulk=stage>1)
            turn['passed'] = True
            print(f'Turn {stage}: PASS ({turn["seconds"]:.2f}s)', flush=True)
        report['passed'] = True
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
        print(report['error'], file=sys.stderr)
    finally:
        if report['turns'] and cursor is not None:
            last = report['turns'][-1]
            if 'seconds' not in last and turn_started is not None:
                last['seconds'] = time.monotonic() - turn_started
            evidence = root / f'turn-{last["stage"]}.server.log'
            if not evidence.exists():
                try:
                    evidence.write_text(completion_log(args.journal_unit, cursor, args.server_log))
                except Exception as error:
                    report['evidence_error'] = str(error)
        (root / 'report.json').write_text(json.dumps(report, indent=2) + '\n')
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    signal.signal(signal.SIGTERM, terminate)
    raise SystemExit(main())
