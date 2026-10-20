"""Observe a real owner-idle baseline and optionally queue a foreground request."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.error
import urllib.request

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--pid', type=int, required=True)
p.add_argument('--exe', type=Path, required=True)
p.add_argument('--base', default='http://127.0.0.1:8144')
p.add_argument('--results', type=Path, required=True)
p.add_argument('--teacher', type=Path, default=Path('cache/quality/native-sequences-20261020'))
p.add_argument('--output', type=Path, required=True)
p.add_argument('--seconds', type=int, default=540)
p.add_argument('--interrupt', action='store_true')
a = p.parse_args()
if a.pid <= 1 or not 1 <= a.seconds <= 600 or a.output.exists():
    p.error('owned PID, deadline1..600 and new output required')
expected = str(a.exe.resolve(strict=True))
teacher_bytes = (a.teacher / 'manifest.json').read_bytes()
teacher = json.loads(teacher_bytes)
teacher_hash = hashlib.sha256(teacher_bytes).hexdigest()
deadline = time.monotonic() + a.seconds
record = {'status': 'RUNNING', 'events': [], 'scope':
          'Durable fixed-sentinel idle baseline; optional request during observed '
          'idle activity. Does not certify client KV integrity or candidate rollback.'}


def identity():
    return (os.readlink(f'/proc/{a.pid}/exe'),
            Path(f'/proc/{a.pid}/stat').read_text().rsplit(')', 1)[1].split()[19])


def request(path, body=None):
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError('quality observation deadline')
    req = urllib.request.Request(a.base + path, headers={'Content-Type': 'application/json'},
                                 data=None if body is None else json.dumps(body).encode())
    with urllib.request.urlopen(req, timeout=min(120 if body else 3, remaining)) as r:
        return json.load(r)


def persist():
    temporary = a.output.with_suffix('.pending')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    temporary.replace(a.output)


try:
    original = identity()
    if original[0] != expected:
        raise ValueError('PID does not match preserved executable')
    record.update(pid=a.pid, executable=expected, start_ticks=original[1])
    persist()
    while time.monotonic() < deadline:
        try:
            if identity() != original:
                raise RuntimeError('owned server identity changed')
        except FileNotFoundError:
            raise RuntimeError('owned server terminated before baseline completion')
        try:
            metrics = request('/metrics')
        except (urllib.error.URLError, TimeoutError):
            time.sleep(.1)
            continue
        backend = metrics.get('backend', {})
        quality = backend.get('sequence_quality', {})
        outcome = backend.get('expert_quality', {}).get('outcome')
        event = dict(sequence_quality=quality, outcome=outcome)
        if not record['events'] or event != record['events'][-1]:
            record['events'].append(event)
            print(json.dumps(event), flush=True)
        record['last_metrics'] = metrics
        if outcome == 'sequence_monitor_disabled':
            raise RuntimeError('sequence monitor failed closed')
        if a.interrupt and 'response' not in record:
            if quality.get('reference_baseline_ready'):
                raise RuntimeError('missed idle-active window; interruption not tested')
            if backend.get('maintenance', {}).get('foreground') == 1:
                record['before_request_metrics'] = metrics
                model = request('/v1/models')['data'][0]['id']
                body = dict(model=model, messages=[dict(role='user', content=
                    'What is the capital of France? Answer in one short sentence.')],
                    max_tokens=16, temperature=0, stream=False)
                start = time.monotonic()
                record['response'] = request('/v1/chat/completions', body)
                record['request_wall_seconds'] = time.monotonic() - start
                if not record['response']['choices'] or record['response']['usage']['completion_tokens'] <= 0:
                    raise ValueError('foreground request produced no tokens')
                persist()
        if quality.get('reference_baseline_ready'):
            files = list(a.results.glob('sequence-epoch-0-*.json'))
            if len(files) != 1:
                raise ValueError('gate opened without exactly one durable baseline')
            result = json.loads(files[0].read_text())
            if (result.get('complete') is not True or len(result['rows']) != len(teacher['positions']) or
                    result.get('teacher_manifest_sha256') != teacher_hash or
                    result.get('official_source_identity') != teacher['source_identity'] or
                    result.get('quality_approved') is not False):
                raise ValueError('baseline completeness/provenance mismatch')
            record.update(status='PASS_DURABLE_IDLE_BASELINE', result_file=str(files[0]), result=result)
            break
        time.sleep(.05 if a.interrupt and 'response' not in record else .2)
    else:
        raise TimeoutError('durable idle baseline deadline')
except Exception as error:
    record.update(status='FAILED', error=repr(error))
    raise
finally:
    persist()
