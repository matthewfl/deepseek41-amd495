#!/usr/bin/env python3
"""Replay recorded short calibration prompts; explicit HTTP opt-in, <=600s."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--identity', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--base', default='http://127.0.0.1:8144')
    p.add_argument('--model', default='luce')
    p.add_argument('--limit', type=int, default=40)
    p.add_argument('--skip', type=int, default=0,
                   help='Skip recorded requests before selecting a fresh continuation workload')
    p.add_argument('--max-tokens', type=int, default=96,
                   help='Output-token cap per request; smaller runs can collect calibration sooner')
    p.add_argument('--seconds', type=int, default=480)
    p.add_argument('--idle-seconds', type=int, default=45)
    p.add_argument('--idle-every', type=int, default=0,
                   help='Optional quiet phase after this many requests')
    p.add_argument('--phase-idle-seconds', type=int, default=0)
    p.add_argument('--run-http', action='store_true')
    a = p.parse_args()
    if not 1 <= a.limit <= 40 or not 1 <= a.seconds <= 600 or not 0 <= a.idle_seconds <= 120:
        p.error('limit1..40, deadline1..600, idle0..120 required')
    if not 0 <= a.skip <= 40 or not 1 <= a.max_tokens <= 96:
        p.error('skip0..40 and max-tokens1..96 required')
    if not 0 <= a.idle_every <= 40 or not 0 <= a.phase_idle_seconds <= 30 or bool(a.idle_every) != bool(a.phase_idle_seconds):
        p.error('idle-every1..40 and phase-idle-seconds1..30 must be supplied together')
    if a.output.exists():
        p.error('output must be new')
    source = a.source.read_bytes()
    prompts = []
    skipped = 0
    for row in map(json.loads, source.decode().splitlines()):
        if row.get('kind') != 'request':
            continue
        if skipped < a.skip:
            skipped += 1
            continue
        if 'prompt' in row:
            prompt = row['prompt']
        else:
            messages = row.get('request', {}).get('messages', [])
            if len(messages) != 1 or messages[0].get('role') != 'user':
                p.error('replay requires exactly one recorded user message')
            prompt = messages[0].get('content')
        prompts.append(prompt)
        if len(prompts) == a.limit:
            break
    if not prompts or any(not isinstance(x, str) or not 1 <= len(x) <= 4096 for x in prompts):
        p.error('bounded recorded prompts required')
    identity = json.loads(a.identity.read_text())
    if not a.run_http:
        print(json.dumps({'scope': 'PLAN ONLY; no network/model/GPU', 'requests': len(prompts),
                          'max_tokens': a.max_tokens, 'skip': a.skip, 'seconds': a.seconds, 'idle_seconds': a.idle_seconds,
                          'idle_every': a.idle_every, 'phase_idle_seconds': a.phase_idle_seconds}))
        return
    if a.base != 'http://127.0.0.1:8144':
        p.error('owned local qualification endpoint required')
    proc = Path('/proc') / str(identity['pid'])
    expected = identity['executable'], identity['start_ticks']
    deadline = time.monotonic() + a.seconds

    def verify():
        current = os.readlink(proc / 'exe'), (proc / 'stat').read_text().rsplit(')', 1)[1].split()[19]
        if current != expected:
            raise RuntimeError('owned server identity changed')

    def request(path, body=None):
        verify()
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise TimeoutError('campaign deadline')
        req = urllib.request.Request(a.base + path, headers={'Content-Type': 'application/json'},
            data=None if body is None else json.dumps(body).encode())
        with urllib.request.urlopen(req, timeout=min(60 if body else 3, remaining)) as response:
            raw = response.read((4 << 20) + 1)
            if len(raw) > 4 << 20:
                raise RuntimeError('response exceeds bounded record size')
            return json.loads(raw)

    with a.output.open('x') as out:
        def record(value):
            value['wall_time'] = time.time()
            out.write(json.dumps(value, allow_nan=False) + '\n')
            out.flush()

        record({'kind': 'initial', 'identity': identity, 'source_sha256': hashlib.sha256(source).hexdigest(),
                'checker_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                'workload': {'limit': a.limit, 'skip': a.skip, 'seconds': a.seconds, 'max_tokens': a.max_tokens,
                             'final_idle_seconds': a.idle_seconds, 'idle_every': a.idle_every,
                             'phase_idle_seconds': a.phase_idle_seconds},
                'scope': 'Actual activation workload and idle observation; no practical quality score or64K claim',
                'metrics': request('/metrics')})
        completed = 0
        def observe_idle(seconds, phase, reserve=0):
            quiet_end = min(deadline - max(.1, reserve), time.monotonic() + seconds)
            last = None
            while time.monotonic() < quiet_end:
                metrics = request('/metrics')
                key = metrics.get('backend', {})
                if key != last:
                    record({'kind': 'idle', 'phase': phase, 'after_requests': completed, 'metrics': metrics})
                    last = key
                time.sleep(min(1, max(0, quiet_end - time.monotonic())))
        try:
            for index, prompt in enumerate(prompts):
                # Leave a measured idle interval inside the same overall cap.
                if deadline - time.monotonic() <= a.idle_seconds + 2:
                    break
                body = {'model': a.model, 'messages': [{'role': 'user', 'content': prompt}],
                        'temperature': 0, 'max_tokens': a.max_tokens, 'stream': False,
                        'chat_template_kwargs': {'enable_thinking': False}}
                started = time.monotonic()
                response = request('/v1/chat/completions', body)
                usage = response.get('usage', {})
                count = usage.get('completion_tokens', 0)
                ms = usage.get('timings', {}).get('decode_ms', 0)
                record({'kind': 'request', 'index': index, 'request': body, 'response': response,
                        'elapsed': time.monotonic() - started,
                        'strict_decode_tps': (count - 1) * 1000 / ms
                            if count > 1 and ms > 0 and usage.get('spec_decode_ran') is False else None,
                        'metrics': request('/metrics')})
                completed += 1
                if a.idle_every and completed % a.idle_every == 0 and completed < len(prompts):
                    observe_idle(a.phase_idle_seconds, 'between_requests', a.idle_seconds + 2)
            observe_idle(a.idle_seconds, 'final')
            record({'kind': 'terminal', 'status': 'COMPLETED' if completed == len(prompts) else 'DEADLINE_LIMITED',
                    'completed_requests': completed, 'requested_requests': len(prompts),
                    'metrics': request('/metrics')})
        except Exception as error:
            record({'kind': 'terminal', 'status': 'FAILED', 'completed_requests': completed,
                    'error': repr(error)})
            raise
    print(json.dumps({'output': str(a.output), 'completed_requests': completed}))


if __name__ == '__main__':
    main()
