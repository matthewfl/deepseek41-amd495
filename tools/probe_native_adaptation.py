#!/usr/bin/env python3
"""Bounded live sampling workload; does not imply quality or throughput acceptance."""
import argparse
import json
from pathlib import Path
import time
import urllib.request

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--base', default='http://127.0.0.1:8143')
p.add_argument('--output', type=Path, required=True)
p.add_argument('--requests', type=int, default=24)
p.add_argument('--tokens', type=int, default=128)
p.add_argument('--start-index', type=int, default=0)
p.add_argument('--idle-every', type=int, default=8)
p.add_argument('--idle-seconds', type=float, default=3)
a = p.parse_args()
if not 1 <= a.requests <= 48 or not 32 <= a.tokens <= 256:
    p.error('bounded requests1..48 and tokens32..256 required')
if not 0 <= a.idle_every <= 48 or not 2 <= a.idle_seconds <= 30:
    p.error('idle-every0..48 and idle-seconds2..30 required')

def get(path):
    with urllib.request.urlopen(a.base + path, timeout=10) as r:
        return json.load(r)

with a.output.open('x') as f:
    def record(value):
        f.write(json.dumps(value) + '\n')
        f.flush()
    record(dict(kind='initial', ready=get('/ready'), metrics=get('/metrics'), time=time.time()))
    for i in range(a.requests):
        case_index = a.start_index + i
        task = (
            f'Write a Python function that returns the first {17+case_index} prime numbers. '
            f'Explain how trial division works using {101+2*case_index} as an example. '
            'Include the implementation, several tests, and a discussion of runtime. '
            'Use separate paragraphs and explain each step carefully.'
        )
        body = dict(model='ds41-adaptive', messages=[dict(role='user', content=task)],
                    max_tokens=a.tokens, temperature=0, stream=False)
        start = time.monotonic()
        req = urllib.request.Request(a.base+'/v1/chat/completions',
            data=json.dumps(body).encode(), headers={'Content-Type':'application/json'})
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                result = json.load(r)
            record(dict(kind='request', index=i, prompt=task, elapsed=time.monotonic()-start,
                        response=result, time=time.time()))
            print(f'request {i+1}/{a.requests}: {time.monotonic()-start:.2f}s', flush=True)
            if a.idle_every and (i+1) % a.idle_every == 0:
                time.sleep(a.idle_seconds)
                record(dict(kind='intermediate_idle', index=i, metrics=get('/metrics'), time=time.time()))
        except Exception as error:
            record(dict(kind='error', index=i, error=str(error), elapsed=time.monotonic()-start))
            raise
    # A bounded idle observation permits an actual worker pass. It does not
    # declare success if candidates are missing, rejected or still evaluating.
    for i in range(15):
        time.sleep(2)
        record(dict(kind='idle', index=i, metrics=get('/metrics'), time=time.time()))
    record(dict(kind='terminal', scope='live workload only; inspect worker verdicts and source-bound sidecars'))
