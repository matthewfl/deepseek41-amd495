"""Exercise actual native MTP HTTP requests; does not certify model quality or speed."""
import argparse
import json
import math
from pathlib import Path
import time
import urllib.error
import urllib.request

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--base', default='http://127.0.0.1:8143')
p.add_argument('--output', type=Path, required=True)
p.add_argument('--ready-seconds', type=int, default=420)
p.add_argument('--model', help='Defaults to the sole advertised model ID')
a = p.parse_args()
if a.output.exists() or not 1 <= a.ready_seconds <= 600:
    p.error('new output path and readiness timeout 1..600 required')


def request(path, body=None, timeout=5):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(a.base + path, data=data,
                                 headers={'Content-Type': 'application/json'})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.load(response)


record = {'status': 'RUNNING', 'scope': 'Short native MTP functionality only; '
          'no output-quality, long-context, sampling or throughput qualification',
          'base': a.base, 'requests': []}


def persist():
    temporary = a.output.with_suffix('.pending')
    temporary.write_text(json.dumps(record, indent=2, allow_nan=False) + '\n')
    temporary.replace(a.output)


persist()
try:
    deadline = time.monotonic() + a.ready_seconds
    while True:
        try:
            record['ready'] = request('/ready')
            break
        except (urllib.error.URLError, TimeoutError):
            if time.monotonic() >= deadline:
                raise TimeoutError('native MTP server readiness deadline')
            time.sleep(1)
    record['metrics_before'] = request('/metrics')
    models = request('/v1/models')
    record['models'] = models
    if not a.model and len(models['data']) != 1:
        raise ValueError('specify --model when several models are advertised')
    model = a.model or models['data'][0]['id']
    for prompt, count in [('The capital of France is', 16),
                          ('Write a Python function that adds two integers.', 32)]:
        body = dict(model=model, messages=[dict(role='user', content=prompt)], max_tokens=count,
                    temperature=0, stream=False)
        start = time.monotonic()
        response = request('/v1/chat/completions', body, timeout=120)
        row = dict(request=body, response=response,
                   wall_seconds=time.monotonic() - start)
        record['requests'].append(row)
        persist()  # Preserve the failing response too.
        usage = response['usage']
        if usage.get('spec_decode_ran') is not True:
            raise ValueError('request silently fell back instead of running MTP')
        acceptance = usage.get('accept_rate')
        if not isinstance(acceptance, (float, int)) or not math.isfinite(acceptance) or not 0 <= acceptance <= 1:
            raise ValueError('invalid speculative acceptance accounting')
        if not 0 < usage['completion_tokens'] <= count or not response['choices']:
            raise ValueError('missing or out-of-budget generated tokens')
        record['metrics_after'] = request('/metrics')
        record['ready_after'] = request('/ready')
        persist()
    record['status'] = 'PASS_SHORT_MTP_FUNCTIONALITY'
except Exception as error:
    record.update(status='FAILED', error=repr(error))
    raise
finally:
    persist()
