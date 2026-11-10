#!/usr/bin/env python3
"""Real HTTP concurrent images, malformed-input recovery and streaming latency."""
import argparse, base64, sys, json, time, urllib.request, urllib.error, concurrent.futures
from pathlib import Path
from qualify_vision import image_url, request
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--url', default='http://127.0.0.1:8142')
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--jpeg-fixture', type=Path)
args = parser.parse_args()
base = args.url
out = args.output
out.parent.mkdir(parents=True, exist_ok=True)
results = {}

def save():
    out.write_text(json.dumps(results, indent=2) + '\n')

def ask(color):
    t = time.monotonic()
    r = request(base, '/v1/chat/completions', {'model': 'ds41', 'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'What color is the large circle? Reply with just its color.'}, {'type': 'image_url', 'image_url': {'url': image_url(color)}}]}], 'temperature': 0, 'max_tokens': 16, 'reasoning_effort': 'none'})
    return dict(color=color, reply=r, seconds=time.monotonic() - t, passed=color in (r['choices'][0]['message'].get('content') or '').lower())
with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
    results['concurrent'] = list(pool.map(ask, ['red', 'green']))
    save()
    print('concurrent', results['concurrent'], flush=True)
try:
    request(base, '/v1/chat/completions', {'model': 'ds41', 'messages': [{'role': 'user', 'content': [{'type': 'image_url', 'image_url': {'url': 'data:image/png;base64,bm90LWEtcG5n'}}]}], 'max_tokens': 8})
    results['invalid_image'] = {'passed': False}
except urllib.error.HTTPError as e:
    results['invalid_image'] = {'passed': 400 <= e.code < 500, 'status': e.code, 'body': e.read().decode()}
save()
results['after_invalid'] = ask('blue')
save()
if args.jpeg_fixture:
    jpeg_url = 'data:image/jpeg;base64,' + base64.b64encode(args.jpeg_fixture.read_bytes()).decode()
    start = time.monotonic()
    reply = request(base, '/v1/chat/completions', {
        'model': 'ds41', 'messages': [{'role': 'user', 'content': [
            {'type': 'text', 'text': 'What color is the large circle? Reply with just its color.'},
            {'type': 'image_url', 'image_url': {'url': jpeg_url}},
        ]}], 'temperature': 0, 'max_tokens': 16, 'reasoning_effort': 'none'})
    results['jpeg'] = {'reply': reply, 'seconds': time.monotonic() - start,
                       'passed': 'red' in (reply['choices'][0]['message'].get('content') or '').lower()}
    save()
start = time.monotonic()
reply = request(base, '/v1/chat/completions', {
    'model': 'ds41', 'messages': [
        {'role': 'user', 'content': [
            {'type': 'text', 'text': 'What color is this shape?'},
            {'type': 'image_url', 'image_url': {'url': image_url('blue')}},
        ]},
        {'role': 'assistant', 'content': 'Blue.'},
        {'role': 'user', 'content': 'What is the shape in that image? Reply with one word.'},
    ], 'temperature': 0, 'max_tokens': 16, 'reasoning_effort': 'none'})
results['conversation'] = {'reply': reply, 'seconds': time.monotonic() - start,
                           'passed': 'circle' in (reply['choices'][0]['message'].get('content') or '').lower()}
save()
payload = {'model': 'ds41', 'messages': [{'role': 'user', 'content': [{'type': 'text', 'text': 'Describe the image in three complete sentences. Mention the shape, its color, the background and its position.'}, {'type': 'image_url', 'image_url': {'url': image_url('red')}}]}], 'temperature': 0, 'max_tokens': 64, 'reasoning_effort': 'none', 'stream': True, 'stream_options': {'include_usage': True}}
t = time.monotonic()
chunks = []
first = None
usage = None
with urllib.request.urlopen(urllib.request.Request(base + '/v1/chat/completions', data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'}), timeout=180) as r:
    for line in r:
        if not line.startswith(b'data:'):
            continue
        data = line[5:].strip()
        if data == b'[DONE]':
            break
        item = json.loads(data)
        if item.get('usage'):
            usage = item['usage']
        for c in item.get('choices', []):
            text = c.get('delta', {}).get('content') or ''
            if text:
                now = time.monotonic()
                if first is None:
                    first = now
                chunks.append({'at_seconds': now - t, 'text': text})
elapsed = time.monotonic() - t
results['stream'] = {'seconds': elapsed, 'ttft_seconds': first - t if first else None, 'chunks': chunks, 'usage': usage, 'answer': ''.join((x['text'] for x in chunks))}
results['metrics'] = request(base, '/metrics')
results['passed'] = all((x['passed'] for x in results['concurrent'])) and results['invalid_image']['passed'] and results['after_invalid']['passed'] and bool(chunks)
results['passed'] = results['passed'] and results['conversation']['passed'] and results.get('jpeg', {'passed': True})['passed']
save()
print('stream', results['stream'], flush=True)
raise SystemExit(0 if results['passed'] else 1)
