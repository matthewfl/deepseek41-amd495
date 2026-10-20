#!/usr/bin/env python3
"""Bounded local SSE overlap check; events are not necessarily individual tokens."""
import argparse
import hashlib
import json
from pathlib import Path
import threading
import time
import urllib.parse
import urllib.request


def assess(rows, minimum_events, maximum_gap):
    errors = []
    if any(row.get('error') for row in rows):
        errors.append('request error')
    if any(not row.get('done') for row in rows):
        errors.append('missing SSE DONE')
    if any(len(row['events']) < minimum_events for row in rows):
        errors.append('insufficient nonempty content events')
    endings = [row['ended'] for row in rows if row.get('ended') is not None]
    first_end = min(endings) if endings else 0
    overlap = [sum(t < first_end for t in row['events']) for row in rows]
    if len(rows) > 1 and any(n < minimum_events for n in overlap):
        errors.append('streams did not all progress before first completion')
    gaps = [max((b - a for a, b in zip(row['events'], row['events'][1:])), default=0)
            for row in rows]
    if any(gap > maximum_gap for gap in gaps):
        errors.append('inter-event stall exceeds configured limit')
    return {'passed': not errors, 'errors': errors,
            'content_events_before_first_completion': overlap,
            'max_inter_event_seconds': gaps,
            'scope': 'SSE content-event overlap and bounded gaps; not token TPS or scheduler fairness proof'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base', default='http://127.0.0.1:8144')
    parser.add_argument('--model', default='luce')
    parser.add_argument('--streams', type=int, choices=[1, 2, 4], required=True)
    parser.add_argument('--seconds', type=int, default=180)
    parser.add_argument('--max-tokens', type=int, default=96)
    parser.add_argument('--minimum-events', type=int, default=8)
    parser.add_argument('--maximum-gap', type=float, default=10)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--run-http', action='store_true')
    args = parser.parse_args()
    endpoint = urllib.parse.urlsplit(args.base)
    if endpoint.scheme != 'http' or endpoint.hostname not in ('127.0.0.1', 'localhost') or endpoint.path not in ('', '/'):
        parser.error('local HTTP origin required')
    if not 1 <= args.seconds <= 600 or not 1 <= args.max_tokens <= 512:
        parser.error('deadline1..600 and max-tokens1..512 required')
    if not 1 <= args.minimum_events <= args.max_tokens or not 0 < args.maximum_gap <= args.seconds:
        parser.error('bounded event count/gap required')
    if args.output.exists():
        parser.error('output must be new')
    if not args.run_http:
        print(json.dumps({'scope': 'PLAN ONLY', 'streams': args.streams, 'seconds': args.seconds}))
        return
    start = time.monotonic()
    deadline = start + args.seconds
    barrier = threading.Barrier(args.streams)
    rows = [dict(index=i, events=[], chunks=[], done=False, ended=None) for i in range(args.streams)]

    def stream(row):
        try:
            barrier.wait(timeout=min(10, args.seconds))
            body = dict(model=args.model, stream=True, temperature=0, max_tokens=args.max_tokens,
                        messages=[dict(role='user', content=f'Request {row["index"]}: Write a detailed explanation of how a hash table resolves collisions. Keep explaining until the output limit.')],
                        chat_template_kwargs={'enable_thinking': False})
            row['request'] = body
            request = urllib.request.Request(args.base.rstrip('/') + '/v1/chat/completions',
                data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
            with urllib.request.urlopen(request, timeout=max(.1, deadline-time.monotonic())) as response:
                row['content_type'] = response.headers.get('Content-Type', '')
                if 'text/event-stream' not in row['content_type']:
                    raise ValueError('response is not SSE')
                size = 0
                while True:
                    if time.monotonic() >= deadline:
                        raise TimeoutError('overall stream deadline')
                    response.fp.raw._sock.settimeout(max(.001, deadline-time.monotonic()))
                    line = response.readline(65537)
                    size += len(line)
                    if len(line) > 65536 or size > 4 << 20:
                        raise ValueError('bounded SSE response exceeded')
                    if not line:
                        break
                    if not line.startswith(b'data:'):
                        continue
                    data = line[5:].strip()
                    if data == b'[DONE]':
                        row['done'] = True
                        break
                    chunk = json.loads(data)
                    row['chunks'].append(chunk)
                    choices = chunk.get('choices', [])
                    if any(choice.get('delta', {}).get('content') for choice in choices):
                        row['events'].append(time.monotonic()-start)
        except Exception as error:
            row['error'] = repr(error)
        finally:
            row['ended'] = time.monotonic()-start

    threads = [threading.Thread(target=stream, args=(row,), daemon=True) for row in rows]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(max(0, deadline-time.monotonic()))
    # A blocked reader is bounded by its socket timeout. Avoid concurrent file
    # mutation by refusing to write a completed record while any reader lives.
    for thread in threads:
        thread.join(1)
    if any(thread.is_alive() for thread in threads):
        raise TimeoutError('reader did not retire by deadline; no completion record written')
    result = dict(checker_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  base=args.base, streams=rows,
                  assessment=assess(rows, args.minimum_events, args.maximum_gap))
    with args.output.open('x') as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write('\n')
    if not result['assessment']['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
