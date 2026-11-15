#!/usr/bin/env python3
"""Small real-serving gate before the full Pi workload (no synthetic routing).

Reports whole-run and final-window selection-weighted FP4 coverage separately.
The final window is explicitly a post-warmup gate, not the whole-run result.
"""
import argparse
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

PROMPTS = [
    'Write a Python function that merges overlapping integer intervals. Include edge cases and tests.',
    'Write a Python LRU cache using an ordered dictionary. Explain eviction and include tests.',
    'Write a Python function that topologically sorts a directed graph and detects cycles. Include tests.',
    'Write a Python function that parses a CSV string with quoted fields using the standard library. Include tests.',
]


def get(url, path):
    with urlopen(url.rstrip('/') + path, timeout=20) as response:
        return json.load(response)


def observation(metrics, usage):
    backend = metrics['backend']
    if not backend.get('owner_snapshot_valid'):
        raise RuntimeError('no valid owner snapshot')
    if (usage.get('scope') != 'committed_journal_snapshot' or
            usage.get('native_counter') != 'exact_committed_native_fp4'):
        raise RuntimeError('unexpected routing counter scope')
    route = dict(total=sum(entry['total'] for entry in usage['entries']),
                 native=sum(entry['native'] for entry in usage['entries']))
    baseline = backend['baseline']
    return dict(total=route['total'], native=route['native'],
                missing=baseline['missing_groups'], waits=baseline['demand_wait_count'],
                reclaimed=baseline['replacement_reclaimed_bytes'],
                covered=baseline['covered_groups'])


def fraction(a, b):
    total, native = b['total']-a['total'], b['native']-a['native']
    if total < 0 or native < 0 or native > total:
        raise RuntimeError('routing counters reset or are inconsistent')
    return dict(selections=total, native=native,
                native_percent=100*native/total if total else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8142')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--requests', type=int, default=32)
    parser.add_argument('--minutes', type=float, default=15)
    parser.add_argument('--tokens', type=int, default=512)
    parser.add_argument('--window', type=int, default=4)
    parser.add_argument('--target', type=float, default=50)
    args = parser.parse_args()
    if args.requests < args.window+1 or args.window < 1 or args.minutes <= 0:
        parser.error('need a positive duration/window and at least window+1 requests')
    started = time.monotonic()
    initial = observation(get(args.url, '/metrics'), get(args.url, '/admin/experts/usage'))
    samples = [initial]
    report = dict(initial=initial, requests=[], gate_passed=False,
                  gate_scope='final request window after at least one earlier warmup request')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    for index in range(args.requests):
        if time.monotonic()-started >= args.minutes*60:
            break
        payload = dict(model='ds41', messages=[dict(role='user', content=PROMPTS[index % len(PROMPTS)])],
                       temperature=0, max_tokens=args.tokens, stream=True)
        request = Request(args.url.rstrip('/')+'/v1/chat/completions',
                          data=json.dumps(payload).encode(), headers={'Content-Type': 'application/json'})
        begin, first = time.monotonic(), None
        content = []
        with urlopen(request, timeout=120) as response:
            for line in response:
                if not line.startswith(b'data: '):
                    continue
                data = line[6:].strip()
                if data == b'[DONE]':
                    break
                event = json.loads(data)
                if 'error' in event:
                    raise RuntimeError(event['error'])
                for choice in event.get('choices', []):
                    delta = choice.get('delta', {})
                    text = delta.get('content') or delta.get('reasoning_content') or ''
                    if text:
                        if first is None:
                            first = time.monotonic()
                        content.append(text)
        current_metrics = get(args.url, '/metrics')
        current = observation(current_metrics, get(args.url, '/admin/experts/usage'))
        samples.append(current)
        if current['missing'] or current['waits'] != initial['waits']:
            raise RuntimeError('normal serving lost resident coverage or waited for expert disk I/O')
        if not content:
            raise RuntimeError('request produced no visible content or reasoning')
        row = dict(index=index, seconds=time.monotonic()-begin,
                   ttft_seconds=first-begin if first else None, text=''.join(content),
                   observations=current, routes=fraction(samples[-2], current),
                   server_perf=(current_metrics.get('server', {}).get('perf_history') or [None])[-1])
        report['requests'].append(row)
        report['whole_run'] = fraction(initial, current)
        if len(report['requests']) > args.window:
            report['final_window'] = fraction(samples[-args.window-1], current)
            report['gate_passed'] = bool(
                report['final_window']['native_percent'] is not None and
                report['final_window']['native_percent'] > args.target and
                current['reclaimed'] > initial['reclaimed'] and current['covered'] > initial['covered'])
        report['elapsed_seconds'] = time.monotonic()-started
        args.output.write_text(json.dumps(report, indent=2)+'\n')
        print(json.dumps(dict(index=index, routes=row['routes'],
                              whole_run=report['whole_run'],
                              final_window=report.get('final_window'),
                              reclaimed_bytes=current['reclaimed']-initial['reclaimed'],
                              gate_passed=report['gate_passed'])), flush=True)
        if report['gate_passed']:
            return
    raise SystemExit('Small serving gate not met; inspect saved evidence before Pi.')


if __name__ == '__main__':
    main()
