#!/usr/bin/env python3
"""Opt-in native regression for admission and cached continuation above 128k.

Run against an idle server. This intentionally performs one long prefill; the
CPU workspace-history-admission test covers constrained capacity separately.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import time
from urllib.request import urlopen
from benchmark import deadline, fit_prompt, post, read_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8142')
    parser.add_argument('--context-tokens', type=int, default=133738)
    parser.add_argument('--deadline', type=float, default=1800)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.context_tokens <= 131072 or args.deadline <= 0:
        parser.error('use a new output file, context above 131072, and positive deadline')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = {'started_utc': datetime.now(timezone.utc).isoformat(),
              'passed': False, 'results': []}
    try:
        with deadline(args.deadline):
            with urlopen(args.url+'/metrics', timeout=10) as wire:
                before = json.load(wire)
            if before['server']['active_requests']:
                raise RuntimeError('qualification requires an idle server')
            content, _ = fit_prompt(args.url, args.context_tokens,
                'Boundary regression. Read these engineering notes and answer briefly.\n' +
                '\n'.join(f'Note {i}: preserve ownership, bound resource use and validate results.'
                          for i in range(256)), min(args.deadline, 120))
            messages = [{'role': 'user', 'content': content}]
            for continuation in (False, True):
                body = {'model': 'ds41', 'messages': messages, 'temperature': 0,
                        'reasoning_effort': 'none', 'max_tokens': 4, 'stream': True,
                        'stream_options': {'include_usage': True}}
                started = time.monotonic()
                with post(args.url+'/v1/chat/completions', body, args.deadline) as wire:
                    measured = read_stream(wire, started)
                usage = measured['usage']
                if usage['prompt_tokens'] <= 131072 or not usage['completion_tokens']:
                    raise AssertionError('missing generation above the history boundary')
                if continuation and usage.get('timings', {}).get('cached_prefix_tokens', 0) < 131072:
                    raise AssertionError('long continuation did not reuse its cached prefix')
                text = measured.pop('generated_text')
                report['results'].append(measured)
                messages += [{'role': 'assistant', 'content': text},
                             {'role': 'user', 'content': 'Continue briefly.'}]
            with urlopen(args.url+'/metrics', timeout=10) as wire:
                after = json.load(wire)
            report['memory_after'] = after['backend']['memory']
            if report['memory_after']['process_swap_bytes']:
                raise AssertionError('server memory was swapped')
            report['passed'] = True
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
