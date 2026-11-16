#!/usr/bin/env python3
"""Measure fresh prefill throughput and a conservative FP4 share together.

Use an otherwise idle server. Only two output tokens are requested; their
maximum expert contribution is subtracted from the native numerator. This
avoids claiming a prefill precision result from prior history or decode.
"""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import time
import uuid
from urllib.request import urlopen
from record_expert_precision import UsageRecorder


def assess(benchmark, total, native, layers=40, selected=6):
    if total <= 0 or not 0 <= native <= total:
        raise ValueError('invalid or empty exact expert counter interval')
    if benchmark.get('error') or not benchmark.get('performance_sample_complete'):
        raise ValueError('incomplete benchmark')
    if benchmark.get('spec_decode_ran'):
        raise ValueError('speculation invalidates this decode-bound accounting')
    if benchmark.get('cached_prefix_tokens', 0):
        raise ValueError('fresh-prefill qualification unexpectedly reused a prefix')
    outputs = benchmark['committed_output_tokens']
    if outputs != 2:
        raise ValueError('qualification requires exactly two committed output tokens')
    maximum_decode_selections = outputs * layers * selected
    lower = max(0, native-maximum_decode_selections)/total
    rate = benchmark['prefill_tokens_per_s']
    return dict(prefill_tokens_per_second=rate, observed_expert_selections=total,
                native_fp4_selections=native,
                maximum_decode_selections=maximum_decode_selections,
                prefill_fp4_fraction_lower_bound=lower,
                throughput_pass=rate > 500, precision_pass=lower > .5,
                passed=rate > 500 and lower > .5)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8142')
    parser.add_argument('--context-tokens', type=int, required=True)
    parser.add_argument('--model', default='ds41', choices=('ds41','ds41-fast-2bit','ds41-fast-1bit'))
    parser.add_argument('--prompt-file', type=Path)
    parser.add_argument('--deadline', type=float, default=600)
    parser.add_argument('--output', type=Path, required=True, help='new evidence directory')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    def save(name, value):
        (args.output/name).write_text(json.dumps(value, indent=2)+'\n')
    def get(endpoint):
        with urlopen(args.url.rstrip('/')+endpoint, timeout=30) as response:
            return json.load(response)
    initial = get('/metrics')
    if initial['server']['active_requests'] or initial['server'].get('pending_jobs', 0):
        raise RuntimeError('qualification requires an idle server')
    if initial.get('pending_jobs', 0):
        raise RuntimeError('qualification requires no queued requests')
    save('initial-metrics.json', initial)
    usage = get('/admin/experts/usage');save('initial-usage.json', usage)
    recorder = UsageRecorder();recorder.observe(usage)
    nonce = 'Fresh benchmark '+str(uuid.uuid4())+'\n'
    corpus = args.prompt_file.read_text() if args.prompt_file else (
        'This is a systems engineering notebook. Memory ownership, asynchronous disk reads, '
        'attention state, numerical precision and request scheduling interact during inference. '
        'Compare the tradeoffs carefully and describe practical ways to measure them.\n')
    # Keep the nonce at the start even when the benchmark repeats the corpus.
    prompt = args.output/'prompt.txt';prompt.write_text(nonce+corpus)
    command = [sys.executable, str(Path(__file__).with_name('benchmark.py')),
               '--url', args.url, '--model', args.model, '--context-tokens', str(args.context_tokens),
               '--output-tokens', '2', '--deadline', str(args.deadline),
               '--prompt-file', str(prompt), '--output', str(args.output/'benchmark.json')]
    started=time.time();save('command.json', dict(command=command,start=started))
    with (args.output/'benchmark.log').open('w') as log:
        child=subprocess.run(command, stdout=log, stderr=subprocess.STDOUT)
    if child.returncode:
        raise RuntimeError(f"benchmark client failed with exit {child.returncode}; see {args.output/'benchmark.log'}")
    # Journals are consumed asynchronously. Wait for an idle, stable tail.
    previous=None;stable=0
    for _ in range(15):
        time.sleep(1)
        metrics=get('/metrics');usage=get('/admin/experts/usage')
        identity=(usage['sequence'],sum(e['total'] for e in usage['entries']))
        stable=stable+1 if identity==previous and not metrics['server']['active_requests'] else 0
        previous=identity
        if stable>=2:break
    else:raise RuntimeError('counter tail did not become stable on an idle server')
    save('final-metrics.json',metrics);save('final-usage.json',usage)
    if metrics['server']['total_requests']-initial['server']['total_requests'] != 1:
        raise RuntimeError('counter interval includes another request or a server restart')
    recorder.observe(usage);precision=recorder.report();save('precision.json',precision)
    if precision['excluded_entry_intervals'] or precision['excluded_snapshot_intervals']:
        raise RuntimeError('expert counter interval reset')
    benchmark=json.loads((args.output/'benchmark.json').read_text())
    result=assess(benchmark,precision['observed_expert_selections'],precision['native_fp4'])
    result.update(scope='single fresh HTTP prefill; conservative FP4 lower bound excludes maximum decode contribution',
                  child_exit=child.returncode,wall_seconds=time.time()-started,
                  qualification_requires_exclusive_server=True)
    save('result.json',result);print(json.dumps(result,indent=2))
    return 0 if result['passed'] else 1


if __name__=='__main__':
    raise SystemExit(main())
