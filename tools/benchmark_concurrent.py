#!/usr/bin/env python3
"""Benchmark simultaneous HTTP streams with tokenizer-sized independent prompts."""
from __future__ import annotations
import argparse
import json
import multiprocessing
from pathlib import Path
import time
from urllib.request import urlopen
from benchmark import fit_prompt, post
from qualify_concurrency import _request_worker, validate_runtime_result, finite_numbers
from qualification_suite import DIVERSE_64K, fit_exact_suite_prompt


def fit_continuation(url, previous, target, corpus):
    prefix = previous['request_messages'] + [{'role': 'assistant', 'content': previous['generated_text']}]
    def count(content):
        messages = prefix + [{'role': 'user', 'content': content}]
        with post(url + '/v1/messages/count_tokens', {'model': 'ds41', 'messages': messages,
                  'max_tokens': 1, 'reasoning_effort': 'none'}, 60) as response:
            return int(json.load(response)['input_tokens'])
    candidate = corpus
    while count(candidate) < target:
        candidate += candidate
    low, high = 0, len(candidate)
    best, tokens = candidate, count(candidate)
    while low <= high:
        middle = (low + high)//2
        size = count(candidate[:middle])
        if size >= target:
            best, tokens, high = candidate[:middle], size, middle-1
        else:
            low = middle+1
    return prefix + [{'role': 'user', 'content': best}], tokens


def run(url, messages, output_tokens, target, timeout, output):
    context = multiprocessing.get_context('spawn')
    release = context.Event()
    # Process.start() does not mean the child has imported and unpickled its
    # prompt. Wait for every client before releasing simultaneous requests.
    ready = context.Barrier(len(messages) + 1)
    workers, readers = [], []
    results = [None] * len(messages)
    samples = []
    started = time.monotonic()
    try:
        for transcript in messages:
            reader, writer = context.Pipe(duplex=False)
            worker = context.Process(target=_request_worker,
                args=(writer, release, url, transcript, output_tokens, timeout, target,
                      ready), daemon=True)
            worker.start()
            writer.close()
            workers.append(worker)
            readers.append(reader)
        ready.wait(timeout=min(timeout, 30))
        release.set()
        while any(result is None for result in results):
            if time.monotonic() - started >= timeout:
                raise TimeoutError('concurrent benchmark deadline; clients cancelled')
            for i, reader in enumerate(readers):
                if results[i] is None and reader.poll():
                    try:
                        results[i] = reader.recv()
                    except EOFError:
                        results[i] = {'error': 'request worker exited without result'}
                    (output / f'stream-{i}.json').write_text(json.dumps(results[i], indent=2) + '\n')
            try:
                with urlopen(url + '/metrics', timeout=.5) as response:
                    metrics = json.load(response)
                sample = {'elapsed_s': time.monotonic()-started, 'metrics': metrics}
                for name in ('meminfo', 'vmstat', 'pressure/memory'):
                    sample[name] = Path('/proc/' + name).read_text()
                samples.append(sample)
                with (output / 'telemetry.jsonl').open('a') as handle:
                    handle.write(json.dumps(sample) + '\n')
            except (OSError, ValueError):
                pass
            time.sleep(1)
        return results, samples
    finally:
        for worker in workers:
            if worker.is_alive():
                worker.terminate()
            worker.join(1)
            if worker.is_alive():
                worker.kill()
                worker.join(1)
        for reader in readers:
            reader.close()


def validate_growing(result, target):
    finite_numbers(result)
    if result.get('error'):
        raise ValueError(result['error'])
    if result['actual_prompt_tokens'] < target or result['committed_output_tokens'] < 1:
        raise ValueError('missing requested context or output')
    if result['cached_prefix_tokens'] < 1:
        raise ValueError('continuation did not restore its prefix')
    if result['cached_prefix_tokens'] + result['prefilled_tokens'] != result['actual_prompt_tokens']:
        raise ValueError('incorrect prompt accounting')


def summarize_cohort(results, requested_outputs):
    """One shared clock window; never add overlapping per-stream intervals."""
    if not results or any(not r.get('decode_sample_complete') or
                          r.get('committed_output_tokens') != requested_outputs for r in results):
        raise ValueError('cohort requires the complete requested output budget from every stream')
    starts = [r['request_started_monotonic'] for r in results]
    finishes = [r['request_finished_monotonic'] for r in results]
    firsts = [start + r['time_to_first_token_s'] for start, r in zip(starts, results)]
    window = max(finishes) - min(firsts)
    if window <= 0 or any(r['decode_s'] <= 0 for r in results):
        raise ValueError('cohort has no positive decode interval')
    return {
        'client_batch_wall_s': max(finishes) - min(starts),
        'aggregate_output_per_batch_wall_s': sum(r['committed_output_tokens'] for r in results) / (max(finishes)-min(starts)),
        'post_prefill_output_tokens': sum(r['committed_output_tokens']-1 for r in results),
        'all_stream_decode_overlap_s': max(0.0, min(finishes)-max(firsts)),
        'all_streams_decode_overlap': min(finishes) > max(firsts),
        'cohort_post_first_output_window_s': window,
        'aggregate_post_prefill_decode_tokens_per_s': sum(r['committed_output_tokens']-1 for r in results) / window,
        'per_stream_post_prefill_decode_tokens_per_s': [(r['committed_output_tokens']-1)/r['decode_s'] for r in results],
    }


def summarize_prefill(results, minimum_context=0, require_fresh=False):
    """Fresh prompt work over one shared request-to-last-first-token window."""
    if not results:
        raise ValueError('prefill requires completed requests')
    for result in results:
        finite_numbers(result)
        if result.get('error') or result.get('committed_output_tokens', 0) < 1:
            raise ValueError('prefill request did not produce its first token')
        actual = result['actual_prompt_tokens']
        cached = result['cached_prefix_tokens']
        fresh = result['prefilled_tokens']
        if actual < minimum_context or cached < 0 or fresh < 0 or cached + fresh != actual:
            raise ValueError('incorrect or incomplete prefill token accounting')
        if require_fresh and cached:
            raise ValueError('fresh prefill benchmark restored cached prompt tokens')
        if result['time_to_first_token_s'] <= 0:
            raise ValueError('prefill has no positive first-token interval')
    started = min(r['request_started_monotonic'] for r in results)
    completed = max(r['request_started_monotonic'] + r['time_to_first_token_s'] for r in results)
    window = completed - started
    fresh = sum(r['prefilled_tokens'] for r in results)
    return {
        'prefill_clock_scope': 'earliest_request_start_to_latest_first_token_includes_queueing',
        'prefill_shared_wall_s': window,
        'prefill_fresh_tokens': fresh,
        'prefill_cached_tokens': sum(r['cached_prefix_tokens'] for r in results),
        'aggregate_fresh_prefill_tokens_per_s': fresh / window,
        'all_prompts_fresh': all(r['cached_prefix_tokens'] == 0 for r in results),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8142')
    parser.add_argument('--streams', type=int, default=4, choices=range(1, 5))
    parser.add_argument('--context-tokens', type=int, default=400000)
    parser.add_argument('--output-tokens', type=int, default=128)
    parser.add_argument('--prefill-only', action='store_true',
                        help='require fresh prompts, emit one token and measure shared prefill wall time')
    parser.add_argument('--deadline', type=float, default=600)
    parser.add_argument('--output', type=Path, required=True)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--continue-from', type=Path)
    source.add_argument('--replay-prompts-from', type=Path,
                        help='reuse the saved request prompts unchanged to synchronize cached decode')
    parser.add_argument('--workload', choices=('engineering', 'diverse'), default='engineering',
                        help='diverse uses the four fixed systems/code/science/practical corpora')
    parser.add_argument('--continuation-text', help='use this short suffix instead of padding to the target')
    args = parser.parse_args()
    if args.prefill_only:
        args.output_tokens = 1
    if args.context_tokens < 1 or args.output_tokens < (1 if args.prefill_only else 2) or not 0 < args.deadline <= 86400:
        parser.error('positive context, output >=2 (or --prefill-only), deadline <=86400 required')
    if args.prefill_only and (args.continue_from or args.replay_prompts_from):
        parser.error('--prefill-only requires fresh prompts, not continuation or replay')
    if args.continuation_text is not None and not args.continue_from:
        parser.error('--continuation-text requires --continue-from')
    args.output.mkdir(parents=True, exist_ok=False)
    messages = []
    for i in range(args.streams):
        corpus = (f'Independent engineering notebook {i}, private marker STREAM_{i}. '
                  'Explain memory ownership, asynchronous loading, attention state, numerical '
                  'precision and request scheduling in detail. Write at least 2000 words of engineering notes.\n')
        if args.replay_prompts_from:
            previous = json.loads((args.replay_prompts_from / f'stream-{i}.json').read_text())
            transcript = previous['request_messages']
            with post(args.url + '/v1/messages/count_tokens',
                      {'model': 'ds41', 'messages': transcript, 'max_tokens': 1,
                       'reasoning_effort': 'none'}, 60) as response:
                count = int(json.load(response)['input_tokens'])
            if count < args.context_tokens:
                raise ValueError('saved prompt is below the requested context')
        elif args.continue_from:
            previous = json.loads((args.continue_from / f'stream-{i}.json').read_text())
            if args.continuation_text is None:
                transcript, count = fit_continuation(args.url, previous, args.context_tokens, corpus)
            else:
                transcript = previous['request_messages'] + [
                    {'role': 'assistant', 'content': previous['generated_text']},
                    {'role': 'user', 'content': args.continuation_text}]
                with post(args.url + '/v1/messages/count_tokens',
                          {'model': 'ds41', 'messages': transcript, 'max_tokens': 1,
                           'reasoning_effort': 'none'}, 60) as response:
                    count = int(json.load(response)['input_tokens'])
                if count < args.context_tokens:
                    raise ValueError('short continuation is below the requested context')
        else:
            if args.workload == 'diverse':
                category, topic, task = DIVERSE_64K[i]
                marker = f'Independent private marker STREAM_{i}. '
                task += f' Include your private marker STREAM_{i} and develop at least 2000 words.'
                content, count = fit_exact_suite_prompt(args.url, marker + topic, task,
                                                       timeout=60, target=args.context_tokens)
            else:
                content, count = fit_prompt(args.url, args.context_tokens, corpus, 60)
            transcript = [{'role': 'user', 'content': content}]
        messages.append(transcript)
        (args.output / f'prompt-{i}.json').write_text(json.dumps({'tokens': count, 'messages': messages[-1]}))
    report = {'context_tokens': args.context_tokens, 'streams': args.streams,
              'output_tokens': args.output_tokens, 'deadline_s': args.deadline,
              'prefill_only': args.prefill_only,
              'workload': args.workload, 'replayed_prompts': bool(args.replay_prompts_from),
              'accepted': False}
    try:
        results, samples = run(args.url, messages, args.output_tokens, args.context_tokens, args.deadline, args.output)
        report['results'] = results
        if len({r.get('response_id') for r in results}) != args.streams:
            raise ValueError('missing or duplicate response identities')
        for result in results:
            # A growing prompt intentionally computes a substantial suffix, unlike
            # the small-suffix behavioral acceptance helper.
            if args.continue_from or args.replay_prompts_from:
                validate_growing(result, args.context_tokens)
            else:
                validate_runtime_result(result, args.context_tokens)
        report['peak_active_requests'] = max((s['metrics'].get('server', {}).get('active_requests', 0) for s in samples), default=0)
        report['saw_all_decoding'] = any(s['metrics'].get('server', {}).get('active_requests', 0) >= args.streams
            and str(s['metrics'].get('server', {}).get('phase', '')).lower() == 'decode' for s in samples)
        report.update(summarize_prefill(results, args.context_tokens, args.prefill_only))
        if not args.prefill_only:
            report.update(summarize_cohort(results, args.output_tokens))
        report['accepted'] = report['peak_active_requests'] >= args.streams
    except Exception as error:
        report['error'] = f'{type(error).__name__}: {error}'
    (args.output / 'summary.json').write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report, indent=2), flush=True)
    raise SystemExit(0 if report['accepted'] else 1)


if __name__ == '__main__':
    main()
