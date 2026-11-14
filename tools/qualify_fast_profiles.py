#!/usr/bin/env python3
"""Exercise one shared DS41 endpoint's full and compact serving profiles."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import time
from urllib.request import Request, urlopen

MODELS = ('ds41', 'ds41-fast-1bit', 'ds41-fast-2bit')
SOURCE = '''Summarize this library pilot in five concise factual bullets. Include participation,
loan terms, opening hours, spending and the next review. Do not invent facts.
The North Library pilot ran from 3 March to 30 April. There were 240 registered
residents and 60 people borrowed devices. Twelve devices were available. Loans
lasted 14 days. The pilot budget was $18,000 and actual spending was $16,500,
leaving $1,500. The library opened Monday through Thursday from 09:00 to 18:00
and Friday from 09:00 to 16:00. It was closed on Saturday and Sunday. Staff
will review the pilot on 15 May before deciding whether to extend it. Registration
was free. Device returns were accepted only during opening hours. These figures
cover the pilot period only and are not annual estimates.'''


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8143')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--timeout', type=float, default=600)
    parser.add_argument('--archive-records', type=int, default=0, help='append deterministic records for a longer prefill comparison')
    parser.add_argument('--max-tokens', type=int, default=256)
    parser.add_argument('--models', nargs='+', choices=MODELS, default=MODELS)
    parser.add_argument('--run-id', default='', help='document identifier shared by all aliases; use a new ID for fresh-prefill measurements')
    parser.add_argument('--require-fresh', action='store_true', help='fail if an initial summary restores a prefix')
    args = parser.parse_args()
    if not 0 <= args.archive_records <= 4096 or not 1 <= args.max_tokens <= 2048:
        parser.error('archive-records must be 0..4096 and max-tokens 1..2048')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = {'url': args.url, 'started': time.time(), 'archive_records': args.archive_records,
              'max_tokens': args.max_tokens, 'run_id': args.run_id, 'models': args.models, 'requests': []}

    def api(path, body=None):
        data = None if body is None else json.dumps(body).encode()
        request = Request(args.url + path, data=data, headers={'Content-Type': 'application/json'})
        with urlopen(request, timeout=args.timeout) as response:
            return json.load(response)

    def save():
        temp = args.output.with_suffix(args.output.suffix + '.tmp')
        temp.write_text(json.dumps(result, indent=2) + '\n')
        temp.replace(args.output)

    def run(model, messages, phase):
        started = time.monotonic()
        response = api('/v1/chat/completions', {
            'model': model, 'messages': messages, 'temperature': 0,
            'thinking': False, 'max_tokens': args.max_tokens, 'stream': False})
        assert response.get('model') == model, response
        content = response['choices'][0]['message'].get('content') or ''
        assert content.strip(), response
        usage = response.get('usage', {})
        timings = usage.get('timings', response.get('timings', {}))
        record = {'model': model, 'phase': phase, 'wall_seconds': time.monotonic() - started,
                  'content': content, 'usage': usage, 'timings': timings,
                  'finish_reason': response['choices'][0].get('finish_reason')}
        # Snapshot policy/capacity counters after each request. The final
        # aggregate alone cannot distinguish first-use fallback from warm IQ1.
        record['metrics_after'] = api('/metrics')
        if phase == 'summary':
            if args.require_fresh:
                assert not timings.get('cached_prefix_tokens', 0), record
            record['factual_checks'] = {
                'registered': '240' in content, 'borrowers': '60' in content,
                'loan_days': '14' in content, 'remaining': '1500' in content.replace(',', ''),
                'review': '15' in content and 'may' in content.lower()}
        return record

    try:
        discovery = api('/v1/models')
        names = {item['id'] for item in discovery['data']}
        assert set(MODELS) <= names, discovery
        result['discovery'] = discovery
        result['initial_metrics'] = api('/metrics')
        save()
        source = SOURCE
        if args.archive_records:
            source = ('This document includes routine archive records after the pilot report. '
                      'Summarize the pilot facts, not the routine records.\n' + SOURCE +
                      '\nRoutine archive records (no changes to pilot facts):\n' + ''.join(
                          f'Record {i:04d}: staff checked shelf section {i % 32:02d}, logged the device register, and confirmed that no pilot budget or opening-hour changes were made.\n'
                          for i in range(args.archive_records)))
        if args.run_id:
            source = 'Document identifier: ' + args.run_id + '\n' + source
        result['input_characters'] = len(source)
        initial = [{'role': 'user', 'content': source}]
        summaries = {}
        for model in args.models:
            record = run(model, initial, 'summary')
            result['requests'].append(record)
            summaries[model] = record['content']
            save()
            print(model, 'summary', record['wall_seconds'], record['factual_checks'], flush=True)
        for model in args.models:
            messages = initial + [{'role': 'assistant', 'content': summaries[model]},
                                  {'role': 'user', 'content': 'What was the unspent budget, and on which days was the library closed? Answer in one sentence.'}]
            result['requests'].append(run(model, messages, 'continuation'))
            save()
        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = [executor.submit(run, model, initial + [{'role': 'assistant', 'content': summaries[model]},
                       {'role': 'user', 'content': 'Give a two-sentence handover note for the staff review. Mention the review date and remaining budget.'}],
                       'concurrent_continuation') for model in args.models]
            for future in futures:
                result['requests'].append(future.result())
                save()
        result['final_metrics'] = api('/metrics')
        result['completed'] = time.time()
        save()
    except Exception as error:
        result['error'] = repr(error)
        save()
        raise


if __name__ == '__main__':
    main()
