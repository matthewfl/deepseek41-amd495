#!/usr/bin/env python3
"""Opt-in regression for two cold coding-sized Pi/Responses prompts.

This measures generated payload, not SSE heartbeats. It fails if thinking is
hidden, the first ready request waits for its peer's prefill, either request
stalls during generation, or effective prefill throughput is too low. Run only
against an otherwise idle server. No cache clearing or server mutation is done.
"""
from __future__ import annotations
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time
import uuid
from urllib.request import urlopen
from benchmark import deadline, fit_prompt, post


def consume(response, started):
    result = {"started": started, "payload_times": [], "thinking_times": [],
              "text": "", "thinking": "", "usage": None, "terminal_received": False}
    opened = {}
    for raw in response:
        line = raw.decode('utf-8').strip()
        if not line.startswith('data:'):
            continue
        data = line[5:].strip()
        if data == '[DONE]':
            break
        event = json.loads(data)
        kind = event.get('type', '')
        if event.get('error') or kind in ('error', 'response.failed'):
            raise RuntimeError(f"response failure: {event}")
        if kind == 'response.output_item.added':
            index = event['output_index']
            if index in opened:
                raise RuntimeError('duplicate output item index')
            opened[index] = event['item']
        if kind in ('response.reasoning_summary_text.delta', 'response.reasoning_text.delta',
                    'response.output_text.delta') and event.get('delta'):
            index = event['output_index']
            expected = 'message' if kind == 'response.output_text.delta' else 'reasoning'
            if opened.get(index, {}).get('type') != expected:
                raise RuntimeError('payload without corresponding open output item')
            stamp = time.monotonic()
            if not result['payload_times']:
                print(f"first payload response={result.get('response_id')} wait={stamp-started:.2f}s", flush=True)
            result['payload_times'].append(stamp)
            if expected == 'reasoning':
                result['thinking_times'].append(stamp)
                result['thinking'] += event['delta']
            else:
                result['text'] += event['delta']
        if kind == 'response.incomplete' and event.get('response', {}).get('incomplete_details', {}).get('reason') != 'max_output_tokens':
            raise RuntimeError(f"unexpected incomplete reason: {event}")
        if kind == 'response.created':
            result['response_id'] = event['response']['id']
        if kind in ('response.completed', 'response.incomplete'):
            result['terminal_received'] = True
            result['terminal_status'] = event['response'].get('status')
            result['usage'] = event['response'].get('usage')
            result['terminal_output'] = event['response'].get('output', [])
    result['finished'] = time.monotonic()
    return result


def assess(results, peak_active, minimum_prefill_tps, max_gap):
    errors = []
    for index, result in enumerate(results):
        if result.get('error'):
            errors.append(f"client {index}: {result['error']}")
            continue
        stamps = result['payload_times']
        if not result['terminal_received'] or not result['usage'] or not stamps:
            errors.append(f'client {index}: missing payload, usage, or valid terminal')
            continue
        if not result['thinking_times'] or not result['thinking']:
            errors.append(f'client {index}: missing incremental thinking')
        if not result.get('text'):
            errors.append(f'client {index}: no visible answer after thinking')
        terminal_thinking = '\n\n'.join(part.get('text','')
            for item in result.get('terminal_output', []) if item.get('type') == 'reasoning'
            for part in item.get('summary', []))
        if terminal_thinking != result['thinking']:
            errors.append(f'client {index}: terminal reasoning differs from streamed reasoning')
        timings = result['usage'].get('timings', {})
        tokens = timings.get('prefilled_tokens', 0)
        seconds = timings.get('prefill_ms', 0) / 1000
        result['prefill_tokens_per_s'] = tokens / seconds if seconds > 0 else 0
        result['first_payload_wait_s'] = stamps[0] - result['started']
        result['max_payload_gap_s'] = max((b-a for a,b in zip(stamps, stamps[1:])), default=0)
        if result['prefill_tokens_per_s'] < minimum_prefill_tps:
            errors.append(f"client {index}: prefill {result['prefill_tokens_per_s']:.1f} < {minimum_prefill_tps} tok/s")
        if result['max_payload_gap_s'] > max_gap:
            errors.append(f"client {index}: payload gap {result['max_payload_gap_s']:.2f} > {max_gap}s")
    valid = [r for r in results if r.get('payload_times') and r.get('usage') and not r.get('error')]
    if len(valid) == 2:
        # Server-side prefill completion precedes first payload. Require real
        # payload while the slower peer is STILL in measured prefill, rather
        # than merely before its network first-token callback.
        windows = [(r['started'], r['started'] + r['usage'].get('timings',{}).get('prefill_ms',0)/1000)
                   for r in valid]
        overlap = any(start < stamp < stop - 1.0
                      for i,r in enumerate(valid) for stamp in r['payload_times']
                      for j,(start,stop) in enumerate(windows) if i != j)
        if not overlap:
            errors.append('no generated progress while peer remained in prefill (prompt-tail starvation)')
    if peak_active < 2:
        errors.append('two requests were not observed active together')
    return errors


def run(args, report):
    url = args.url.rstrip('/')
    with urlopen(url+'/metrics', timeout=10) as response:
        if json.load(response)['server']['active_requests']:
            raise RuntimeError('server is busy; run this qualification with no user requests')
    nonce = uuid.uuid4().hex
    prompts = []
    for index,target in enumerate(args.prompt_tokens):
        # Different nonce at the very beginning prevents old disk/RAM cache
        # hits or an artificial shared prefix from hiding the cold scenario.
        corpus = (f'Independent coding request {nonce}-{index}.\n' +
                  '\n'.join(f'// file_{n}.py\ndef bounded_{n}(items, limit):\n'
                    '    out = []\n    for i in range(min(len(items), limit)):\n'
                    '        out.append(items[i])\n    return out\n' for n in range(400)))
        text,count = fit_prompt(url,target,corpus,args.deadline)
        text += '\nReview this code. Explain one concrete edge case and provide a corrected function with a short test. Do not use tools.'
        prompts.append(text)
        report['counted_prompt_tokens'].append(count)
    gate = threading.Barrier(2)
    def request(index):
        gate.wait(timeout=30)
        # Start the shorter prompt first while both still fit admission's
        # coalescing window. This reaches the ready-tail/no-decoder state.
        if index: time.sleep(.005)
        started = time.monotonic()
        try:
            body = {'model':'ds41', 'input':prompts[index], 'stream':True,
                    'max_output_tokens':args.output_tokens, 'temperature':0,
                    'reasoning':{'effort':'low'}}
            with post(url+'/v1/responses',body,args.deadline) as response:
                return consume(response,started)
        except Exception as exc:
            return {'started':started,'error':f'{type(exc).__name__}: {exc}'}
    results = [None, None]
    def collect(index):
        try: results[index] = request(index)
        except Exception as exc: results[index] = {'error':f'{type(exc).__name__}: {exc}'}
    # Daemon readers do not defeat the main process's hard deadline if a
    # server sends heartbeats forever. Process exit closes their connections.
    for index in range(2):
        threading.Thread(target=collect,args=(index,),daemon=True).start()
    next_status = 0
    while any(result is None for result in results):
        with urlopen(url+'/metrics',timeout=10) as response:
            metrics = json.load(response)
        report['peak_active'] = max(report['peak_active'],metrics['server']['active_requests'])
        if time.monotonic() >= next_status:
            print(f"active={metrics['server']['active_requests']} phase={metrics['server']['phase']}",flush=True)
            next_status = time.monotonic()+30
        time.sleep(.25)
    report['results'] = results
    report['errors'] = assess(report['results'],report['peak_active'],args.min_prefill_tps,args.max_payload_gap)
    report['passed'] = not report['errors']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8142')
    parser.add_argument('--prompt-tokens',type=int,nargs=2,default=[26624,28672])
    parser.add_argument('--output-tokens',type=int,default=256)
    parser.add_argument('--deadline',type=float,default=600)
    parser.add_argument('--min-prefill-tps',type=float,default=100)
    parser.add_argument('--max-payload-gap',type=float,default=5)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    if args.output.exists(): parser.error('output already exists')
    if min(*args.prompt_tokens,args.output_tokens,args.deadline,args.min_prefill_tps,args.max_payload_gap)<=0:
        parser.error('positive sizes and limits required')
    report = {'started_utc':datetime.now(timezone.utc).isoformat(),'scope':'two cold coding-sized Responses prompts',
              'configuration':vars(args)|{'output':str(args.output)},'counted_prompt_tokens':[],
              'peak_active':0,'results':[],'passed':False}
    try:
        with deadline(args.deadline): run(args,report)
    except Exception as exc:
        report['errors'] = [f'{type(exc).__name__}: {exc}']
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':report['passed'],'errors':report.get('errors',[])}),flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
