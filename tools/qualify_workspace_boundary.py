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
import threading
from urllib.request import urlopen
from benchmark import deadline, fit_prompt, post, read_stream


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url', default='http://127.0.0.1:8142')
    parser.add_argument('--context-tokens', type=int, default=133738)
    parser.add_argument('--deadline', type=float, default=1800)
    parser.add_argument('--peer-context', type=int, default=0,
                        help='keep a shorter independent decoder active across admission')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists() or args.context_tokens <= 131072 or args.deadline <= 0:
        parser.error('use a new output file, context above 131072, and positive deadline')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    stop_peer = threading.Event()
    peer_ready = threading.Event()
    peer_thread = None
    peer = {'payload_events': 0, 'peak_active': 0}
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
            if args.peer_context:
                if not 128 <= args.peer_context < args.context_tokens:
                    raise ValueError('peer context must be shorter than boundary context')
                peer_content, _ = fit_prompt(args.url, args.peer_context,
                    'Independent peer. Write an extensive numbered engineering checklist.\n' +
                    '\n'.join(f'Peer note {i}: explain correctness and ownership in detail.'
                              for i in range(256)), min(args.deadline,120))
                def run_peer():
                    try:
                        body = {'model':'ds41', 'messages':[{'role':'user','content':peer_content}],
                                'temperature':0, 'reasoning_effort':'none', 'max_tokens':4096,
                                'stream':True, 'stream_options':{'include_usage':True}}
                        with post(args.url+'/v1/chat/completions',body,args.deadline) as wire:
                            for raw in wire:
                                if stop_peer.is_set(): break
                                if not raw.startswith(b'data: ') or raw.strip()==b'data: [DONE]': continue
                                event=json.loads(raw[6:])
                                if event.get('error'): raise RuntimeError(str(event['error']))
                                if any(c.get('delta',{}).get('content') for c in event.get('choices',[])):
                                    peer['payload_events']+=1
                                    peer_ready.set()
                                if time.monotonic()-peer.get('last_sample',0)>1:
                                    with urlopen(args.url+'/metrics',timeout=10) as sample:
                                        active=json.load(sample)['server']['active_requests']
                                    peer['peak_active']=max(peer['peak_active'],active)
                                    peer['last_sample']=time.monotonic()
                    except Exception as exc:
                        if not stop_peer.is_set(): peer['error']=str(exc)
                    finally: peer_ready.set()
                peer_thread=threading.Thread(target=run_peer,daemon=True)
                peer_thread.start()
                if not peer_ready.wait(args.deadline) or not peer['payload_events']:
                    raise RuntimeError(f'peer failed to start decoding: {peer}')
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
            if args.peer_context:
                if peer.get('error') or peer['peak_active']<2 or peer['payload_events']<2:
                    raise AssertionError(f'peer did not progress concurrently: {peer}')
                report['peer']={k:v for k,v in peer.items() if k!='last_sample'}
            report['passed'] = True
    except Exception as exc:
        report['error'] = f'{type(exc).__name__}: {exc}'
    finally:
        stop_peer.set()
        if peer_thread is not None:
            peer_thread.join(timeout=15)
            if peer_thread.is_alive():
                report['passed']=False
                report['error']='peer client did not terminate after cancellation'
    args.output.write_text(json.dumps(report, indent=2)+'\n')
    print(json.dumps(report), flush=True)
    return 0 if report['passed'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
