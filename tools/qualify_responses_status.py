#!/usr/bin/env python3
"""Small native HTTP regression: an output limit must be visible to Pi.

Run against an idle server. The prompt asks for far more than four output
tokens, deliberately exercising generation truncation without a long decode.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
from benchmark import deadline, post
from urllib.request import urlopen


def validate(response):
    if response.get('status') != 'incomplete':
        raise AssertionError(f"expected incomplete, got {response.get('status')}")
    if response.get('incomplete_details',{}).get('reason') != 'max_output_tokens':
        raise AssertionError('missing max_output_tokens reason')
    if not response.get('usage',{}).get('output_tokens'):
        raise AssertionError('missing output-token accounting')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--url',default='http://127.0.0.1:8142')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():parser.error('output already exists')
    report={'started_utc':datetime.now(timezone.utc).isoformat(),'passed':False,'results':[]}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    try:
        with deadline(120):
            with urlopen(args.url+'/metrics',timeout=10) as response:
                if json.load(response)['server']['active_requests']:
                    raise RuntimeError('run qualification against an idle server')
            for streaming in (True,False):
                body={'model':'ds41','input':'Write 100 numbered items describing useful coding tests. Explain every item.',
                      'max_output_tokens':4,'temperature':0,'reasoning':{'effort':'none'},'stream':streaming}
                with post(args.url+'/v1/responses',body,120) as wire:
                    raw=wire.read().decode('utf-8')
                if streaming:
                    trace=args.output.with_suffix('.sse');trace.write_text(raw)
                    events=[json.loads(line[6:]) for line in raw.splitlines() if line.startswith('data: ')]
                    terminals=[event for event in events if event.get('type') in
                               ('response.completed','response.incomplete','response.failed')]
                    if len(terminals)!=1 or terminals[0]['type']!='response.incomplete':
                        raise AssertionError('wrong/missing/duplicate streaming terminal')
                    response=terminals[0]['response']
                    report['sse_trace']=str(trace)
                else:response=json.loads(raw)
                validate(response)
                report['results'].append({'stream':streaming,'response':response})
        report['passed']=True
    except Exception as exc:report['error']=f'{type(exc).__name__}: {exc}'
    args.output.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({'passed':report['passed'],'error':report.get('error')}),flush=True)
    return 0 if report['passed'] else 1


if __name__=='__main__':raise SystemExit(main())
