#!/usr/bin/env python3
"""Kernel-only SDK trace summary. GPU-uncovered wall is not removable CPU time.

Native session envelopes include initialization/retirement. Without a unique native
summary, only the whole HTTP case is reported: client timing cannot locate the
first GPU decode operation. No HIP/ROCTX tables or dependency edges are invented.
"""
import argparse
import json
import re
import sqlite3
import tempfile
from pathlib import Path
from analyze_profile import load, union_ns, kernel_family, probe_clock


def summaries(text):
    output = []
    for line in text.splitlines():
        if '[ds4-spec-summary]' not in line:
            continue
        fields = dict(re.findall(r'(\w+)=([^\s]+)', line.split('[ds4-spec-summary]', 1)[1]))
        for key in ('request', 'start_pos', 'steps', 'generated', 'proposed', 'accepted',
                    'ok', 'stop_requested', 'begin_monotonic_ns', 'end_monotonic_ns'):
            if key in fields:
                fields[key] = int(fields[key])
        output.append(fields)
    return output


def match_summary(case, request, records):
    a, b = case['begin']['monotonic_ns'], case['end']['monotonic_ns']
    hits = [r for r in records if r.get('start_pos') == request.get('actual_prompt_tokens')
            and a <= r.get('begin_monotonic_ns', 0) < r.get('end_monotonic_ns', 0) <= b]
    return hits[0] if len(hits) == 1 else None


def window(db, a, b, top):
    # Clip boundary-crossing kernels; family unions overlap and must not be added.
    events = [(max(a,x), min(b,y), n) for x,y,n in db.execute(
        'SELECT a,b,name FROM kernel WHERE a<? AND b>? ORDER BY a', (b,a))]
    busy = union_ns((x,y) for x,y,_ in events)
    groups, names = {}, {}
    for x,y,name in events:
        family = ('moe_ffn' if re.search(r'ds41_mixed::compact_|ds41_iq1::route_q2_k', name)
                  else kernel_family(name)[0])
        groups.setdefault(family, []).append((x,y))
        count, duration = names.get(name, (0,0))
        names[name] = count+1, duration+y-x
    return {'begin_ns':a, 'end_ns':b, 'wall_ns':b-a, 'kernel_count':len(events),
            'kernel_summed_ns':sum(y-x for x,y,_ in events), 'kernel_union_ns':busy,
            'gpu_uncovered_wall_ns':b-a-busy,
            'families':{k:{'count':len(v),'summed_ns':sum(y-x for x,y in v),
                           'union_ns':union_ns(v)} for k,v in groups.items()},
            'top_kernels':[{'name':n,'count':c,'summed_ns':d} for n,(c,d) in
                           sorted(names.items(),key=lambda p:p[1][1],reverse=True)[:top]]}


def analyze(run, clock_probe=None, top=20):
    run = Path(run)
    result = json.loads((run/'results.json').read_text())
    if result.get('profile_mode') != 'kernels':
        raise ValueError('results.json must explicitly record profile_mode=kernels')
    verified = None
    if clock_probe:
        probes = json.loads(Path(clock_probe).read_text())
        verified = probe_clock(probes.get('samples', probes) if isinstance(probes,dict) else probes)
        if verified != 'monotonic_ns':
            raise ValueError('clock probe does not uniquely verify CLOCK_MONOTONIC')
    if len(result['cases']) != len(result['requests']):
        raise ValueError('case/request count mismatch: cannot align windows safely')
    records = summaries((run/'gdb.log').read_text(errors='replace'))
    report = {'clock':'monotonic_ns', 'clock_status':'verified_sdk_bracketing' if verified else 'explicit_unverified',
              'clock_probe':str(clock_probe) if clock_probe else None,
              'limitations':['Kernel union measures occupied wall, not utilization or critical path.',
                            'Source-name families cannot separate draft/target roles.',
                            'Native session envelope includes initialization and retirement; HTTP case includes prefill and transport.',
                            'Probe evidence applies to its recorded SDK/platform; this is not fresh per-run clock calibration.'],
              'cases':[]}
    with tempfile.TemporaryDirectory(prefix='ds41-kernel-analysis-') as tmp:
        db=sqlite3.connect(str(Path(tmp)/'trace.sqlite'))
        load(db,'kernel',run/'profile/server_kernel_trace.csv')
        for case,request in zip(result['cases'],result['requests']):
            item={'name':case['name'], 'http_case':window(db,case['begin']['monotonic_ns'],case['end']['monotonic_ns'],top)}
            # Keep output bounded: never copy messages, token arrays, or entire usage.
            item['request']={k:request[k] for k in ('actual_prompt_tokens','committed_output_tokens','decode_s','prefill_s') if k in request}
            record=match_summary(case,request,records)
            item['spec_summary']=record
            item['round_count_status']='exact_native_terminal' if record else 'unknown_missing_or_ambiguous_summary'
            if record:
                item['native_session']=window(db,record['begin_monotonic_ns'],record['end_monotonic_ns'],top)
                if record['steps'] > 0:
                    item['native_session']['kernel_union_ns_per_round']=item['native_session']['kernel_union_ns']/record['steps']
            report['cases'].append(item)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run',type=Path)
    parser.add_argument('--clock',choices=['monotonic_ns'],required=True)
    parser.add_argument('--clock-probe',type=Path)
    parser.add_argument('--top',type=int,default=20)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    args.output.write_text(json.dumps(analyze(args.run,args.clock_probe,args.top),indent=2)+'\n')

if __name__=='__main__':
    main()
