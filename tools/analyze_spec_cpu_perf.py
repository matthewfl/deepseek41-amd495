#!/usr/bin/env python3
"""Join flushed cpu-clock samples to native CLOCK_MONOTONIC request envelopes.

Counts are statistical user-CPU observations across all threads, not wall-time
slices, GPU critical-path attribution, or durations additive with GPU timings.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

STAMP = re.compile(r'^(.*?)\s(\d+\.\d{1,9}):\s+(?:(\d+)\s+)?cpu-clock:u:\s*(.*)$')
SUMMARY = re.compile(r'\[ds4-spec-summary\] (.*)')

def ns(stamp):
    seconds, fraction = stamp.split('.')
    return int(seconds)*10**9+int(fraction.ljust(9,'0'))

def symbol(frame):
    text = re.sub(r'^\s*(?:0x)?[0-9a-fA-F]+\s+', '', frame.strip())
    return re.sub(r'\+0x[0-9a-fA-F]+(?:/0x[0-9a-fA-F]+)?(?=\s|$)', '', text)

def samples(lines):
    pending = None
    for line in lines:
        match = STAMP.match(line.rstrip())
        if match:
            if pending is not None: yield pending
            prefix, stamp, period, leaf = match.groups()
            # Explicit perf -F pid,tid prints PID/TID; some versions separate
            # both numbers with spaces. Command names can themselves contain spaces.
            ids = re.search(r'(\d+)/(\d+)\s*$',prefix)
            if ids is None: ids = re.search(r'(\d+)\s+(\d+)\s*$',prefix)
            if ids is None: raise ValueError('cannot parse perf PID/TID: '+prefix)
            pending={'ns':ns(stamp),'pid':int(ids[1]),'tid':int(ids[2]),
                     'period':int(period) if period else None,'comm':prefix[:ids.start()].strip(),'frames':[]}
            if leaf.strip(): pending['frames'].append(symbol(leaf))
        elif pending is not None:
            if not line.strip():
                yield pending;pending=None
            elif re.match(r'^\s+(?:0x)?[0-9a-fA-F]+\s+',line):
                value=symbol(line)
                if not pending['frames'] or value != pending['frames'][-1]: pending['frames'].append(value)
    if pending is not None: yield pending

def envelopes(record, log):
    result=[]
    for line in log.splitlines():
        match=SUMMARY.search(line)
        if not match:continue
        fields=dict(re.findall(r'(\w+)=([^ ]+)',match[1]))
        begin=int(fields['begin_monotonic_ns']);end=int(fields['end_monotonic_ns'])
        if begin<=0 or end<begin:raise ValueError('invalid native monotonic envelope')
        matched=[case for case in record['cases'] if case['begin']['monotonic_ns']<=begin<=end<=case['end']['monotonic_ns']]
        if len(matched)!=1:raise ValueError('native envelope does not match exactly one HTTP case')
        case=matched[0]
        result.append({'label':case['name']+'_native_spec','begin_ns':begin,'end_ns':end,
                       'request':fields['request'],'steps':int(fields['steps']),
                       'generated':int(fields['generated'])})
        if begin>case['begin']['monotonic_ns']:
            result.append({'label':case['name']+'_before_native_spec','begin_ns':case['begin']['monotonic_ns'],
                           'end_ns':begin,'scope':'HTTP case start to spec initialization; includes prefill/handoff, not pure prefill'})
    for i,a in enumerate(result):
        for b in result[i+1:]:
            if max(a['begin_ns'],b['begin_ns'])<min(a['end_ns'],b['end_ns']):raise ValueError('overlapping phase envelopes')
    return result

def analyze(record,log,lines):
    phases=envelopes(record,log)
    counts=[{'samples':0,'leaf':Counter(),'inclusive':Counter(),'chain':Counter(),'tid':Counter(),
             'period_sum':0,'period_count':0,'categories':Counter(),'thread_info':{}} for _ in phases]
    total=outside=other=empty=0;pid=record['native_pid']
    for sample in samples(lines):
        total+=1
        if sample['pid']!=pid:other+=1;continue
        selected=[i for i,p in enumerate(phases) if p['begin_ns']<=sample['ns']<p['end_ns']]
        if not selected:outside+=1;continue
        c=counts[selected[0]];c['samples']+=1;c['tid'][sample['tid']]+=1
        if sample['period'] is not None:c['period_sum']+=sample['period'];c['period_count']+=1
        frames=sample['frames']
        if not frames:empty+=1;frames=['[no decoded frame]']
        sdk=any('librocprofiler-sdk' in f or 'rocprofiler::' in f for f in frames)
        app=any('/ds41-server)' in f or '/libggml' in f for f in frames)
        category='SDK-visible stack' if sdk else 'application-visible stack' if app else 'HSA/unresolved/other stack'
        c['categories'][category]+=1
        info=c['thread_info'].setdefault(sample['tid'],{'comm':Counter(),'categories':Counter(),'leaf':Counter()})
        info['comm'][sample['comm']]+=1;info['categories'][category]+=1;info['leaf'][frames[0]]+=1
        c['leaf'][frames[0]]+=1
        for frame in set(frames):c['inclusive'][frame]+=1
        c['chain']['; '.join(frames[:40])]+=1
    def ranked(counter,n,denominator):
        return [{'name':name,'samples':count,'sample_fraction':count/denominator if denominator else 0}
                for name,count in counter.most_common(n)]
    for phase,c in zip(phases,counts):
        phase['wall_seconds']=(phase['end_ns']-phase['begin_ns'])/1e9
        phase['samples']=c['samples'];phase['top_leaf']=ranked(c['leaf'],30,c['samples'])
        phase['top_inclusive_frames']=ranked(c['inclusive'],30,c['samples'])
        phase['top_callchains']=ranked(c['chain'],20,c['samples'])
        phase['threads']=ranked(c['tid'],20,c['samples'])
        phase['stack_visibility_categories']=ranked(c['categories'],10,c['samples'])
        phase['thread_details']=[{'tid':tid,'samples':count,'comm':ranked(c['thread_info'][tid]['comm'],5,count),
            'stack_visibility_categories':ranked(c['thread_info'][tid]['categories'],5,count),
            'top_leaf':ranked(c['thread_info'][tid]['leaf'],10,count)} for tid,count in c['tid'].most_common()]

        phase['sample_period_ns_sum']=c['period_sum'] if c['period_count']==c['samples'] else None
    return {'schema':'ds41-perf-cpu-join-v1','clock':'CLOCK_MONOTONIC (perf --clockid mono; native spec-summary)',
            'interpretation':'Statistical user-CPU samples across threads. Inclusive frames overlap; sample counts and periods do not establish wall critical path and must not be added to GPU durations.',
            'before_spec_scope':'Includes prefill, request setup and handoff; not an isolated prefill timing.',
            'stack_visibility_scope':'SDK-visible includes instrumented application calls as well as profiler workers; application-visible excludes SDK-visible stacks; unresolved HSA stacks are not presumed to be either. Truncated stacks prevent complete attribution.',
            'native_pid':pid,'total_samples':total,'outside_envelopes':outside,'other_pids':other,
            'empty_stacks':empty,'phases':phases}

def main():
    parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('run',type=Path)
    parser.add_argument('--perf-script',type=Path,help='already-decoded perf script with explicit fields below')
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    record=json.loads((args.run/'results.json').read_text())
    if not record.get('finished_utc') or not record.get('perf_cpu',{}).get('clean_flush'):
        parser.error('run must be terminal with a verified clean perf flush; never open live data')
    log=(args.run/'gdb.log').read_text(errors='replace')
    if args.perf_script:
        with args.perf_script.open() as lines:result=analyze(record,log,lines)
    else:
        command=['perf','script','--ns','-F','comm,pid,tid,time,event,period,ip,sym,dso','-i',str(args.run/'cpu.perf.data')]
        with subprocess.Popen(command,stdout=subprocess.PIPE,text=True) as process:
            result=analyze(record,log,process.stdout)
            if process.wait()!=0:raise RuntimeError('perf script failed')
        result['decode_command']=command
    output=args.output or args.run/'cpu-analysis.json';output.write_text(json.dumps(result,indent=2)+'\n');print(output)

if __name__=='__main__':main()
