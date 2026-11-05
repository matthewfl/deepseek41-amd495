#!/usr/bin/env python3
"""Offline SDK cohort scopes; no added instrumentation or device interaction."""
import argparse,bisect,collections,csv,heapq,json,re
from pathlib import Path


def union_ns(intervals):
    total=0;end=-1
    for a,b in sorted(intervals):
        if b>end:total+=b-max(a,end);end=b
    return total


def classify(name):
    for pattern,label in [
        (r'mmb_routed_glu_kernel','compact_GU'),(r'mmb_routed_kernel','compact_down'),
        (r'native_gate_up|native_project|native_hidden','native_FFN'),
        (r'ds4_prefill_two_pass::.*pack_q','attention_Qpack'),
        (r'ds4_prefill_two_pass::.*qk','attention_QK'),
        (r'ds4_prefill_two_pass::.*softmax','attention_softmax'),
        (r'ds4_prefill_two_pass::.*pv','attention_PV'),
        (r'flash_attn|indexed_attn','attention_other'),(r'indexer','indexer'),
        (r'top_k|topk','selection'),(r'Cijk_|Tensile|gemm','dense_GEMM'),
        (r'dequant|quantize|convert|cast','conversion'),(r'copy|cpy|fill','copy_fill'),
        (r'hc_|hc_boundary|stagger','hyperconnections'),(r'rope','rope')]:
        if re.search(pattern,name,re.I):return label
    return 'other'


def exclusive_segments(ranges):
    """Innermost cohort range wins; parent layer owns only its uncovered pieces."""
    events=[]
    for i,r in enumerate(ranges):
        events.extend([(r['a'],1,i),(r['b'],0,i)])
    events.sort();active=set();heap=[];result=[];previous=None
    for t,kind,i in events:
        while heap and heap[0][1] not in active:heapq.heappop(heap)
        if previous is not None and t>previous and heap:
            r=ranges[heap[0][1]]
            result.append((previous,t,r))
        if kind:
            active.add(i);r=ranges[i]
            heapq.heappush(heap,(r['b']-r['a'],i))
        else:active.discard(i)
        previous=t
    return result


def analyze(directory):
    p=Path(directory)
    before=json.loads((p/'query-clock-before.json').read_text())
    after=json.loads((p/'query-clock-after.json').read_text())
    offset=(before['offset_ns']+after['offset_ns'])//2
    uncertainty=max(before['error_ns'],after['error_ns'])+abs(after['offset_ns']-before['offset_ns'])//2
    streams=[json.loads(f.read_text()) for f in sorted((p/'control16k').glob('stream-*.json'))]
    if len(streams)!=4:raise ValueError('requires four completed request records')
    a=int(min(s['request_started_monotonic'] for s in streams)*1e9)+offset
    b=int(max(s['request_started_monotonic']+s['time_to_first_token_s'] for s in streams)*1e9)+offset
    marker=next((p/'sdk').glob('*_marker_api_trace.csv'))
    kernel=next((p/'sdk').glob('*_kernel_trace.csv'))
    grouped=collections.defaultdict(list);polls=collections.defaultdict(list);ready=collections.defaultdict(list)
    scope_counts=collections.Counter()
    with marker.open() as f:
        for row in csv.DictReader(f):
            name=row['Function'];scope=name.split(' ',1)[0]
            if not scope.startswith('ds4.cohort.'):continue
            x=max(a,int(row['Start_Timestamp']));y=min(b,int(row['End_Timestamp']))
            if y<=x:continue
            fields=dict(re.findall(r'(\w+)=([^\s]+)',name))
            r={'a':x,'b':y,'phase':scope.removeprefix('ds4.cohort.'),
               'layer':int(fields.get('layer_begin',-1)), 'band':int(fields.get('work_id',-1)),
               'rows':int(fields.get('tokens',-1)),'member':int(fields.get('expert',-1))}
            key=(r['band'],r['layer'])
            if r['phase']=='engram_not_ready':polls[key].append(x)
            elif r['phase']=='layer':ready[key].append(x)
            grouped[row['Thread_Id']].append(r);scope_counts[r['phase']]+=1
    if not scope_counts['layer']:raise ValueError('no compiled cohort layer scopes found')
    segments={t:exclusive_segments(v) for t,v in grouped.items()}
    starts={t:[x for x,_,_ in v] for t,v in segments.items()}
    stats={};families=collections.defaultdict(list);all_kernels=[];unassigned=[];crossing=0
    def bucket(r):
        key=(r['phase'],r['layer'],r['band'],r['member'],r['rows'])
        return stats.setdefault(key,{'host_exclusive_ns':0,'gpu':[],'pieces':0,'families':collections.defaultdict(list)})
    for v in segments.values():
        for x,y,r in v:bucket(r)['host_exclusive_ns']+=y-x
    with kernel.open() as f:
        for row in csv.DictReader(f):
            x=max(a,int(row['Start_Timestamp']));y=min(b,int(row['End_Timestamp']))
            if y<=x:continue
            family=classify(row['Kernel_Name']);all_kernels.append((x,y));families[family].append((x,y))
            v=segments.get(row['Thread_Id'],[]);ss=starts.get(row['Thread_Id'],[])
            i=max(0,bisect.bisect_right(ss,x)-1);assigned=[];pieces=0
            while i<len(v) and v[i][0]<y:
                lo,hi,r=v[i];lo=max(lo,x);hi=min(hi,y)
                if lo<hi:
                    z=bucket(r);z['gpu'].append((lo,hi));z['families'][family].append((lo,hi));z['pieces']+=1
                    assigned.append((lo,hi));pieces+=1
                i+=1
            if pieces>1:crossing+=1
            # Unassigned portions are retained rather than forced into nearest scope.
            cursor=x
            for lo,hi in assigned:
                if cursor<lo:unassigned.append((cursor,lo))
                cursor=max(cursor,hi)
            if cursor<y:unassigned.append((cursor,y))
    rows=[]
    for key,z in sorted(stats.items()):
        phase,layer,band,member,n=key
        rows.append(dict(phase=phase,layer=layer,band=band,member=member,rows=n,
            host_exclusive_ns=z['host_exclusive_ns'],gpu_interval_union_ns=union_ns(z['gpu']),
            gpu_summed_ns=sum(y-x for x,y in z['gpu']),kernel_pieces=z['pieces'],
            families={f:union_ns(v) for f,v in z['families'].items()}))
    phase_totals={}
    for key,z in stats.items():
        target=phase_totals.setdefault(key[0],{'host_exclusive_ns':0,'gpu':[]})
        target['host_exclusive_ns']+=z['host_exclusive_ns'];target['gpu'].extend(z['gpu'])
    phase_totals={k:{'host_exclusive_ns':v['host_exclusive_ns'],
        'gpu_interval_union_ns':union_ns(v['gpu'])} for k,v in phase_totals.items()}
    waits=[]
    for key,v in sorted(polls.items()):
        following=[t for t in ready.get(key,[]) if t>=min(v)]
        waits.append(dict(band=key[0],layer=key[1],poll_count=len(v),
            first_poll_to_ready_upper_bound_ns=min(following)-min(v) if following else None,
            status='ready_seen' if following else 'no_ready_marker_in_window'))
    return {'scope':'cohort phase attribution from existing host ranges and SDK kernel timestamps',
        'clock':{'sdk':'CLOCK_BOOTTIME (prior SDK source calibration)','query':'CLOCK_MONOTONIC',
                 'offset_ns':offset,'boundary_uncertainty_ns':uncertainty},
        'begin_ns':a,'end_ns':b,'wall_ns':b-a,'scope_counts':dict(scope_counts),
        'gpu_union_ns':union_ns(all_kernels),'unassigned_gpu_union_ns':union_ns(unassigned),
        'kernels_split_at_host_boundaries':crossing,'family_gpu_unions_ns':{f:union_ns(v) for f,v in families.items()},
        'phase_totals':phase_totals,'phase_layer_band':rows,'engram_readiness':waits,
        'limitations':['Innermost cohort scope owns each host interval; nested layer totals are not added.',
            'GPU kernel pieces join by dispatch Thread_Id and temporal overlap, not dependency/correlation edges.',
            'Host range duration includes existing synchronization; it is not exclusive CPU execution.',
            'Kernel launches finishing outside their host range remain unassigned; no nearest-range guess.',
            'Per-family/per-scope GPU unions may overlap across threads/queues; do not sum into total wall.',
            'First poll-to-ready is an upper bound including scheduler delay, not measured disk IO.',
            'Allocation scope includes graph planning/provider overhead; it is not a syscall allocation trace.']}


def main():
    parser=argparse.ArgumentParser();parser.add_argument('directory',type=Path)
    parser.add_argument('--output',type=Path);args=parser.parse_args()
    value=analyze(args.directory)
    output=args.output or args.directory/'phase-analysis.json'
    output.write_text(json.dumps(value,indent=2)+'\n');print(output)

if __name__=='__main__':main()
