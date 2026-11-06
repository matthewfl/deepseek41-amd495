#!/usr/bin/env python3
"""Offline HTTP-clipped band/phase/family unions; never run on a live trace.

Kernel rows/pieces spill to SQLite. GPU interval presence is not hardware busy,
critical path, or an estimate of unavoidable work. No fixed layer/row count.
"""
import argparse,bisect,collections,csv,heapq,json,pathlib,re,sqlite3,tempfile
PHASES={'layer':0,'prepare_member':1,'packed_build':1,'packed_allocate':1,'packed_compute':1,'finish_member':1,'packed_retire':1,'engram_not_ready':2}
RULES=[('compact_GU',r'mmb_routed_glu_kernel'),('compact_down',r'mmb_routed_kernel'),('native_FFN',r'native_gate_up|native_project|native_hidden'),('attention_Qpack',r'ds4_prefill_two_pass::.*pack'),('attention_QK',r'ds4_prefill_two_pass::.*qk'),('attention_softmax',r'ds4_prefill_two_pass::.*softmax'),('attention_PV',r'ds4_prefill_two_pass::.*pv'),('attention_inverseRoPE',r'ds41_prefill_fused64::inverse_rope'),('attention_fused',r'ds41_prefill_fused64::kernel'),('attention_other',r'flash_attn|indexed_attn'),('indexer',r'indexer'),('selection',r'top_k|topk'),('hyperconnections',r'hc_|hc_boundary|stagger'),('dense_GEMM',r'Cijk_|Tensile|gemm'),('conversion',r'dequant|quantize|convert|cast'),('copy_fill',r'copy|cpy|fill|concat_outer1_uint4'),('normalization',r'rms_norm|layer_norm'),('rope',r'rope')]
PATTERNS=[(n,re.compile(r,re.I)) for n,r in RULES]
def family(name):
    for n,r in PATTERNS:
        if r.search(name):return n
    return 'other_unclassified'
def readcsv(path):
    with path.open(newline='') as f:
        reader=csv.DictReader(f)
        for r in reader:
            if None in r or any(v is None for v in r.values()):raise ValueError('malformed CSV '+str(path))
            s,e=int(r['Start_Timestamp']),int(r['End_Timestamp'])
            if e<s:raise ValueError('negative CSV interval')
            yield s,e,r

def partitions(markers,start,end):
    """Disjoint host clock attribution, including gaps within actual band spans."""
    envelopes={}
    for m in markers:
        b=m['band'];old=envelopes.setdefault(b,[m['s'],m['e']]);old[0]=min(old[0],m['s']);old[1]=max(old[1],m['e'])
    allmarkers=list(markers)+[{'s':s,'e':e,'phase':'band_gap','rank':-1,'band':b,'layer':-1,'member':-1} for b,(s,e) in envelopes.items()]
    events=[]
    for i,m in enumerate(allmarkers):
        s,e=max(start,m['s']),min(end,m['e'])
        if s<e:events.extend([(s,1,i),(e,0,i)])
    events.sort();active=set();heap=[];out=[];ties=0;cursor=start;i=0
    while i<len(events):
        t=events[i][0]
        while heap and heap[0][2] not in active:heapq.heappop(heap)
        if cursor<t:
            m=allmarkers[heap[0][2]] if heap else {'phase':'unassigned','band':-1,'layer':-1,'member':-1}
            out.append((cursor,t,m['phase'],m['band'],m['layer'],m['member']))
        while i<len(events) and events[i][0]==t:
            _,add,n=events[i]
            if add:active.add(n);heapq.heappush(heap,(-allmarkers[n]['rank'],-allmarkers[n]['s'],n))
            else:active.discard(n)
            i+=1
        # Equal-rank overlapping leaf scopes indicate attribution ambiguity.
        leaves=[allmarkers[n] for n in active if allmarkers[n]['rank']>=1]
        if len(leaves)>1:ties+=1
        cursor=t
    if cursor<end:out.append((cursor,end,'unassigned',-1,-1,-1))
    assert sum(e-s for s,e,*_ in out)==end-start
    return out,envelopes,ties

class Unions:
    def __init__(self):self.state={}
    def add(self,key,s,e):
        z=self.state.get(key)
        if z is None:self.state[key]=[s,e,0];return
        if s<z[0]:raise ValueError('unsorted union input')
        if s<=z[1]:z[1]=max(z[1],e)
        else:z[2]+=z[1]-z[0];z[0],z[1]=s,e
    def totals(self):return {k:v[2]+v[1]-v[0] for k,v in self.state.items()}

def selftest():
    m=[dict(s=10,e=80,phase='layer',rank=0,band=0,layer=3,member=-1),dict(s=20,e=40,phase='prepare_member',rank=1,band=0,layer=3,member=0),dict(s=50,e=70,phase='packed_compute',rank=1,band=0,layer=3,member=-1)]
    parts,_,ties=partitions(m,0,100);assert ties==0
    expected=[(0,10,'unassigned'),(10,20,'layer'),(20,40,'prepare_member'),(40,50,'layer'),(50,70,'packed_compute'),(70,80,'layer'),(80,100,'unassigned')]
    assert [(s,e,p) for s,e,p,*_ in parts]==expected
    u=Unions();u.add('a',1,5);u.add('a',3,8);u.add('a',10,12);assert u.totals()['a']==9
    # End-to-end tiny disk-backed closure: overlapping families, a kernel
    # crossing three phases, an absent requested band, and GPU outside markers.
    from types import SimpleNamespace
    with tempfile.TemporaryDirectory() as tmp:
        root=pathlib.Path(tmp);(root/'sdk').mkdir();(root/'control128k').mkdir()
        for n in ['launcher-result.json','control-result.json']:(root/n).write_text('{"returncode":0}')
        for n in ['query-clock-before.json','query-clock-after.json']:(root/n).write_text('{"offset_ns":0,"error_ns":0}')
        for i in range(4):(root/'control128k'/f'stream-{i}.json').write_text(json.dumps({'request_started_monotonic':0,'time_to_first_token_s':1e-7}))
        with (root/'sdk/test_marker_api_trace.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['Function','Start_Timestamp','End_Timestamp','Thread_Id'])
            for x in m+[dict(s=80,e=90,phase='layer',rank=0,band=65536,layer=7,member=-1)]:w.writerow([f"ds4.cohort.{x['phase']} work_id={x['band']} layer_begin={x['layer']} tokens=2048 expert={x['member']}",x['s'],x['e'],42])
        with (root/'sdk/test_kernel_trace.csv').open('w',newline='') as f:
            w=csv.writer(f);w.writerow(['Kernel_Name','Start_Timestamp','End_Timestamp'])
            w.writerows([['mmb_routed_glu_kernel',15,55],['Tensile_gemm',30,60],['copy',82,88],['fill',95,99]])
        result=root/'result.json';run(SimpleNamespace(artifact=root,output=result,control='control128k',positions=[0,65536,126976],allow_incomplete=False))
        j=json.loads(result.read_text());assert j['gpu_union_ns']==55 and j['closure']['family_overlap_ns']==25 and j['closure']['unassigned_gpu_ns']==4
        assert j['cohort_marker_hostthreads']=={'42':4}
        assert j['bands']['0']['observed_layers']==[3] and j['requested_band_summary']['126976']['missing']
        # A second GPU-owner hostthread must not silently steal attribution.
        marker=next((root/'sdk').glob('*marker_api_trace.csv'))
        with marker.open('a',newline='') as f:
            csv.writer(f).writerow(['ds4.cohort.prepare_member work_id=0 layer_begin=3 tokens=2048 expert=1',25,35,99])
        try:run(SimpleNamespace(artifact=root,output=result,control='control128k',positions=[0],allow_incomplete=False))
        except ValueError as e:assert 'multiple cohort marker hostthreads' in str(e)
        else:raise AssertionError('cross-thread scopes accepted without launch correlation')
    print('SELFTEST nested/gap/overlap + full CSV/SQLite closure PASS')

def run(a):
    root=a.artifact.resolve()
    if not a.allow_incomplete:
        for n in ['launcher-result.json','control-result.json']:
            q=root/n
            if not q.exists():raise ValueError('refuse live/incomplete run: missing '+n)
            if json.loads(q.read_text()).get('returncode')!=0:raise ValueError('nonzero terminal receipt '+n)
    control=root/a.control
    streams=[json.loads(q.read_text()) for q in sorted(control.glob('stream-*.json'))]
    if not streams:raise ValueError('missing HTTP stream results')
    calibrations=[json.loads((root/n).read_text()) for n in ['query-clock-before.json','query-clock-after.json']]
    offset=sum(c['offset_ns'] for c in calibrations)//2
    uncertainty=max(c['error_ns'] for c in calibrations)+abs(calibrations[1]['offset_ns']-calibrations[0]['offset_ns'])//2
    start=int(min(s['request_started_monotonic'] for s in streams)*1e9)+offset
    end=int(max(s['request_started_monotonic']+s['time_to_first_token_s'] for s in streams)*1e9)+offset
    markers=[];marker_threads=collections.Counter();counts=collections.Counter();layers=collections.defaultdict(set);tokens=collections.Counter();members=collections.defaultdict(set);clipped=0
    for s,e,r in readcsv(next((root/'sdk').glob('*marker_api_trace.csv'))):
        name=r['Function'];match=re.match(r'ds4\.cohort\.([a-z_]+)(?: |$)',name)
        if not match or match[1] not in PHASES or e<=start or s>=end:continue
        d={k:int(v) for k,v in re.findall(r'\b(work_id|layer_begin|tokens|expert)=(-?\d+)',name)}
        if 'work_id' not in d:raise ValueError('cohort marker lacks absolute band work_id')
        # Temporal attribution is valid only for one serialized cohort owner.
        # Different hostthreads cannot be merged by rank/latest-start without
        # launch-correlation; fail closed instead of inventing ownership.
        thread=r.get('Thread_Id',r.get('Thread_ID'))
        if thread is None:raise ValueError('cohort marker lacks host Thread_Id')
        marker_threads[str(thread)]+=1
        phase=match[1];b=d['work_id'];l=d.get('layer_begin',-1);member=d.get('expert',-1)
        markers.append({'s':max(s,start),'e':min(e,end),'phase':phase,'rank':PHASES[phase],'band':b,'layer':l,'member':member})
        clipped+=int(s<start or e>end);counts[(b,phase)]+=1;tokens[(b,phase,d.get('tokens',-1))]+=1
        if phase=='layer':layers[b].add(l)
        if phase=='prepare_member' and member>=0:members[b].add(member)
    if not markers:raise ValueError('no cohort markers in HTTP window')
    if len(marker_threads)!=1:raise ValueError('multiple cohort marker hostthreads: temporal attribution requires launch-correlation '+str(dict(marker_threads)))
    parts,envelopes,ties=partitions(markers,start,end);starts=[x[0] for x in parts];host=collections.Counter()
    for s,e,phase,b,_,_ in parts:
        for key in [('whole',),('phase',phase),('band',b),('bandphase',b,phase)]:host[key]+=e-s
    # Sorted disk-backed intervals avoid million-row Python objects.
    a.output.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='prefill-band-',dir=str(a.output.parent)) as tmp:
        db=sqlite3.connect(str(pathlib.Path(tmp)/'intervals.sqlite'));db.execute('pragma temp_store=FILE');db.execute('create table kernels(s integer,e integer,f text,id integer)');batch=[];kernelcount=0
        for s,e,r in readcsv(next((root/'sdk').glob('*kernel_trace.csv'))):
            s,e=max(s,start),min(e,end)
            if s>=e:continue
            batch.append((s,e,family(r['Kernel_Name']),kernelcount));kernelcount+=1
            if len(batch)>=4096:db.executemany('insert into kernels values(?,?,?,?)',batch);batch=[]
        db.executemany('insert into kernels values(?,?,?,?)',batch);db.commit();db.execute('create table pieces(s integer,e integer,f text,p text,b integer,l integer,k integer)');batch=[];splitkernels=0
        for s,e,f,k in db.execute('select * from kernels order by s,e'):
            i=max(0,bisect.bisect_right(starts,s)-1);n=0
            while i<len(parts) and parts[i][0]<e:
                ps,pe,phase,b,layer,_=parts[i];left,right=max(s,ps),min(e,pe)
                if left<right:batch.append((left,right,f,phase,b,layer,k));n+=1
                i+=1
            splitkernels+=int(n>1)
            if len(batch)>=4096:db.executemany('insert into pieces values(?,?,?,?,?,?,?)',batch);batch=[]
        db.executemany('insert into pieces values(?,?,?,?,?,?,?)',batch);db.commit();u=Unions();sums=collections.Counter()
        for s,e,f,phase,b,l,k in db.execute('select * from pieces order by s,e'):
            for key in [('whole',),('family',f),('phase',phase),('band',b),('bandfamily',b,f),('bandphase',b,phase),('bandlayer',b,l)]:u.add(key,s,e);sums[key]+=e-s
        gpu=u.totals()
    def metric(key):return {'host_exclusive_ns':host.get(key,0),'gpu_union_ns':gpu.get(key,0),'gpu_summed_ns':sums.get(key,0)}
    phases={p:metric(('phase',p)) for p in sorted({k[1] for k in host if k[0]=='phase'})}
    bands={}
    for b in sorted(envelopes):
        s,e=envelopes[b];bands[str(b)]={'scope_begin_ns':s,'scope_end_ns':e,'observed_layers':sorted(layers[b]),'observed_prepare_members':sorted(members[b]),'phase_marker_counts':{p:n for (bb,p),n in counts.items() if bb==b},'marker_token_histograms':{p:{str(t):n for (bb,pp,t),n in tokens.items() if bb==b and pp==p} for bb,p in counts if bb==b},'metrics':metric(('band',b)),'phases':{p:metric(('bandphase',b,p)) for bb,p in counts if bb==b},'families':{k[2]:metric(k) for k in gpu if k[0]=='bandfamily' and k[1]==b},'layer_gpu_union_ns':{str(k[2]):v for k,v in gpu.items() if k[0]=='bandlayer' and k[1]==b}}
        bands[str(b)]['phases'].update({p:metric(('bandphase',b,p)) for p in ['layer','band_gap']})
    phase_gpu=sum(v['gpu_union_ns'] for v in phases.values());band_gpu=sum(v for k,v in gpu.items() if k[0]=='band');globalgpu=gpu.get(('whole',),0)
    result={'scope':'actual HTTP-clipped complete profile; absolute bands from markers, no fixed layer/effective-row assumption','artifact':str(root),'http_streams':len(streams),'cohort_marker_hostthreads':dict(marker_threads),'begin_ns':start,'end_ns':end,'wall_ns':end-start,'clock_offset_ns':offset,'clock_uncertainty_ns':uncertainty,'kernel_count':kernelcount,'gpu_union_ns':globalgpu,'outside_gpu_union_ns':end-start-globalgpu,'families':{k[1]:metric(k) for k in gpu if k[0]=='family'},'phases':phases,'bands':bands,'requested_band_summary':{str(b):bands.get(str(b),{'missing':True}) for b in a.positions},'closure':{'host_partition_minus_http_ns':sum(v['host_exclusive_ns'] for v in phases.values())-(end-start),'phase_gpu_minus_whole_ns':phase_gpu-globalgpu,'band_gpu_minus_whole_ns':band_gpu-globalgpu,'family_overlap_ns':sum(v for k,v in gpu.items() if k[0]=='family')-globalgpu,'same_rank_leaf_overlap_events':ties,'markers_clipped_to_HTTP':clipped,'kernels_split_at_phase_boundaries':splitkernels,'unassigned_gpu_ns':gpu.get(('phase','unassigned'),0)},'limitations':['GPU interval unions are not matrix utilization or critical path.','Family unions can overlap; phase/band closure uses disjoint temporal partitions.','Phase assignment follows temporal marker intersections on one verified hostthread, not kernel-launch correlation. Asynchronous kernels crossing phases are split by time; no launch ownership or critical-path claim.','Band token metadata is not effective FFN row count; do not multiply by40layers or4members.','No per-band route histogram, active-version payload identity or useful/issued FLOPs is exported by this profile.','A missing early/middle/late band is reported, never interpolated.','Native/compact families are name-based; output-A/dense roles need source/shape correlation.','Profiled HTTP throughput includes profiler effects; no causal speedup relative to an unprofiled historical binary.']}
    if any(result['closure'][k] for k in ['host_partition_minus_http_ns','phase_gpu_minus_whole_ns','band_gpu_minus_whole_ns']):raise ValueError('interval closure failed')
    if (root/'snapshot-receipt.json').exists():result['runtime_snapshot_receipt']=json.loads((root/'snapshot-receipt.json').read_text())
    if (control/'summary.json').exists():result['reported_aggregate_fresh_prefill_tokens_per_s']=json.loads((control/'summary.json').read_text()).get('aggregate_fresh_prefill_tokens_per_s')
    a.output.write_text(json.dumps(result,indent=2)+'\n');print(a.output)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path,nargs='?');p.add_argument('--output',type=pathlib.Path);p.add_argument('--control',default='control128k');p.add_argument('--positions',nargs='+',type=int,default=[0,65536,126976,129024]);p.add_argument('--allow-incomplete',action='store_true');p.add_argument('--selftest',action='store_true');a=p.parse_args()
    if a.selftest:selftest()
    else:
        if a.artifact is None or a.output is None:p.error('artifact and --output required')
        run(a)
