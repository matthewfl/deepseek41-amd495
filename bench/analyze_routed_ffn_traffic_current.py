#!/usr/bin/env python3
"""Offline bulk-FFN logical payload ledger. Never equate it with cache/DDR bytes."""
import argparse, collections, csv, hashlib, json, pathlib, re, subprocess
D,H,E,R=5120,2304,384,6

def sha(p):
    h=hashlib.sha256()
    with open(p,'rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):h.update(b)
    return h.hexdigest()

def kind(name):
    if 'ds41_bulk_input(' in name:return 'input'
    if 'ds41_bulk_combine(' in name:return 'combine'
    if 'ds41_bulk_native_hidden(' in name:return 'native_hidden'
    if 'mmb_build_desc2(' in name:return 'descriptors'
    if 'mm_ids_helper<' in name:return 'grouping'
    for tag,fam in [('mmb_routed_glu_kernel','compact_gu'),('mmb_routed_kernel','compact_down'),('ds41_bulk_native_gate_up','native_gu'),('ds41_bulk_native_project','native_down')]:
        m=re.search(tag+r'<([^>]+)>',name)
        if m:
            t=m[1].split(', ')
            bn=int(t[1] if tag in ('mmb_routed_glu_kernel','mmb_routed_kernel','ds41_bulk_native_project') else t[0])
            return fam+('_big' if bn==128 else '_small' if bn==64 else '_UNSUPPORTED')
    return None

def roster(j):
    """Exact mathematical payloads conditional on valid complete expert payloads.
    Counts repeated M-tile activation reads; weight term is unique encoded bytes/N tile,
    not emitted load-request bytes (header/code duplication and tables are excluded).
    """
    assert j['experts']==E and j['routes']==R and j['threshold']==65
    assert len(j['expert_counts'])==E and len(j['formats'])==E
    assert all(isinstance(q,int) and q>=0 for q in j['expert_counts'])
    assert sum(j['expert_counts'])==j['tokens']*R==j['total_routes']
    out=collections.defaultdict(collections.Counter)
    for q,f in zip(j['expert_counts'],j['formats']):
        assert f in (4,16)
        if not q:continue
        b=128 if q>=65 else 64;n=(q+b-1)//b;p=16*((q+15)//16)
        gu='compact_gu' if f==16 else 'native_gu';dn='compact_down' if f==16 else 'native_down'
        bm=128 if f==16 and b==128 else 64
        wg=2*H*D*66//256 if f==16 else 2*H*D*17//32
        wd=D*H*84//256 if f==16 else D*H*17//32
        out[gu].update(read_weight_unique_payload_per_Ntile=wg*n,read_activation_M_retiled=2*D*q*(H//bm),write_hidden=2*H*q,useful_flops=4*D*H*q,issued_flops=4*D*H*p,query_tiles=n,valid_routes=q)
        out[dn].update(read_weight_unique_payload_per_Ntile=wd*n,read_hidden_M_retiled=2*H*q*(D//(128 if f==16 else 64)),write_routed=4*D*q,useful_flops=2*D*H*q,issued_flops=2*D*H*p,query_tiles=n,valid_routes=q)
        if f==4:out['native_hidden'].update(read_hidden=2*H*q,write_hidden=2*H*q)
    t=j['tokens'];q=t*R
    out['input'].update(read_input=4*D*t,write_two_inputs=4*D*t)
    out['combine'].update(read_routed=4*D*q,read_shared=4*D*t,write_output=4*D*t)
    return {k:dict(v) for k,v in out.items()}

def run(a):
    root=a.artifact.resolve();analysis=json.loads((root/'analysis.json').read_text())
    lo,hi=analysis['begin_ns'],analysis['end_ns'];trace=next((root/'sdk').glob('*kernel_trace.csv'))
    chosen=[]
    for x in csv.DictReader(trace.open()):
        k=kind(x['Kernel_Name']);s=int(x['Start_Timestamp']);e=int(x['End_Timestamp'])
        if k and s>=lo and e<=hi:chosen.append((int(x['Dispatch_Id']),k,x))
    chosen.sort(key=lambda z:z[0]) # SDK CSV is NOT dispatch ordered
    groups=[];current=[]
    for item in chosen:
        if item[1]=='input':
            if current:groups.append(current)
            current=[]
        if current or item[1]=='input':current.append(item)
    if current:groups.append(current)
    expected={'input','grouping','descriptors','native_hidden','combine'}|{f+'_'+c for f in ['compact_gu','compact_down','native_gu','native_down'] for c in ['big','small']}
    fam=collections.defaultdict(lambda:{'dispatches':0,'duration_ns':0,'grids':collections.Counter()})
    ops=[];errors=[];total_t=0
    for g in groups:
        ks=[z[1] for z in g]
        if len(g)!=13 or set(ks)!=expected:
            errors.append({'first_dispatch':g[0][0],'error':'incomplete/unsupported bulk group','kinds':ks});continue
        assert len({(z[2]['Agent_Id'],z[2]['Stream_Id']) for z in g})==1
        x=g[0][2];gx=int(x['Grid_Size_X']);assert gx%D==0
        t=gx//D;rows=t*R;big=rows//128+E+1;small=E*2+1
        for ident,k,x in g:
            wg=int(x['Workgroup_Size_X']);xx=int(x['Grid_Size_X']);yy=int(x['Grid_Size_Y'])
            assert wg in (32,256,1024) and int(x['Grid_Size_Z'])==1
            if k in ('input','combine'):assert xx==D*t and yy==1
            elif k=='native_hidden':assert xx==rows*H and yy==1
            elif k.endswith(('_big','_small')):
                if k.startswith('compact_gu'):assert ', 48, true>' in x['Kernel_Name']
                if k.startswith('compact_down'):assert ', 42, false>' in x['Kernel_Name']
                bm=128 if k.startswith('compact_down') or k=='compact_gu_big' else 64
                m=H if '_gu_' in k else D
                assert xx==m//bm*wg and yy==(big if k.endswith('_big') else small)
            z=fam[k];z['dispatches']+=1;z['duration_ns']+=int(x['End_Timestamp'])-int(x['Start_Timestamp'])
            z['grids'][f'{xx},{yy},{wg}']+=1
        total_t+=t
        ops.append({'input_dispatch':g[0][0],'tokens':t,'nominal_routes':rows})
    if errors:raise ValueError(errors[:3])
    fixed={'input':{'read_bytes':4*D*total_t,'write_bytes':4*D*total_t},'combine':{'read_shared_bytes':4*D*total_t,'write_output_bytes':4*D*total_t,'read_routed_bytes':None}}
    nr=total_t*R
    # These are conditional ALL-R nominal routes: no unsupported null/invalid/zero-route exactness.
    conditional={
        'scope':'All nominal routes valid, nonzero routing weights, complete active payloads; unknown format/SMALL mix; main operands only, no metadata/table/scratch/LDS; bounds are logical payload not cache requests.',
        'nominal_routes':nr,'useful_GU_flops':4*D*H*nr,'useful_down_flops':2*D*H*nr,
        'GU_input_read_bytes':[18*2*D*nr,36*2*D*nr],
        'GU_hidden_write_bytes':2*H*nr,
        'down_hidden_read_bytes':[40*2*H*nr,80*2*H*nr],
        'down_routed_write_bytes':4*D*nr,'combine_routed_read_bytes':4*D*nr,
        'native_hidden_read_plus_write_bytes':[0,4*H*nr],
        'GU_weight_unique_payload_per_Ntile_bytes':[sum(((o['nominal_routes']+127)//128)*6082560 for o in ops),sum((o['nominal_routes']//128+E)*12533760 for o in ops)],
        'down_weight_unique_payload_per_Ntile_bytes':[sum(((o['nominal_routes']+127)//128)*3870720 for o in ops),sum((o['nominal_routes']//128+E)*6266880 for o in ops)],
        'weight_unique_payload_per_Ntile_bytes':[
            sum(((o['nominal_routes']+127)//128)*9953280 for o in ops),
            sum((o['nominal_routes']//128+E)*18800640 for o in ops)],
        'format_split':None,'per_class_exact_bytes':None}
    low=(conditional['weight_unique_payload_per_Ntile_bytes'][0]+conditional['GU_input_read_bytes'][0]+
        conditional['GU_hidden_write_bytes']+conditional['down_hidden_read_bytes'][0]+
        conditional['down_routed_write_bytes']+conditional['combine_routed_read_bytes']+16*D*total_t)
    high=(conditional['weight_unique_payload_per_Ntile_bytes'][1]+conditional['GU_input_read_bytes'][1]+
        conditional['GU_hidden_write_bytes']+conditional['down_hidden_read_bytes'][1]+
        conditional['down_routed_write_bytes']+conditional['combine_routed_read_bytes']+
        conditional['native_hidden_read_plus_write_bytes'][1]+16*D*total_t)
    useful=conditional['useful_GU_flops']+conditional['useful_down_flops']
    conditional['main_payload_total_bytes']=[low,high]
    conditional['main_payload_bytes_per_useful_route']=[low/nr,high/nr]
    conditional['main_payload_bytes_per_token_layer']=[low/total_t,high/total_t]
    conditional['useful_FLOPs_per_logical_main_payload_byte']=[useful/high,useful/low]
    result={'scope':'Full retained traced bulk graph census; current logical-payload formulas. Not latest untraced macro timing, not physical DDR/cache requests.',
        'artifact':str(root),'hashes':{str(p):sha(p) for p in [trace,root/'analysis.json',root/'snapshot-receipt.json']},
        'snapshot':json.loads((root/'snapshot-receipt.json').read_text()),
        'begin_ns':lo,'end_ns':hi,'http_wall_seconds':analysis['wall_s'],'valid_bulk_operators':len(ops),'token_layer_rows':total_t,
        'fixed_payload':fixed,'conditional_full_run':conditional,'families':dict(fam),
        'missing':['Per-op bounds[385] and leased formats[384] are absent; capacity grid cannot identify active descriptors or zero-math wrongformat/sentinel CTAs.',
        'Per-op valid payload presence and route weight zero/invalid membership needed for exact conditional short circuits.',
        'Grouping/descriptor/route metadata, global grid/sign lookup, replicated source load instructions, LDS and compiler scratch not counted as main operand payload.',
        'No source-payload byte rate is reported for matrix families without matched per-call bytes. No histogram sample is applied across the run.'],
        'operators':ops}
    revision=result['snapshot']['runtime_production_commit']
    result['frozen_source_hashes']={}
    for rel in ['runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu','runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb-ds41-bulk.cuh','runtime/deps/llama.cpp/ggml/src/ggml-ds41-bulk.h']:
        data=subprocess.check_output(['git','-C',str(a.source_root),'show',revision+':'+rel])
        result['frozen_source_hashes'][rel]=hashlib.sha256(data).hexdigest()
    result['aggregate_stages']={}
    for stage,flops in [('gu',conditional['useful_GU_flops']),('down',conditional['useful_down_flops'])]:
        sec=sum(z['duration_ns'] for k,z in fam.items() if '_'+stage+'_' in k)*1e-9
        weight=conditional[('GU' if stage=='gu' else 'down')+'_weight_unique_payload_per_Ntile_bytes']
        operand=conditional['GU_input_read_bytes' if stage=='gu' else 'down_hidden_read_bytes']
        write=conditional['GU_hidden_write_bytes' if stage=='gu' else 'down_routed_write_bytes']
        b=[weight[i]+operand[i]+write for i in (0,1)]
        result['aggregate_stages'][stage]={'seconds':sec,'conditional_useful_flops':flops,'conditional_useful_TF_per_s':flops/sec/1e12,'conditional_main_payload_bytes':b,'conditional_logical_GB_per_s':[v/sec/1e9 for v in b],'conditional_FLOPs_per_logical_payload_byte':[flops/b[1],flops/b[0]]}
    for k,z in result['families'].items():
        z['grids']=dict(z['grids']);z['seconds']=z['duration_ns']*1e-9
        if k in fixed:
            b=sum(v for v in fixed[k].values() if v is not None)
            z['known_partial_payload_bytes' if k=='combine' else 'known_payload_bytes']=b;z['partial_payload_GB_per_s' if k=='combine' else 'known_payload_GB_per_s']=b/z['duration_ns']
    if a.histograms:
        sums=collections.defaultdict(collections.Counter);hashes={};n=0
        for p in sorted(a.histograms.glob('*.json')):
            j=json.loads(p.read_text());v=roster(j);n+=1;hashes[p.name]=sha(p)
            for k,z in v.items():sums[k].update(z)
        for z in sums.values():
            rb=sum(v for k,v in z.items() if k.startswith('read_'))
            wb=sum(v for k,v in z.items() if k.startswith('write_'))
            z['main_read_bytes']=rb;z['main_write_bytes']=wb
            if z.get('valid_routes'):z['main_bytes_per_useful_route']=(rb+wb)/z['valid_routes']
            if z.get('useful_flops'):z['useful_FLOPs_per_logical_main_payload_byte']=z['useful_flops']/(rb+wb)
        result['separate_selected_histograms']={'files':n,'hashes':hashes,'totals':{k:dict(v) for k,v in sums.items()},'scope':'Different diagnostic run; selected bands only. No matching durations; NOT used to extrapolate full traced bytes. Weight terms unique encoded payload per Ntile, not literal emitted load requests.'}
    a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps({'operators':len(ops),'token_layer_rows':total_t,'families':{k:{q:v for q,v in z.items() if q not in ('grids',)} for k,z in result['families'].items()}},indent=2))

def selftest():
    j={'experts':E,'routes':R,'threshold':65,'tokens':64,'total_routes':384,'expert_counts':[128,64,192]+[0]*(E-3),'formats':[16,16,4]+[16]*(E-3)}
    v=roster(j)
    assert v['compact_gu']['valid_routes']==192 and v['native_gu']['query_tiles']==2
    assert v['compact_gu']['read_activation_M_retiled']==2*D*(128*18+64*36)
    assert v['compact_down']['read_hidden_M_retiled']==2*H*192*40
    assert v['native_down']['read_hidden_M_retiled']==2*H*192*80
    assert kind('void mmb_routed_kernel<128, 64, 32, 32, 42, false>()')=='compact_down_small'
    print('SELFTEST PASS')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path,nargs='?');p.add_argument('--output',type=pathlib.Path);p.add_argument('--histograms',type=pathlib.Path);p.add_argument('--source-root',type=pathlib.Path,default=pathlib.Path(__file__).resolve().parents[1]);p.add_argument('--selftest',action='store_true');a=p.parse_args()
    if a.selftest:selftest()
    else:
        if not a.artifact or not a.output:p.error('artifact and --output required')
        run(a)
