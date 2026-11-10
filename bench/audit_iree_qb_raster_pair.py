#!/usr/bin/env python3
"""Independent offline paired LLVM23 Q_B integrity and wave phase audit."""
import argparse, collections, csv, hashlib, json, pathlib, re, subprocess
import numpy as np

ap=argparse.ArgumentParser();ap.add_argument('artifact',type=pathlib.Path);args=ap.parse_args()
root=args.artifact;kernel='qb_dispatch_0_matmul_like_2048x32768x1280_bf16xbf16xf32'
sha=lambda p:hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
def stats(x):
    return {'count':len(x),'min':min(x),'median':float(np.median(x)),'p90':float(np.percentile(x,90)),'max':max(x),'mean':float(np.mean(x))} if x else None
result={'scope':'Independent CPU-only full-observed-wave audit. Same-shape warmed separate-process LLVM23 pair; raw ATT ticks, no clock normalization/global utilization/wall attribution.','arms':{}}
for arm in ['baseline','mapped']:
    p=root/f'att-{arm}-v1';capture=p/'capture';module=root/f'{arm}.hsaco'
    run=json.loads((p/'run-result.json').read_text());assert run['exit']==0 and run['reason']=='normal' and run['native_maps_pass'] and run['pins_before_after_equal'] and not run['telemetry_errors']
    plan=json.loads((p/'plan.json').read_text());assert all(sha(f)==h for f,h in plan['pins'].items())
    log=(p/'gdb.log').read_text();assert 'exited normally' in log and 'PASS IREE_QB_MODULE' in log and 'ATT_SELECTED complete matching_ordinal258' in log
    assert log.count('NUMERICAL phasebefore_timing PASS')==log.count('NUMERICAL phaseafter_timing PASS')==1
    warnings=[l for l in log.splitlines() if re.search(r'wave incomplete|trace cutoff|overflow|dropped.*trace|unsupported.*att',l,re.I)];assert not warnings
    matches=sorted([r for r in csv.DictReader((capture/'iree-qb_kernel_trace.csv').open()) if r['Kernel_Name']==kernel],key=lambda r:int(r['Dispatch_Id']));assert len(matches)==259
    uis=[d for d in capture.glob('ui_output*_dispatch_*') if d.is_dir()];assert len(uis)==1;ui=uis[0]
    dispatch=int(re.search(r'_dispatch_(\d+)',ui.name)[1]);assert dispatch==int(matches[257]['Dispatch_Id'])
    raw=list(capture.glob('*.att'));assert len(raw)==1 and raw[0].stat().st_size<67108864
    objects={int(re.search(r'id_(\d+)',f.name)[1]):f for f in capture.glob('*code_object*.out')}
    selected=[k for k,f in objects.items() if sha(f)==sha(module)];assert len(selected)==1;objectid=selected[0]
    symbols=subprocess.check_output(['/opt/rocm/lib/llvm/bin/llvm-readelf','--symbols',str(module)],text=True)
    bounds={(int(a,16),int(b)) for a,b in re.findall(r'([0-9a-f]{16})\s+(\d+)\s+FUNC\s+GLOBAL\s+PROTECTED\s+\d+\s+'+kernel+r'\b',symbols)};assert len(bounds)==1;entry,size=bounds.pop()
    code=json.loads((ui/'code.json').read_text())['code'];rows=[];excluded=[];mix=collections.Counter();sites=collections.defaultdict(list);cad=collections.defaultdict(list);frontiers=collections.defaultdict(lambda:collections.defaultdict(list))
    for f in sorted(ui.glob('se*wv*.json')):
        doc=json.loads(f.read_text());w=doc['wave'];ins=w['instructions'];ops=[code[x[4]][0] for x in ins];pcs=[code[x[4]][5] for x in ins]
        mm=[x[0]+x[2] for x,op in zip(ins,ops) if 'wmma' in op]
        checks={'entry':pcs[0]==entry,'endpgm':ops[-1]=='s_endpgm','WMMA1280':len(mm)==1280,'barriers80':sum(op.startswith('s_barrier') for op in ops)==80,
                'same_module_function':all(code[x[4]][4]==objectid and entry<=code[x[4]][5]<entry+size for x in ins),
                'known':all(op and not op.startswith(';') and 'unknown' not in op.lower() for op in ops),
                'monotonic':all(ins[j][0]<=ins[j+1][0] for j in range(len(ins)-1)),
                'monotonic_successful_issue':all(ins[j][0]+ins[j][2]<=ins[j+1][0]+ins[j+1][2] for j in range(len(ins)-1)),
                'issue_time':all(x[2]>=0 and w['begin']<=x[0]+x[2]<=w['end'] for x in ins),'scope':w['cu']==1 and w['simd']==0}
        if not all(checks.values()):excluded.append({'file':f.name,'checks':checks});continue
        assert doc['num_insts']==doc['num_stitched'] # writer sanity only, independent checks above
        stores=[x[0]+x[2] for x,op in zip(ins,ops) if op.startswith(('buffer_store','global_store','flat_store'))];assert stores
        phases={'lifetime':w['end']-w['begin'],'entry_to_first_WMMA':mm[0]-w['begin'],'first_to_last_WMMA':mm[-1]-mm[0],
                'last_WMMA_to_end':w['end']-mm[-1],'first_store_minus_last_WMMA':stores[0]-mm[-1],
                'first39_K32_first_to_last_WMMA':mm[39*32-1]-mm[0],
                'final_K32_first_to_last_WMMA':mm[-1]-mm[39*32]}
        rows.append({'file':f.name,'begin':w['begin'],'end':w['end'],**phases})
        mi=[j for j,op in enumerate(ops) if 'wmma' in op]
        for stage in range(39):
            lo=mi[32*stage+31];hi=mi[32*stage+32]
            gate=[j for j in range(lo+1,hi) if pcs[j]==0x1eb8]
            lastpub=[j for j in range(lo+1,hi) if pcs[j]==0x1f04]
            bars=[j for j in range(lo+1,hi) if ops[j].startswith('s_barrier')]
            assert len(gate)==len(lastpub)==1 and len(bars)==2
            assert pcs[bars[0]]==0x1eac and pcs[bars[1]]==(0x1f14 if stage==38 else 0x1c70)
            g=ins[gate[0]];pub=ins[lastpub[0]];bar=ins[bars[1]]
            cuts=[ins[lo][0]+ins[lo][2],g[0],g[0]+g[2],pub[0]+pub[2],bar[0]+bar[2],ins[hi][0]+ins[hi][2]]
            assert all(a<=b for a,b in zip(cuts,cuts[1:]))
            scope='final_transition' if stage==38 else 'ordinary38_transitions'
            names=['lastWMMA_to_first_VMwait_attempt','first_VMwait_preissue','first_VMwait_success_to_last_LDSstore','last_LDSstore_to_publication_barrier_issue','publication_barrier_issue_to_next_WMMA']
            spans=[b-a for a,b in zip(cuts,cuts[1:])];assert sum(spans)==mm[32*stage+32]-mm[32*stage+31]
            for name,value in zip(names,spans):frontiers[scope][name].append(value)
            frontiers[scope]['whole_frontier'].append(sum(spans))
        for j,(t,nt) in enumerate(zip(mm,mm[1:])):cad['K32_frontier' if j%32==31 else 'K16_frontier' if j%16==15 else 'within_K16'].append(nt-t)
        for x,op,pc in zip(ins,ops,pcs):
            cat='WMMA' if 'wmma' in op else 'LDS' if op.startswith('ds_') else 'VMEMload' if op.startswith(('buffer_load','global_load','flat_load')) else 'VMEMstore' if op.startswith(('buffer_store','global_store','flat_store')) else 'barrier' if 'barrier' in op else 'wait' if 'wait' in op else 'otherVALU' if op.startswith('v_') else 'SALUcontrol'
            mix[cat]+=1
            if 'wait' in op or 'barrier' in op:sites[(pc,op)].append(x[2])
    assert rows and not excluded,(arm,excluded)
    events=collections.Counter()
    for r in rows:events[r['begin']]+=1;events[r['end']]-=1
    current=peak=0
    for t,delta in sorted(events.items()):current+=delta;peak=max(peak,current)
    arm_result={'status':'PASS_ALL_OBSERVED_WAVES','UI':str(ui),'selected_dispatch':dispatch,'per_symbol_ordinal':258,'exact_matching_calls':259,
                'raw_ATT_bytes':raw[0].stat().st_size,'module_sha256':sha(module),'entry_PC':entry,'function_size':size,'objectid':objectid,
                'complete_waves':len(rows),'rejected':excluded,'accepted_wave_files':[r['file'] for r in rows],
                'sampled_wave_overlap_peak':peak,'phase_raw_tick_stats':{k:stats([r[k] for r in rows]) for k in phases},
                'WMMA_successor_raw_ticks':{k:stats(v) for k,v in cad.items()},'instruction_entries_per_wave':{k:v/len(rows) for k,v in mix.items()},
                'K32_temporal_partitions':{scope:{k:stats(vals) for k,vals in d.items()} for scope,d in frontiers.items()},
                'wait_sites':[{'PC':pc,'op':op,'stall_preissue_raw_ticks':stats(vals)} for (pc,op),vals in sorted(sites.items())],
                'waves':rows,'writer_sanity_only':'num_insts==num_stitched is not independent completeness','warnings':warnings,
                'pins':{str(f):sha(f) for f in [p/'plan.json',p/'run-result.json',p/'gdb.log',ui/'code.json',*raw]}}
    (p/'independent-integrity-phases.json').write_text(json.dumps(arm_result,indent=2)+'\n');result['arms'][arm]=arm_result
(root/'independent-pair-phases.json').write_text(json.dumps(result,indent=2)+'\n')
for arm,r in result['arms'].items():
    print(arm,r['status'],'waves',r['complete_waves'],'peak_sampled_overlap',r['sampled_wave_overlap_peak'])
    print('PHASES',json.dumps({k:v['median'] for k,v in r['phase_raw_tick_stats'].items()}))
    print('CADENCE',json.dumps({k:v['median'] for k,v in r['WMMA_successor_raw_ticks'].items()}))
