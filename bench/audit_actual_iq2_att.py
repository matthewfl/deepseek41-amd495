#!/usr/bin/env python3
"""Offline integrity/scope audit of the matched actual expert29 ATT capture."""
import argparse,collections,csv,hashlib,json,pathlib,re,subprocess
p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();root=a.artifact.resolve()
def sha(x):return hashlib.sha256(x).hexdigest()
def section(path,name):
    dest=root/('audit-'+path.parent.name+'-'+path.name+'.'+name)
    subprocess.run(['/opt/rocm/llvm/bin/llvm-objcopy','--dump-section','.'+name+'='+str(dest),str(path)],check=True,capture_output=True)
    return dest.read_bytes()
frozen={n:section(root/'kernels.hsaco',n) for n in ['text','note']}
report={'scope':'selected CU1/SIMD0 only; no global idle or wall-time attribution','buffer_capacity_bytes':67108864,'expert':29,'routes':2778,'full128_tiles':21,'tail_rows':90,'real_ctas':396,'grid_ctas':7686,'full_wave_WMMA':5120,'tail_wn1_wave_WMMA':2560,'whole_dispatch_expected_WMMA':21*18*8*5120+18*(4*5120+4*2560),'frozen_sections':{k:{'bytes':len(v),'sha256':sha(v)} for k,v in frozen.items()},'arms':{}}
for arm,ordinal in [('original',4),('aosoa',3)]:
    d=root/arm;ui=next(d.glob('ui_output*'));code=json.loads((ui/'code.json').read_text())['code'];hist=collections.Counter();coordinates=collections.Counter();sentinels=collections.Counter();total=0;wmma=0;problems=[];wavecount=0
    files=list(ui.glob('se*_sm*_sl*_wv*.json'))
    for q in files:
        j=json.loads(q.read_text());w=j['wave'];inst=w['instructions'];wavecount+=1;coordinates[(w['cu'],w['simd'])]+=1
        if j['num_insts']!=j['num_stitched'] or j['num_insts']!=len(inst):problems.append(q.name+': stitch/count')
        if any(x[4]<0 or x[4]>=len(code) for x in inst):problems.append(q.name+': unknown PC');continue
        if any('unknown' in code[x[4]][0].lower() for x in inst):problems.append(q.name+': unknown instruction')
        if code[inst[-1][4]][0]!='s_endpgm':problems.append(q.name+': no endpgm')
        if any(x[0]<w['begin'] or x[0]+x[3]>w['end'] for x in inst):problems.append(q.name+': event outside wave')
        n=sum('wmma' in code[x[4]][0] for x in inst);hist[n]+=1;wmma+=n;total+=len(inst)
        if not n:sentinels[len(inst)]+=1
    rows=list(csv.DictReader(next(d.glob('stats*.csv')).open()));csvwmma=sum(int(x['Hitcount']) for x in rows if 'wmma' in x['Instruction']);csvhits=sum(int(x['Hitcount']) for x in rows)
    if csvwmma!=wmma or csvhits!=total:problems.append('CSV/wave aggregate disagreement')
    if set(hist)-{0,2560,5120}:problems.append('unexpected partial WMMA population')
    if set(coordinates)!={(1,0)}:problems.append('unexpected sampled coordinate')
    raw=next(d.glob('*.att'));trace=list(csv.DictReader(next(d.glob('*kernel_trace.csv')).open()));sel=[x for x in trace if int(x['Dispatch_Id'])==189];assert len(sel)==1;sel=sel[0]
    pattern='mmb_routed_glu_kernel<128, 128, 32, 64, 48, true>' if arm=='original' else 'nibble_gu('
    actualordinal=sum(pattern in x['Kernel_Name'] for x in trace if int(x['Dispatch_Id'])<=189)
    if pattern not in sel['Kernel_Name'] or actualordinal!=ordinal:problems.append('selected dispatch/ordinal mismatch')
    if [int(sel[k]) for k in ['Workgroup_Size_X','Grid_Size_X','Grid_Size_Y','Grid_Size_Z']]!=[256,4608,427,1]:problems.append('grid mismatch')
    warnings=[line for line in (d/'driver.log').read_text().splitlines() if re.search(r'truncat|dropp|overflow|unknown|incomplete|corrupt',line,re.I)]
    obj=next(d.glob('*code_object_id_1.out'));sections={n:section(obj,n) for n in frozen};identical={n:sections[n]==frozen[n] for n in frozen}
    if not all(identical.values()):problems.append('captured code/metadata mismatch')
    report['arms'][arm]={'raw_bytes':raw.stat().st_size,'raw_below_capacity':raw.stat().st_size<67108864,'warning_patterns':warnings,'observed_waves':wavecount,'coordinates':{str(k):v for k,v in coordinates.items()},'WMMA_per_wave_histogram':dict(hist),'sentinel_instruction_count_histogram':dict(sentinels),'wave_and_CSV_WMMA':wmma,'wave_and_CSV_instruction_hits':total,'sample_WMMA_fraction_of_whole_dispatch':wmma/report['whole_dispatch_expected_WMMA'],'all_observed_waves_complete_stitched_endpgm':not problems,'integrity_problems':problems,'selected_dispatch':189,'matching_kernel_ordinal':actualordinal,'captured_codeobject_full_sha256':sha(obj.read_bytes()),'captured_text_note_identical_to_frozen':identical,'kernel_trace_grid':{k:sel[k] for k in ['Grid_Size_X','Grid_Size_Y','Grid_Size_Z','Workgroup_Size_X','Scratch_Size','VGPR_Count']}}
report['limitations']=['No detected truncation is not a hardware proof of all unobserved wave coverage.','Original and AoSoA sample different real/sentinel/tail wave mixtures: normalize work and separate populations before PC aggregates.','64MiB buffers were not filled; raw sizes and complete stitching support observed-wave integrity only.','other_simd JSON memory events do not supply complete instruction traces or global SIMD idle.','Full codeobject ELF hash differs from dumped hsaco; complete .text AND .note bytes match exactly.','Trace CSV rounds VGPR allocation to256; static metadata retains logical253 original/256 AoSoA.']
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(report,indent=2)+'\n');print(a.output)
assert all(not x['integrity_problems'] for x in report['arms'].values())
