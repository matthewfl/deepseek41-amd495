#!/usr/bin/env python3
"""Offline integrity and same-PC comparison for frozen weight-reuse v2 only."""
import argparse,collections,csv,hashlib,json,pathlib,re,subprocess
p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path);p.add_argument('--frozen',type=pathlib.Path,required=True);a=p.parse_args();root=a.artifact.resolve();cap=root/'capture';frozen=a.frozen.resolve()
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
result=json.loads((root/'result.json').read_text());assert result['returncode']==0
trace=list(csv.DictReader(next(cap.glob('*kernel_trace.csv')).open()));matching=[r for r in trace if r['Kernel_Name'].startswith('diagnostic_gu(')]
uis=sorted(cap.glob('ui_output*'),key=lambda x:int(x.name.rsplit('_',1)[1]));assert len(uis)==2
r={'scope':'CU1/SIMD0 observed complete waves; instruction entries/wait observations are not cycles or wholedevice wall fractions','frozen_binary_sha256':sha(frozen/'weight-reuse'),'arms':{},'same_PC_comparison':[],'warnings':[]}
def section(path,name):
 out=root/(path.name+'.'+name);subprocess.run(['/opt/rocm/lib/llvm/bin/llvm-objcopy','--dump-section','.'+name+'='+str(out),str(path)],check=True,capture_output=True);return out.read_bytes()
obj=frozen/'weight-reuse-hip-amdgcn-amd-amdhsa-gfx1151.out';frozen_sections={n:section(obj,n) for n in ['text','note']}
selected_pcs=[0xb3d4,0xb6e0,0xb6f8,0xb73c,0xb748,0xb74c,0xb810,0xb814,0xb81c,0xb820,0xb8fc,0xbfbc,0xc4e4]
for arm,ui in enumerate(uis):
 dispatch=int(ui.name.rsplit('_',1)[1]);row=next(t for t in matching if int(t['Dispatch_Id'])==dispatch);assert matching.index(row)==arm
 assert [int(row[k]) for k in ['Workgroup_Size_X','Grid_Size_X','Grid_Size_Y','Grid_Size_Z','LDS_Block_Size','Scratch_Size']]==[256,4608,8,1,55296,0]
 code=json.loads((ui/'code.json').read_text())['code'];assert code[0][5]==0x9200;object_id=code[0][4];assert object_id==2
 hist=collections.Counter();coordinates=collections.Counter();pcs=collections.defaultdict(lambda:[0,0,0]);total=0;waves=0
 for f in ui.glob('se*wv*.json'):
  j=json.loads(f.read_text());w=j['wave'];ins=w['instructions'];assert len(ins)==j['num_insts']==j['num_stitched'];assert ins
  assert all(0<=x[4]<len(code) for x in ins);decoded=[code[x[4]] for x in ins]
  assert decoded[0][5]==0x9200 and decoded[-1][0]=='s_endpgm';assert all(x[4]==object_id and 0x9200<=x[5]<0x12130 and 'unknown' not in x[0].lower() for x in decoded)
  assert all(w['begin']<=x[0] and x[0]+x[3]<=w['end'] for x in ins)
  n=sum('wmma' in x[0] for x in decoded);hist[n]+=1;assert n==5120;coordinates[(w['cu'],w['simd'])]+=1;waves+=1;total+=len(ins)
  for x,c in zip(ins,decoded):z=pcs[c[5]];z[0]+=1;z[1]+=x[2];z[2]+=x[3]
 assert set(coordinates)=={(1,0)} and waves==16
 stats=list(csv.DictReader((cap/f'stats_{ui.name}.csv').open()));assert sum(int(x['Hitcount']) for x in stats)==total;assert sum(int(x['Hitcount']) for x in stats if 'wmma' in x['Instruction'])==waves*5120
 count=json.loads((root/f'arm{arm}-counts.json').read_text());assert count['complete_waves']==waves and not count['excluded_reasons']
 raw=next(cap.glob(f'*shader_engine_0_{dispatch}.att'));assert raw.stat().st_size<67108864
 co=cap/'weight-reuse_gfx1151_code_object_id_2.out';sections={n:section(co,n) for n in frozen_sections};assert all(sections[n]==frozen_sections[n] for n in sections)
 perpc={hex(pc):{'instruction':next(c[0] for c in code if c[5]==pc),'hits':pcs[pc][0],'decoder_stall_sum':pcs[pc][1],'decoder_latency_sum':pcs[pc][2],'decoder_stall_per_hit':pcs[pc][1]/pcs[pc][0] if pcs[pc][0] else None} for pc in selected_pcs}
 r['arms'][str(arm)]={'dispatch':dispatch,'matching_ordinal':arm+1,'selected_grid':row,'observed_complete_waves':waves,'wave_WMMA_histogram':dict(hist),'coordinates':{str(k):v for k,v in coordinates.items()},'raw_bytes':raw.stat().st_size,'captured_text_note_match_frozen':True,'instruction_counts':count['dynamic_instruction_hits'],'entries_per_WMMA':count['per_WMMA'],'selected_PC_observations':perpc}
for pc in selected_pcs:r['same_PC_comparison'].append({'pc':hex(pc),'arm0':r['arms']['0']['selected_PC_observations'][hex(pc)],'arm1':r['arms']['1']['selected_PC_observations'][hex(pc)]})
log=(root/'driver.log').read_text();r['warnings']=[x for x in log.splitlines() if re.search(r'truncat|dropp|overflow|unknown|incomplete|corrupt|ERROR',x,re.I)];assert not r['warnings']
assert log.count('bitexact1 full_elements2359296')==4 and log.count('IMMUTABLE ')==7
r['captured_run_correctness_gates_passed']=True;r['plan_sha256']=sha(root/'plan.json');r['driver_sha256']=sha(root/'driver.log');r['limits']=['Arm0/arm1 instruction counts normalize equal5120WMMA per complete wave.','Wait stall fields include overlapping wave scheduling/dependencies; never sum into kernel or wall fractions.','SamePC residency/cache/clock circumstances can differ even within a capture.','SDK VGPR_Count256 is rounded allocation; static logicalVGPR253.','All observedwaves complete is not proof of fullGPU wave coverage.','Captured event timings are excluded from performance claims.']
(root/'analysis.json').write_text(json.dumps(r,indent=2)+'\n');print(root/'analysis.json')
