#!/usr/bin/env python3
"""Offline decoded-entry counts, never estimates wall utilization."""
import argparse,json,pathlib,collections,hashlib
p=argparse.ArgumentParser();p.add_argument('ui',type=pathlib.Path);p.add_argument('--expected-wmma',type=int,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--pc-end',type=lambda x:int(x,0),required=True);a=p.parse_args();code=json.loads((a.ui/'code.json').read_text())['code'];entry_pc=code[0][5];obj=code[0][4]
def cat(op):
 if 'wmma' in op:return 'WMMA'
 if op.startswith('s_wait'):return 'wait'
 if 'barrier' in op:return 'barrier'
 if op.startswith(('global_load','flat_load','buffer_load','s_buffer_load')):return 'VMEM_load'
 if op.startswith(('global_store','flat_store','buffer_store')):return 'VMEM_store'
 if op.startswith(('ds_load','ds_read')):return 'LDS_load'
 if op.startswith(('ds_store','ds_write')):return 'LDS_store'
 if op.startswith('v_'):return 'other_VALU'
 return 'SALU_control_other'
counts=collections.Counter();excluded=collections.Counter();wavewmma=collections.Counter();dual=0;accepted=0;total=0
for path in sorted(a.ui.glob('se*wv*.json')):
 d=json.loads(path.read_text());inst=d.get('wave',{}).get('instructions',[]);total+=1
 if not inst:excluded['empty']+=1;continue
 if any(len(x)<5 or x[4]>=len(code) for x in inst):excluded['unknown_code_index']+=1;continue
 decoded=[code[x[4]] for x in inst];ops=[x[0].strip().split(' ')[0] for x in decoded];n=sum('wmma' in op for op in ops);wavewmma[n]+=1
 reasons=[]
 if decoded[0][5]!=entry_pc:reasons.append('missing_entry')
 if ops[-1]!='s_endpgm':reasons.append('missing_endpgm')
 if any(x[4]!=obj for x in decoded):reasons.append('different_codeobject')
 if any(not(entry_pc<=x[5]<a.pc_end) for x in decoded):reasons.append('PC_outside_target_function')
 if d.get('num_insts')!=d.get('num_stitched') or d.get('num_insts')!=len(inst):reasons.append('metadata_instruction_count_mismatch')
 if n!=a.expected_wmma:reasons.append('unexpected_WMMA_count')
 if reasons:
  for reason in reasons:excluded[reason]+=1
  continue
 accepted+=1
 for op in ops:counts[cat(op)]+=1;dual+=op.startswith('v_dual')
assert accepted and counts['WMMA']==accepted*a.expected_wmma
out={'UI':str(a.ui),'complete_waves':accepted,'observed_wave_files':total,'excluded_reasons':dict(excluded),'WMMA_per_observed_wave_histogram':dict(wavewmma),'entry_PC':hex(entry_pc),'codeobject':obj,'target_PC_end_exclusive':hex(a.pc_end),'dynamic_instruction_hits':dict(counts),'per_WMMA':{k:v/counts['WMMA'] for k,v in counts.items()},'dual_VALU_entries':dual,'code_json_sha256':hashlib.sha256((a.ui/'code.json').read_bytes()).hexdigest(),'stitch_metadata_caveat':'Cached AMD wave.cpp writer assigns num_insts and num_stitched from the same instructions_size. Equality is metadata sanity only, not independent stitch-completeness proof. Entry/end/codeobject/PC/expectedWMMA checks remain separate.', 'scope':'One decoded entry counts1, including dualVALU; neither issue cycles nor wholedevice utilization. Entry/end/codeobject/PC/expectedWMMA and metadata-count sanity criteria. No latency/stall totals used.'};a.output.write_text(json.dumps(out,indent=2)+'\n');print(a.output)
