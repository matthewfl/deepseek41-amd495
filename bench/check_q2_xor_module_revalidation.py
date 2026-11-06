#!/usr/bin/env python3
"""Offline exact current-Q2 compatibility after one no-launch module query."""
from pathlib import Path
import json,re,hashlib,collections
p=Path.home()/'.cache/ds41-runs';out=p/'q2-xor-module-revalidation-v1';plan=json.loads((out/'plan.json').read_text());old=p/'q2-big-xor-lds-compile-v1';current=p/'iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.s';name=plan['baseline_name'];s=current.read_text();a=s.index(name+':');z=s.index('\n\t.size\t'+name+',',a);cur=s[a:z]
def ops(s):
 result=[]
 for line in s.splitlines():
  line=line.split(';',1)[0].strip()
  if not re.match(r'^(?:s_|v_|ds_|flat_|global_|buffer_|scratch_|image_|exp\b)',line):continue
  line=re.sub(r'\.LBB\d+_', '.LBB_',line);result.append(re.sub(r'\s+',' ',line))
 return result
base=ops((old/'baseline.s').read_text());now=ops(cur);cand=ops((old/'candidate.s').read_text());assert base==now,(len(base),len(now));assert len(now)==4271 and len(cand)==4337
wait=lambda x:[v for v in x if v.startswith(('s_wait','s_barrier','buffer_gl0_inv'))];assert wait(now)==wait(cand) and len(wait(now))==331
wm=lambda x:[v.split()[0]for v in x if v.startswith('v_wmma')];assert wm(now)==wm(cand) and len(wm(now))==32
oldgate=json.loads((old/'compile-gate.json').read_text());assert all(hashlib.sha256((old/f).read_bytes()).hexdigest()==h for f,h in oldgate['hashes'].items());assert all(hashlib.sha256(Path(f).read_bytes()).hexdigest()==h for f,h in plan['pins'].items())
log=(out/'query.log').read_text();records=[]
for item in log.split('FUNCTION ')[1:]:
 lines=item.splitlines();records.append({'name':lines[0],'attrs':{int(k):int(v)for k,v in re.findall(r'ATTRIBUTE (\d+) value(\d+)',item)},'predicted_blocks_256_dynamic0':int(re.search(r'OCCUPANCY blocks(\d+)',item)[1])})
assert records[0]['name']==name and records[0]['predicted_blocks_256_dynamic0']==1;assert records[1]['name']==plan['candidate_name']and records[1]['predicted_blocks_256_dynamic0']==2
r={'status':'PASS exact current-Q2BIG compatibility and no-launch API query; no numerical/timing claim','current_Q2_symbol':name,'candidate_symbol':plan['candidate_name'],'current_body_equal_retained_baseline_after_only_local_label_prefix_normalization':True,'static_instruction_entries':{'baseline':len(now),'candidate':len(cand)},'same_WMMA_opcode_sequence':True,'WMMA_static':32,'same_ordered_wait_barrier_gl0_sequence':True,'wait_barrier_entries':331,'API_records':records,'API_scope':'HIP module prediction at block256/dynamic0; NOT achieved residency, not compiler Occupancy or global hardware utilization','source_change':'same K64/geometry/codec/BF16/F32 expressions/guards/owners; A/B LDS padded72 -> fixed row-dependent XOR stride64; independently map kk and kk+8; row-odd swaps keep paired A stores','source_proof':'existing CPU bijection/inverse/alignment/guard proof retained; exact gfx1151 LDS b128 service phases remain unknown; no GPU correctness yet','instruction_change':'net+66 static entries; +40 XOR,+32 cndmask,+19lshl_add,+11lshlrev; other integer extract/pack changes and2 fewer mul_F32 mean this is not a pure address-issue isolation','old_static_opcode_delta':oldgate['static_opcode_delta'],'decision':'earlier <=192/Occupancy8 rejection did not establish resource regression: API predicts1->2blocks with unchanged private0. Numeric/timing review remains root decision; added address/selection work and bank service may erase benefit. No new variant.'};(out/'compatibility.json').write_text(json.dumps(r,indent=2)+'\n');print(json.dumps(r,indent=2))
