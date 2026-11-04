import re,subprocess,json
from pathlib import Path
r=Path('/home/llm-server/.cache/ds41-runs/prefill-bn256');s=(r/'variant/kernel-metadata.txt').read_text();rows=[]
for b in s.split('  - .args:'):
 m=re.search(r'\.name:\s+(\S+)',b)
 if not m:continue
 name=subprocess.check_output(['c++filt',m[1]],text=True).strip()
 if any(t in name for t in ['mmb_routed_glu_kernel<64, 256,','mmb_routed_kernel<64, 256,','ds41_bulk_native_gate_up<32, 256,','ds41_bulk_native_project<2, 256,']):
  row={'name':name}
  for key in ['vgpr_count','group_segment_fixed_size','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count']:
   m=re.search(r'\.'+key+r':\s+(\d+)',b);row[key]=int(m[1]) if m else None
  rows.append(row)
(r/'resources.json').write_text(json.dumps(rows,indent=2)+'\n');print(json.dumps(rows,indent=2),flush=True)
assert len(rows)==4,len(rows)
assert all(x['private_segment_fixed_size']==0 and x['vgpr_spill_count']==0 and x['sgpr_spill_count']==0 for x in rows),'Reject spilled candidate before GPU execution'
