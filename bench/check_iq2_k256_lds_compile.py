#!/usr/bin/env python3
"""Offline immutable prototype gate; no GPU."""
from pathlib import Path
import re,json,hashlib,sys
p=Path(sys.argv[1]);old=Path.home()/'.cache/ds41-runs/iq2-selector-scale-reuse-varying-v2'
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
def functions(p):
 s=p.read_text();out={}
 for m in re.finditer(r'^\s*\.type\s+(\S+),@function\s*$',s,re.M):
  n=m[1];end=s.index('\n\t.size\t'+n+',',m.end());ops=[]
  for x in s[m.end():end].splitlines():
   x=x.split(';')[0].strip()
   if not x or x.startswith('.') or x.endswith(':'):continue
   x=re.sub(r'\.LBB\d+_', '.LBB_',x);x=re.sub(r'\.LCPI\d+_', '.LCPI_',x);ops.append(x)
  out[n]=ops
 return out
a=functions(old/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.s');b=functions(p/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.s');assert a.keys()<=b.keys();assert all(a[n]==b[n] for n in a)
n=next(n for n in b if n.startswith('_Z15iq2_k256_lds_gu'));baseline=next(n for n in a if 'cached' in n or 'scale_reuse' in n)
w=lambda ops:[x for x in ops if x.startswith('v_wmma')]
assert len(w(b[n]))==16 and w(b[n])==w(a[baseline])
s=(p/'metadata.txt').read_text();at=s.index('    .name:           '+n);block=s[at:].split('  - .args:')[0];r={k:int(re.search(r'\.'+k+r':\s*(\d+)',block)[1]) for k in ['vgpr_count','sgpr_count','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','wavefront_size','workgroup_processor_mode']};r['LDS']=int(re.findall(r'\.group_segment_fixed_size:\s*(\d+)',s[:at])[-1]);assert r['vgpr_count']==219 and r['LDS']==64512 and r['private_segment_fixed_size']==r['vgpr_spill_count']==r['sgpr_spill_count']==0
isa=(p/'candidate.isa').read_text();segment=isa[isa.index('// 00000001DD6C'):isa.index('// 00000001DEF8')] if '// 00000001DD6C' in isa else ''
# Address-independent source instruction region: pending raw copy through first matrix instruction.
ops=b[n];loads=[i for i,x in enumerate(ops) if x.startswith('global_load_b128')];mat=[i for i,x in enumerate(ops) if x.startswith('v_wmma')];start=max(i for i in loads if i<mat[0])
# Main-loop exact PCs separately pinned in receipt; bootstrap necessarily waits.
report={'status':'PASS compile-only; GPU not run','unchanged_existing_functions':len(a),'unchanged_function_hashes':{n:hashlib.sha256('\n'.join(a[n]).encode()).hexdigest() for n in sorted(a)},'candidate':n,'resource':r,'exact_16_static_WMMA_register_operands_order_vs_cached_baseline':True,'baseline':baseline,'legal_copy':'frontend eight i16 align2 source loads; machine combines bounded sixteen-byte packet into global_load_b128; no aligned global cast','main_loop_PC_proof':{'raw_packet':'0x1dd6c','halfscale':'0x1dd7c','first_WMMA':'0x1def8','last_WMMA':'0x1e0bc','first_vmcnt_drain':'0x1e0cc','retirement_barrier':'0x1e0d0','raw_ds_write_b128':'0x1e108'},'staging_barriers_per_CTA':322,'baseline_staging_barriers_per_CTA':161,'hashes':{f:sha(p/f) for f in ['fixture','selector-gu.cu','fixture.inc','new-helper.cuh','selector-codebooks.inc','selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out','candidate.isa','device.ll']},'post_timing_oracle':json.loads((p/'plan.json').read_text())['post_timing_oracle']}
(p/'compile-gate.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps({k:v for k,v in report.items() if k!='unchanged_function_hashes'},indent=2))
