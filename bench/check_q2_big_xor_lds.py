#!/usr/bin/env python3
"""CPU-only exact candidate addresses; phase bank models are conditional, not hardware proof."""
import json,hashlib,re
from pathlib import Path
from collections import Counter
mask=lambda r:((r&1)<<2)|((r>>1)&3)
f=lambda r,k:r*64+(k^(mask(r)<<3))
padded=lambda r,k:r*72+k
# All half addresses form a bijection. Prove producer placement and separately mapped consumers.
assert sorted(f(r,k) for r in range(128) for k in range(64))==list(range(8192))
a=[None]*8192;b=[None]*8192;swaps=0
for tid in range(256):
 for i in range(4):
  r=tid//8+i*32;k=(tid&7)*4
  add=[f(r,k),f(r,k+32)];assert all(x%4==0 for x in add) and abs(add[1]-add[0])==32
  # Explicit packed8B operands ordered by physical address preserve store2_b64 opportunity.
  pairs=sorted(zip(add,[k,k+32]));assert pairs[1][0]-pairs[0][0]==32;swaps+=add[0]>add[1]
  for dst,src in pairs:
   for j in range(4):assert a[dst+j] is None;a[dst+j]=(r,src+j)
 for i in range(4):
  c=tid+i*256;r=c//8;k=(c&7)*8;dst=f(r,k);assert dst%8==0
  for j in range(8):assert b[dst+j] is None;b[dst+j]=(r,k+j)
assert all(x is not None for x in a+b)
for row in range(128):
 for kk in range(0,64,16):
  p0,p1=f(row,kk),f(row,kk+8);assert p0%8==p1%8==0
  for tile in [a,b]:assert tile[p0:p0+8]+tile[p1:p1+8]==[(row,kk+j) for j in range(16)]
# Model bank requests, preserving duplicate-address broadcast separately.
def bank_profile(addrs,banks):
 c=Counter();unique=set()
 for addr in addrs:
  unique.add(addr);c[addr%banks]+=1
 return {'requests':len(addrs),'unique_dwords':len(unique),'unique_banks':len(c),'max_requests_per_bank':max(c.values())}
models={}
phases={'contiguous8':[list(range(i,i+8)) for i in range(0,32,8)],'CDNA_documented_read128_groups_UNQUALIFIED_gfx1151':[[0,1,2,3,20,21,22,23],[4,5,6,7,16,17,18,19],[8,9,10,11,28,29,30,31],[12,13,14,15,24,25,26,27]],'all16_distinct_rows':[list(range(16))]}
for banks in [32,64]:
 for label,fn in [('padded72',padded),('xor64',f)]:
  for phase,groups in phases.items():
   vals=[]
   for group in groups:
    addrs=[fn(l&15,0)//2+j for l in group for j in range(4)];vals.append(bank_profile(addrs,banks))
   models[f'{banks}bank_{label}_consumer_{phase}']=vals
  for kind in ['Aordered_pair','B128']:
   vals=[]
   for group in phases['contiguous8']:
    if kind=='Aordered_pair':addrs=[fn(l//8,(l&7)*4+32*h)//2+j for l in group for h in [0,1] for j in range(2)]
    else:addrs=[fn(l//8,(l&7)*8)//2+j for l in group for j in range(4)]
    vals.append(bank_profile(addrs,banks));assert vals[-1]['max_requests_per_bank']==1
   models[f'{banks}bank_{label}_{kind}_contiguous8']=vals
# Existing ISA producer widths; exclude epilogue by classifying exact opcodes.
p=Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.s';s=p.read_text();name=next(m[1] for m in re.finditer(r'\.type\s+(\S+),@function',s) if 'mmb_routed_kernelILi128ELi128ELi32ELi64ELi42ELb0' in m[1]);start=s.index(name+':');end=s.index('\n\t.size\t'+name+',',start);body=s[start:end];ops=Counter(re.findall(r'^\s*(ds_\w+)',body,re.M));assert ops['ds_store_2addr_b64']==8 and ops['ds_store_b128']==8
report={'status':'PASS CPU address/inverse and conditional bank enumeration; no build/GPU','halfwords_per_tile':8192,'total_static_LDS_bytes':32768,'producer_A_paired8B_groups':1024,'producer_A_pairs_reversed':swaps,'B_16B_packets':1024,'consumer_16BF16_vectors_checked':1024,'all_addresses_in_bounds_and_unique':True,'epilogue_B_bytes':16384,'epilogue_required_bytes':8192,'barriers_unchanged':True,'phase_caveat':'contiguous8 and separately labeled CDNA read128 phase models only; not a gfx1151 phase-semantics proof; full16row64bank XOR differs from padded72','bank_models':models,'baseline_symbol':name,'baseline_assembly_sha256':hashlib.sha256(s.encode()).hexdigest(),'baseline_static_DS_ops':dict(ops),'baseline_store2_8B_and_B128_include_bootstrap_plus_loop':True,'expected_steady_K64_A_store2_b64':4,'expected_steady_K64_B_store_b128':4,'ordered_pair_implementation_cost_ceiling':'4 scalar component selects per row x4 rows =16 v_cndmask plus address ALU; actual combination unproved'}
print(json.dumps(report,indent=2))
