#!/usr/bin/env python3
"""Offline bounded gfx1151 GU audit windows. Counts encodings, not cycles."""
import argparse,collections,hashlib,json,pathlib,re
p=argparse.ArgumentParser();p.add_argument('isa',type=pathlib.Path);p.add_argument('--codeobject',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
s=a.isa.read_text();marker='0000000000518100 <_ZN12_GLOBAL__N_121mmb_routed_glu_kernelILi128ELi128ELi32ELi64ELi48';start=s.index(marker);end=s.index('\n000000',start+1);body=s[start:end]
windows={'prefetch':(0x51A4B8,0x51A844),'K16_matrix':(0x51A844,0x51AAD4),'steady_decode':(0x51AAD4,0x51C14C)};r={'isa_path':str(a.isa),'isa_sha256':hashlib.sha256(a.isa.read_bytes()).hexdigest(),'symbol':body.splitlines()[0],'encoding_counts':{},'limitations':['Hardcoded PC windows apply only to this retained binary. Fail/review before using another code object.','VOPD is one encoding even if containing two operations.','Window counts are not stall time or wall-time fractions.','Full valid128-query tile path; tails change matrix instructions. Initialization/epilogue and some branches lie outside windows.']}
for name,(lo,hi) in windows.items():
 c=collections.Counter()
 for line in body.splitlines():
  m=re.search(r'// ([0-9A-F]{12}):',line)
  if m and lo<=int(m[1],16)<hi:c[line.strip().split()[0]]+=1
 r['encoding_counts'][name]={'pc_begin':hex(lo),'pc_end_exclusive':hex(hi),'total':sum(c.values()),'VALU_encodings':sum(v for k,v in c.items() if k.startswith('v_')),'instructions':dict(sorted(c.items()))}
assert r['encoding_counts']['K16_matrix']['instructions']['v_wmma_f32_16x16x16_bf16']==16
assert r['encoding_counts']['steady_decode']['VALU_encodings']==704
if a.codeobject:r['codeobject_path']=str(a.codeobject);r['codeobject_sha256']=hashlib.sha256(a.codeobject.read_bytes()).hexdigest()
a.output.write_text(json.dumps(r,indent=2)+'\n')
