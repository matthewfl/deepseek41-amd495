#!/usr/bin/env python3
"""Compare function machine bytes in already-compiled ELF objects, no GPU calls."""
import argparse,hashlib,json,pathlib,struct,subprocess
p=argparse.ArgumentParser();p.add_argument('old_hsaco',type=pathlib.Path);p.add_argument('new_hsaco',type=pathlib.Path);p.add_argument('qualified_packet_hsaco',type=pathlib.Path);a=p.parse_args()
def symbols(path):
 rows=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-readelf','--symbols',str(path)],text=True).splitlines();b=path.read_bytes();off=struct.unpack_from('<Q',b,40)[0];ents=struct.unpack_from('<H',b,58)[0];out={}
 for line in rows:
  r=line.split()
  if len(r)<8 or r[3]!='FUNC' or not r[6].isdigit():continue
  sh=struct.unpack_from('<IIQQQQIIQQ',b,off+int(r[6])*ents);start=sh[4]+int(r[1],16)-sh[3];out[r[-1]]=b[start:start+int(r[2])]
 return out
old,new,qualified=map(symbols,[a.old_hsaco,a.new_hsaco,a.qualified_packet_hsaco]);assert old and all(new.get(k)==v for k,v in old.items());r={'all_original_functions_byteidentical':len(old),'new_functions':list(sorted(set(new)-set(old))),'qualified_matches':{}}
for n,q in [('ds4_hc_f32_partial','hc_f32_partial_packet'),('ds4_hc_f32_finish','hc_f32_finish')]:
 assert new[n]==qualified[q];r['qualified_matches'][n]={'bytes':len(new[n]),'sha256':hashlib.sha256(new[n]).hexdigest()}
print(json.dumps(r,indent=2))
