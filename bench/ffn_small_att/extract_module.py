#!/usr/bin/env python3
"""Extract the unchanged current MMB device ELF; no HIP calls or compilation."""
import argparse,hashlib,io,json,pathlib
from elftools.elf.elffile import ELFFile
p=argparse.ArgumentParser();p.add_argument('dso',type=pathlib.Path);p.add_argument('output',type=pathlib.Path);a=p.parse_args()
data=a.dso.read_bytes();elf=ELFFile(io.BytesIO(data));section=elf.get_section_by_name('.hip_fatbin');assert section
fat=section.data();needle='mmb_routed_glu_kernelILi64ELi64ELi16ELi32ELi48ELb1E';matches=[];pos=0
while True:
 pos=fat.find(b'\x7fELF',pos)
 if pos<0:break
 try:
  e=ELFFile(io.BytesIO(fat[pos:]));table=e.get_section_by_name('.symtab')
  syms=[s for s in table.iter_symbols()if needle in s.name and s['st_info']['type']=='STT_FUNC']if table else[]
  if syms:
   assert len(syms)==1
   size=max(e['e_shoff']+e['e_shentsize']*e['e_shnum'],*[s['sh_offset']+s['sh_size']for s in e.iter_sections()if s['sh_type']!='SHT_NOBITS'])
   blob=fat[pos:pos+size];matches.append((blob,syms[0].name,int(section['sh_offset'])+pos))
 except Exception as ex:
  if not isinstance(ex,(ValueError,KeyError)):raise
 pos+=4
assert len(matches)==1,len(matches)
a.output.mkdir(parents=True,exist_ok=True);blob,symbol,offset=matches[0];(a.output/'current-mmb.hsaco').write_bytes(blob)
receipt={'dso':str(a.dso.resolve()),'dso_sha256':hashlib.sha256(data).hexdigest(),'module_sha256':hashlib.sha256(blob).hexdigest(),'dso_byte_offset':offset,'module_bytes':len(blob),'symbol':symbol,'extraction':'exact unchanged contiguous ELF bytes in current DSO .hip_fatbin','GPU_executed':False}
(a.output/'module.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
