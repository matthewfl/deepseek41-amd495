#!/usr/bin/env python3
"""Extract bounded authentic native expert components from official span index.
CPU-only, read-only model source. Does not mmap/load the model on GPU.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--index',type=Path,required=True)
p.add_argument('--layer',type=int,required=True)
p.add_argument('--experts',type=int,required=True)
p.add_argument('--output',type=Path,required=True)
a=p.parse_args();assert 1<=a.experts<=384 and a.layer>=0
index=a.index.resolve();roster=json.loads(index.read_text());out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
records={r['expert']:r for r in roster['experts'] if r['family']=='main' and r['layer']==a.layer and r['expert']<a.experts}
assert sorted(records)==list(range(a.experts));headers={};manifest=[]
for expert,record in sorted(records.items()):
 assert record['format']==4 and sorted(part['slot'] for part in record['parts'])==list(range(6))
 for part in record['parts']:
  source=Path(part['path']);stat=source.stat()
  assert (stat.st_size,stat.st_ino,stat.st_mtime_ns)==(part['file_bytes'],part['file_inode'],part['file_mtime_ns'])
  if source not in headers:
   with source.open('rb') as f:count=struct.unpack('<Q',f.read(8))[0];raw=f.read(count)
   headers[source]=(count+8,json.loads(raw),hashlib.sha256(raw).hexdigest())
  start,header,digest=headers[source];tensor=header[part['tensor']]
  assert digest==part['header_sha256'] and start==part['data_start']
  assert tensor['shape']==part['shape'] and tensor['dtype']==part['dtype']
  assert start+tensor['data_offsets'][0]==part['offset'] and tensor['data_offsets'][1]-tensor['data_offsets'][0]==part['bytes']
  with source.open('rb') as f:f.seek(part['offset']);data=f.read(part['bytes'])
  assert len(data)==part['bytes']
  name=f'expert-{expert}-{part["slot"]}.bin';(out/name).write_bytes(data)
  manifest.append({'expert':expert,'slot':part['slot'],'tensor':part['tensor'],'source':str(source),'offset':part['offset'],'bytes':len(data),'output':name,'sha256':hashlib.sha256(data).hexdigest()})
(out/'manifest.json').write_text(json.dumps({'index':str(index),'index_sha256':hashlib.sha256(index.read_bytes()).hexdigest(),'layer':a.layer,'native_experts':a.experts,'components':manifest},indent=2)+'\n')
print('Extracted actual native payload bytes',sum(r['bytes'] for r in manifest),'into',out)
