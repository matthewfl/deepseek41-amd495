#!/usr/bin/env python3
"""Bounded actual HC payload extraction; GGUF metadata/data are mmap-backed."""
import argparse, hashlib, json
from pathlib import Path
from gguf import GGUFReader
p=argparse.ArgumentParser();p.add_argument('gguf',type=Path);p.add_argument('output',type=Path);p.add_argument('--layer',type=int,default=0);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=True)
r=GGUFReader(a.gguf);records=[]
for suffix,shape in [('hc_attn_fn.weight',[20480,24]),('hc_attn_scale.weight',[3]),('hc_attn_base.weight',[24])]:
 name=f'blk.{a.layer}.{suffix}';t=next(t for t in r.tensors if t.name==name)
 assert int(t.tensor_type)==0 and t.shape.tolist()==shape,(name,t.tensor_type,t.shape)
 raw=t.data.tobytes();(a.output/suffix).write_bytes(raw)
 records.append(dict(name=name,shape=shape,type=int(t.tensor_type),offset=int(t.data_offset),bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest()))
(a.output/'weights.json').write_text(json.dumps(dict(source=str(a.gguf.resolve()),tensors=records),indent=2)+'\n')
