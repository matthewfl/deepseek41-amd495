#!/usr/bin/env python3
"""Read existing GGUF headers only; no tensor payload access or backend init."""
import argparse,json,pathlib,sys,hashlib
p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('output');a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/'runtime/deps/llama.cpp/gguf-py'))
from gguf import GGUFReader
r=GGUFReader(a.model)
tensors=[{'name':t.name,'shape':[int(x) for x in t.shape],'type':str(t.tensor_type)} for t in r.tensors]
meta={k:f.contents() for k,f in r.fields.items() if any(x in k for x in ['block_count','embedding_length','head_count','compression','compress_ratio','indexer','expert','sliding_window','kv_source','index_source','engram.layer'])}
result={'model_path':str(pathlib.Path(a.model).resolve()),'file_bytes':pathlib.Path(a.model).stat().st_size,'metadata':meta,'tensors':tensors,'scope':'GGUF header/tensor descriptors only; data views never read; no whole-model hash or numerical payload qualification'}
pathlib.Path(a.output).write_text(json.dumps(result,indent=2,default=lambda x:x.tolist())+'\n')
print('descriptor tensors',len(tensors));print('output',[t for t in tensors if t['name'].startswith('output')])
