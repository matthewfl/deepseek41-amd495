"""Extract bounded real physical MXFP8 blocks without reading a full weight."""
import argparse, hashlib, json
import numpy as np
from gguf import GGUFReader
p=argparse.ArgumentParser();p.add_argument('model');p.add_argument('output');a=p.parse_args()
t=next(t for t in GGUFReader(a.model).tensors if t.name=='blk.0.attn_q_b.weight')
raw=t.data.reshape(-1).view(np.uint8);n=len(raw)//264
indices=np.linspace(0,n-1,512,dtype=np.int64)
blocks=np.stack([raw[i*264:(i+1)*264] for i in indices]);blocks.tofile(a.output)
print(json.dumps(dict(source=a.model,tensor=t.name,blocks=512,bytes=blocks.size,sha256=hashlib.sha256(blocks.tobytes()).hexdigest())))
