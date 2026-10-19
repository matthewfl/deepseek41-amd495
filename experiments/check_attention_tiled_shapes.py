"""Fused sparse attention shapes including a 64K KV buffer; not model TPS."""
import json
import time
from pathlib import Path
import torch
from ds41_attention_tiled import sparse_attn as candidate
from ds41_official_kernels import sparse_attn as reference

torch.manual_seed(4951017)
records=[]
with torch.inference_mode():
    for batch,sequence,keys,topk in ((1,1,65536,512),(1,128,65536,512),(1,1024,65536,512),(2,17,137,65),(1,19,257,127),(1,3,1024,513)):
        q=torch.randn(batch,sequence,64,512,device='cuda',dtype=torch.bfloat16)*0.2
        kv=torch.randn(batch,keys,512,device='cuda',dtype=torch.bfloat16)*0.2
        sink=torch.randn(64,device='cuda',dtype=torch.float32)
        ids=torch.randint(0,keys,(batch,sequence,topk),device='cuda',dtype=torch.int32)
        ids[...,::7]=-1
        if sequence>1:
            ids[:,0,:]=-1
            ids[:,1,:]=0 # duplicates must retain their repeated weight.
        expected=reference(q,kv,sink,ids,512**-0.5)
        actual=candidate(q,kv,sink,ids,512**-0.5)
        torch.cuda.synchronize()
        error=actual.float()-expected.float()
        nmse=float(error.square().sum()/expected.float().square().sum().clamp_min(1e-30))
        assert torch.isfinite(actual).all() and nmse<1e-4, (sequence,topk,nmse)
        if sequence>1:
            assert not torch.count_nonzero(actual[:,0])
        timings={}
        for name,fn in (('reference',reference),('candidate',candidate)):
            fn(q,kv,sink,ids,512**-0.5)
            torch.cuda.synchronize()
            start=time.monotonic()
            for _ in range(3):
                replay=fn(q,kv,sink,ids,512**-0.5)
            torch.cuda.synchronize()
            timings[name]=(time.monotonic()-start)/3
        assert torch.equal(replay,actual)
        record=dict(batch=batch,sequence=sequence,kv_rows=keys,selected_keys=topk,nmse=nmse,seconds=timings,replay_exact=True)
        records.append(record)
        Path('records/attention-tiled-shapes.json').write_text(json.dumps(dict(scope='attention component, not full model or actual 64K prefill',records=records),indent=2)+'\n')
        print(json.dumps(record),flush=True)
