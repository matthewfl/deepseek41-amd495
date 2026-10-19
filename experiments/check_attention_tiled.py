"""Qualify the AMD-sized official attention adaptation on saved model tensors."""
import json
import time
from pathlib import Path
import torch
from ds41_attention_tiled import sparse_attn as candidate
from ds41_official_kernels import sparse_attn as reference
case = torch.load('cache/attention-replay-case.pt', map_location='cpu', weights_only=True)
records=[]
with torch.inference_mode():
    for label in ('before','after'):
        q,kv,sink,ids,expected=[v.cuda() for v in case[label]]
        print(json.dumps(dict(stage='compile',capture=label,q=list(q.shape),kv=list(kv.shape),indices=list(ids.shape))),flush=True)
        start=time.monotonic()
        actual=candidate(q,kv,sink,ids,case['scale'])
        torch.cuda.synchronize()
        cold=time.monotonic()-start
        error=actual.float()-expected.float()
        nmse=float(error.square().sum()/expected.float().square().sum().clamp_min(1e-30))
        print(json.dumps(dict(stage='numerical',capture=label,nmse=nmse,finite=bool(torch.isfinite(actual).all()),actual_max=float(actual.abs().max()),expected_max=float(expected.abs().max()))),flush=True)
        assert torch.isfinite(actual).all() and nmse<1e-4
        timings={}
        for name,fn in (('reference',reference),('candidate',candidate)):
            fn(q,kv,sink,ids,case['scale'])
            torch.cuda.synchronize()
            start=time.monotonic()
            for _ in range(10):
                result=fn(q,kv,sink,ids,case['scale'])
            torch.cuda.synchronize()
            timings[name]=(time.monotonic()-start)/10
        records.append(dict(capture=label,nmse=nmse,cold_seconds=cold,seconds=timings,exact=torch.equal(actual,expected),replay_exact=torch.equal(result,actual)))
        Path('records/attention-tiled-probe.json').write_text(json.dumps(records,indent=2)+'\n')
        print(json.dumps(records[-1]),flush=True)
