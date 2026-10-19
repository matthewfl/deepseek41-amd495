"""Real NVMe Engram batched reads, exact BF16 lookup, bounded large batches."""
import json
from pathlib import Path
import torch
from ds41_checkpoint import NativeCheckpoint,DiskEngramEmbedding

checkpoint=NativeCheckpoint('cache/official-1017.sqlite')
legacy=DiskEngramEmbedding(checkpoint,'layers.1.engram.embed',workers=4)
batched=DiskEngramEmbedding(checkpoint,'layers.1.engram.embed',workers=32,batched_rows=True,max_indices=131072)
records=[]
try:
    with torch.inference_mode():
        ids=torch.tensor([[0,17,519,-1,384006168,17]],device='cuda')
        actual=batched(ids)
        expected=legacy(ids)
        assert torch.equal(actual,expected)
        records.append(dict(case='duplicate_masked_real_rows',exact=True,shape=list(actual.shape)))
        # Force multiple 65,536-row native batches without expensive random I/O.
        ids=torch.arange(65540,device='cuda',dtype=torch.int64).reshape(1,-1)
        actual=batched(ids)
        assert actual.shape==(1,65540,256) and torch.isfinite(actual).all()
        for offset in (0,65535,65536,65539):
            assert torch.equal(actual[:,offset:offset+1],legacy(ids[:,offset:offset+1]))
        records.append(dict(case='native_batch_boundary',indices=65540,shape=list(actual.shape),sampled_rows_exact=True))
        batched.close()
        try:batched(torch.tensor([[-1]],device='cuda'))
        except RuntimeError:pass
        else:raise AssertionError('closed empty-valid lookup accepted')
        records.append(dict(case='closed_lookup',rejected=True))
    Path('records/batched-engram-gpu.json').write_text(json.dumps(dict(records=records,checkpoint=checkpoint.stats()),indent=2)+'\n')
    print(json.dumps(records),flush=True)
finally:
    legacy.close()
    batched.close()
    checkpoint.close()
