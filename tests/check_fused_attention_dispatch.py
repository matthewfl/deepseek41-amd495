"""Real fused dispatch, reference fallback and input-contract admission."""

import json
import torch
from ds41_attention import FusedSparseAttention
from ds41_official_kernels import sparse_attn

attention = FusedSparseAttention()
torch.manual_seed(4951017)
with torch.inference_mode():
    q = torch.randn(1, 3, 64, 512, device="cuda", dtype=torch.bfloat16) * 0.1
    kv = torch.randn(1, 67, 512, device="cuda", dtype=torch.bfloat16) * 0.1
    sink = torch.randn(64, device="cuda")
    ids = torch.randint(0, 67, (1, 3, 65), device="cuda", dtype=torch.int32)
    ids[:, 0] = -1
    actual = attention(q, kv, sink, ids, 512**-0.5)
    expected = sparse_attn(q, kv, sink, ids, 512**-0.5)
    nmse = float(
        (actual.float() - expected.float()).square().sum()
        / expected.float().square().sum().clamp_min(1e-30)
    )
    assert (
        nmse < 1e-4 and attention.calls == 1 and not torch.count_nonzero(actual[:, 0])
    )
    # Contiguous representation guard must retain the reference contract.
    wide = torch.empty(1, 3, 64, 1024, device="cuda", dtype=torch.bfloat16)
    wide[..., ::2] = q
    noncontiguous = wide[..., ::2]
    assert not noncontiguous.is_contiguous()
    assert torch.equal(attention(noncontiguous, kv, sink, ids, 512**-0.5), expected)
    empty = ids[..., :0]
    assert not torch.count_nonzero(attention(q, kv, sink, empty, 512**-0.5))
    for bad in (q.float(), q[0]):
        try:
            attention(bad, kv, sink, ids, 512**-0.5)
        except ValueError:
            pass
        else:
            raise AssertionError("invalid query accepted")
    assert attention.calls == 1 and attention.fallbacks == 4
print(json.dumps(dict(status="pass", nmse=nmse, stats=attention.stats())), flush=True)
