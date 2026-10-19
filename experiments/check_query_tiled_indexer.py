"""Compare query-tiling to the released Indexer on synthetic component inputs."""

import importlib.util
import json
from pathlib import Path
import sys
import torch
import ds41_official_kernels as kernels
from ds41_indexer import QueryTiledIndexer

root = Path("/home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017/inference")
sys.path.insert(0, str(root))
sys.modules["kernel"] = kernels
spec = importlib.util.spec_from_file_location("ds41_indexer_probe", root / "model.py")
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module.default_dtype = torch.bfloat16
records = []
torch.manual_seed(4951017)
with torch.inference_mode(), torch.device("cuda"):
    for ratio, sequence, candidate in (
        (2, 130, False),
        (1, 129, True),
        (1, 131, False),
    ):
        args = module.ModelArgs(
            dim=128,
            q_lora_rank=128,
            index_n_heads=4,
            index_head_dim=128,
            head_dim=128,
            rope_head_dim=64,
            compress_ratios=(ratio,),
            kv_source_layers=(0,),
            index_topk=16,
            candidate_source_layer=0 if candidate else -1,
            candidate_topk_blocks=2,
            candidate_block_size=8,
            max_seq_len=256,
            max_batch_size=1,
        )
        with module.set_dtype(torch.bfloat16):
            base = module.Indexer(args, 0)
        for parameter in base.parameters():
            parameter.normal_(0, 0.1)
        base.freqs_cis = module.precompute_freqs_cis(64, 256, 0, 10000, 1, 32, 1)
        x = torch.randn(1, sequence, 128, dtype=torch.bfloat16)
        qr = torch.randn_like(x)
        latent = torch.randn(1, sequence // ratio, 128, dtype=torch.bfloat16)
        consumer = ratio == 1 and not candidate
        external_k = None
        external_candidates = None
        if consumer:
            base.owns_k = False
            base.uses_candidates = True
            external_k = torch.randn(1, 256, 128, dtype=torch.bfloat16)
            kernels.fp4_act_quant(external_k, 32, True)
            external_candidates = torch.randint(
                0, 2, (1, sequence, sequence), dtype=torch.bool
            )

        def reset_shared():
            module.shared_attn = module.SharedAttentionRuntime()
            if consumer:
                module.shared_attn.index_k = external_k
                module.shared_attn.candidates = external_candidates.clone()

        reset_shared()
        expected = base(x, qr, latent, 0, 128)
        expected_k = base.k_cache.clone()
        expected_candidates = (
            module.shared_attn.candidates.clone() if candidate else None
        )
        reset_shared()
        tiled = QueryTiledIndexer(base, module, workspace_bytes=16 << 20, max_rows=17)
        actual = tiled(x, qr, latent, 0, 128)
        differences = int((actual != expected).sum())
        assert torch.equal(base.k_cache, expected_k)
        mask_differences = (
            int((module.shared_attn.candidates != expected_candidates).sum())
            if candidate
            else 0
        )
        # This is a tiling/selection contract check, not broad model quality.
        assert not differences and not mask_differences, (
            ratio,
            sequence,
            differences,
            mask_differences,
        )
        record = dict(
            ratio=ratio,
            sequence=sequence,
            candidate_source=candidate,
            candidate_consumer=consumer,
            indices_exact=True,
            cache_exact=True,
            candidate_mask_exact=True,
            stats=tiled.stats(),
        )
        if consumer:
            reset_shared()
            first = sequence - 37
            suffix = tiled.suffix(x[:, first:], qr[:, first:], first, 128)
            assert torch.equal(suffix, expected[:, first:])
            record["suffix_indices_exact"] = True
        records.append(record)
        print(json.dumps(record), flush=True)
Path("records/query-tiled-indexer.json").write_text(
    json.dumps(records, indent=2) + "\n"
)
