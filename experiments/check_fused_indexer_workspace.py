"""Late64K synthetic index query A/B: exact selection and bounded tile allocation.

No model weights, attention output, IO or model TPS qualification.
"""

import argparse
import importlib.util
import json
from pathlib import Path
import hashlib
import subprocess
import types
import sys
import time
import torch
import ds41_official_kernels as kernels
from ds41_indexer import QueryTiledIndexer
from ds41_indexer_score import FusedIndexerScore
from ds41_index_topk import StableIndexTopK

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--report", type=Path, required=True)
p.add_argument("--compiled-activation", action="store_true")
a = p.parse_args()
if a.report.exists():
    p.error("new report required")
root = Path("/home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017/inference")
sys.path.insert(0, str(root))
sys.modules["kernel"] = kernels
spec = importlib.util.spec_from_file_location(
    "index_workspace_model", root / "model.py"
)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)
module.default_dtype = torch.bfloat16
baseline_revision = "cc97960"
baseline_source = subprocess.check_output(
    ["git", "show", baseline_revision + ":python/ds41_indexer.py"]
)
previous = types.ModuleType("index_workspace_before")
exec(
    compile(baseline_source, baseline_revision + ":python/ds41_indexer.py", "exec"),
    previous.__dict__,
)
torch.set_num_threads(32)
torch.manual_seed(4951017)
report = dict(
    status="setup",
    scope=__doc__,
    baseline_revision=baseline_revision,
    baseline_sha256=hashlib.sha256(baseline_source).hexdigest(),
    cases=[],
)


def save():
    a.report.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    with torch.inference_mode(), torch.device("cuda"):
        args = module.ModelArgs(
            dim=128,
            q_lora_rank=128,
            index_n_heads=32,
            index_head_dim=128,
            head_dim=128,
            rope_head_dim=64,
            compress_ratios=(2,),
            kv_source_layers=(0,),
            index_topk=512,
            candidate_source_layer=-1,
            max_seq_len=65536,
            max_batch_size=1,
        )
        with module.set_dtype(torch.bfloat16):
            base = module.Indexer(args, 0)
        for v in base.parameters():
            v.normal_(0, 0.1)
        base.freqs_cis = module.precompute_freqs_cis(64, 65536, 0, 10000, 1, 32, 1)
        module.shared_attn = module.SharedAttentionRuntime()
        module.shared_attn.index_k = (
            torch.randn(1, 32768, 128, dtype=torch.bfloat16) * 0.1
        )
        kernels.fp4_act_quant(module.shared_attn.index_k, 32, True)
        x = torch.randn(1, 8192, 128, dtype=torch.bfloat16) * 0.1
        qr = torch.randn_like(x)
        scorer = FusedIndexerScore()
        selector = StableIndexTopK()
        measurement = {}

        def backend(*args, **kwargs):
            if measurement.pop("pending", False):
                torch.cuda.synchronize()
                measurement["pre_tile_peak_bytes"] = (
                    torch.cuda.max_memory_allocated() - measurement["call_baseline"]
                )
                measurement["tile_baseline"] = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            return scorer(*args, **kwargs)

        before = previous.QueryTiledIndexer(
            base,
            module,
            workspace_bytes=256 << 20,
            score_backend=backend,
            selector=selector,
        )
        after = QueryTiledIndexer(
            base,
            module,
            workspace_bytes=256 << 20,
            score_backend=backend,
            selector=selector,
        )
        if a.compiled_activation:
            after.activation_quantizer = torch.compile(
                kernels.fp4_act_quant,
                fullgraph=True,
                dynamic=False,
                options={"triton.cudagraphs": False},
            )
        report["compiled_activation"] = a.compiled_activation
        expected = None
        for label, op in (
            ("before", before),
            ("after", after),
            ("after", after),
            ("before", before),
        ):
            # Prepare all compiled row/tail variants outside timed region.
            warm = op._queries(base, x, qr, 57344, 128)
            torch.cuda.synchronize()
            if expected is None:
                expected = warm.clone()
            assert torch.equal(warm, expected)
            del warm
            loads = op.tiles
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            measurement.update(pending=True, call_baseline=baseline)
            start = time.monotonic()
            out = op._queries(base, x, qr, 57344, 128)
            torch.cuda.synchronize()
            elapsed = time.monotonic() - start
            peak = torch.cuda.max_memory_allocated() - measurement["tile_baseline"]
            assert torch.equal(out, expected)
            case = dict(
                mode=label,
                seconds=elapsed,
                tiles=op.tiles - loads,
                tile_additional_torch_peak_bytes=peak,
                pre_tile_additional_torch_peak_bytes=measurement["pre_tile_peak_bytes"],
                exact=True,
                stats=op.stats(),
            )
            # Full-sequence QAT/query preparation is outside tile admission.
            assert peak <= op.peak_workspace <= 256 << 20, case
            report["cases"].append(case)
            save()
            print(json.dumps(case), flush=True)
            del out
    report["status"] = "PASS"
except BaseException as error:
    report.update(status="failed", error=repr(error))
    raise
finally:
    save()
