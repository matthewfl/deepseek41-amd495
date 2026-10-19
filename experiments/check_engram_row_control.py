"""Actual Engram gate equations with random projected KV; no model weight load.

Identity embed/projection isolate the F32 reductions and BF16 output boundary.
"""

import importlib.util
import json
from pathlib import Path
import sys
import torch
import ds41_official_kernels as kernels
from ds41_model import attention_chunk

torch.set_num_threads(32)
torch.manual_seed(4951017)
checkpoint = Path("/home/llm-server/llm-lab/models/DeepSeek-V4.1-Flash-1017")
sys.path.insert(0, str(checkpoint / "inference"))
sys.modules["kernel"] = kernels
spec = importlib.util.spec_from_file_location(
    "ds41_engram_gate_probe", checkpoint / "inference/model.py"
)
m = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = m
spec.loader.exec_module(m)
path = Path("records/engram-row-control.json")
report = dict(status="running", scope=__doc__, cases=[])


def save():
    path.write_text(json.dumps(report, indent=2) + "\n")


save()
try:
    with torch.inference_mode(), torch.device("cuda"):
        module = m.Engram.__new__(m.Engram)
        torch.nn.Module.__init__(module)
        module.dim, module.hc_mult, module.eps, module.clamp_value = (
            5120,
            4,
            1e-20,
            1e-6,
        )
        module.embed = torch.nn.Identity()
        module.wkv = torch.nn.Identity()
        module.q_weight = torch.ones(4, 5120, dtype=torch.bfloat16)
        module.k_weight = torch.randn(4, 5120, dtype=torch.bfloat16)
        original = m.Engram.forward
        for case in range(8):
            x = torch.randn(1, 5, 4, 5120, dtype=torch.bfloat16)
            projected = torch.randn(1, 5, 1, 25600, dtype=torch.bfloat16)
            mask = torch.tensor([[True, False, True, True, True]]) if case % 2 else None
            expected = torch.cat(
                [
                    original(
                        module,
                        x[:, i : i + 1],
                        projected[:, i : i + 1],
                        None if mask is None else mask[:, i : i + 1],
                    )
                    for i in range(5)
                ],
                dim=1,
            )
            unwrapped = module(x, projected, mask)
            with attention_chunk(m, 5):
                actual = module(x, projected, mask)
            assert m.Engram.forward is original and torch.equal(actual, expected)
            report["cases"].append(
                dict(
                    case=case,
                    masked=mask is not None,
                    exact=True,
                    original_batch_nonexact_values=int((unwrapped != expected).sum()),
                )
            )
            save()
        report["status"] = "component_pass"
        save()
except BaseException as error:
    report.update(status="failed", error=repr(error))
    save()
    raise
