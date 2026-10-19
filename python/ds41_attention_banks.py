"""Bounded selected-KV gathering with existing Inductor and attention kernels.

Read only selected rows from the window/compressed banks instead of copying the
entire prefix. Logical IDs retain their original combined-bank interpretation.
Large prefills fall back to the existing concatenated attention path.
"""

import hashlib
import math
import operator
from pathlib import Path
import torch
from ds41_attention_kernel import sparse_attn


def gather_selected(window, compressed, ids):
    batch = torch.arange(ids.shape[0], device=ids.device).view(-1, 1, 1)
    window_ids = ids.clamp(0, window.shape[1] - 1).long()
    compressed_ids = (ids - window.shape[1]).clamp(0, compressed.shape[1] - 1).long()
    gathered = torch.where(
        (ids < window.shape[1]).unsqueeze(-1),
        window[batch, window_ids],
        compressed[batch, compressed_ids],
    )
    local_ids = torch.arange(ids.shape[-1], device=ids.device, dtype=torch.int32)
    local_ids = torch.where(ids >= 0, local_ids, -1)
    return gathered, local_ids


class GatheredKVAttention:
    def __init__(self, *, workspace_bytes=32 << 20, max_rows=16, attention=None):
        self.workspace = operator.index(workspace_bytes)
        self.max_rows = operator.index(max_rows)
        if self.workspace < 1 or not 1 <= self.max_rows <= 16:
            raise ValueError("bounded gather workspace and1..16query rows required")
        self.attention = attention or sparse_attn
        self.gather = torch.compile(
            gather_selected,
            fullgraph=True,
            dynamic=True,
            options={"triton.cudagraphs": False},
        )
        self.calls = self.fallbacks = self.peak_workspace = 0
        self.identity = dict(
            mode="selected_two_bank_kv",
            implementation_sha256=hashlib.sha256(
                Path(__file__).read_bytes()
            ).hexdigest(),
            max_rows=self.max_rows,
            workspace_budget_bytes=self.workspace,
        )

    def __call__(self, q, window, compressed, sink, ids, scale):
        if (
            q.ndim != 4
            or window.ndim != 3
            or compressed.ndim != 3
            or ids.ndim != 3
            or q.shape[:2] != ids.shape[:2]
            or q.shape[0] != window.shape[0]
            or q.shape[0] != compressed.shape[0]
            or q.shape[-1] != window.shape[-1]
            or q.shape[-1] != compressed.shape[-1]
            or q.shape[-1] != 512
            or q.shape[2] % 32
            or q.shape[2] < 1
            or not window.shape[1]
            or not ids.shape[-1]
            or sink.shape != (q.shape[2],)
            or sink.dtype != torch.float32
            or ids.dtype != torch.int32
            or any(t.dtype != torch.bfloat16 for t in (q, window, compressed))
            or q.device.type != "cuda"
            or any(t.device != q.device for t in (window, compressed, ids, sink))
            or not math.isfinite(scale)
            or scale <= 0
        ):
            raise ValueError(
                "matching same-device BF16 KV banks and valid attention operands required"
            )
        rows = q.shape[0] * q.shape[1]
        # Conservatively charge gathered output plus two eager-sized candidate
        # gathers, indices and a possible contiguous query. Source banks stay put.
        charge = ids.numel() * (q.shape[-1] * 6 + 24) + q.numel() * 2
        if (
            not 1 <= rows <= self.max_rows
            or charge > self.workspace
            or not compressed.shape[1]
        ):
            self.fallbacks += 1
            return self.attention(
                q.contiguous(),
                torch.cat((window, compressed), dim=1),
                sink.contiguous(),
                ids.contiguous(),
                scale,
            )
        gathered, local_ids = self.gather(window, compressed, ids)
        output = self.attention(
            q.reshape(rows, 1, q.shape[2], q.shape[3]).contiguous(),
            gathered.reshape(rows, ids.shape[-1], q.shape[-1]),
            sink.contiguous(),
            local_ids.reshape(rows, 1, ids.shape[-1]),
            scale,
        )
        self.calls += 1
        self.peak_workspace = max(self.peak_workspace, charge)
        return output.reshape(q.shape)

    def stats(self):
        return dict(
            **self.identity,
            calls=self.calls,
            fallbacks=self.fallbacks,
            peak_workspace_bytes=self.peak_workspace,
        )
