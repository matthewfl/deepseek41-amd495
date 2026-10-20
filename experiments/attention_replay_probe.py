"""Bounded A/B replay of a real last prefill tile; returns baseline output."""

import hashlib
from pathlib import Path
import time
import torch
from ds41_attention_full_output import build_full_output, sparse_attn


class AttentionReplayProbe:
    def __init__(self, original, *, scale, publish):
        self.original, self.publish = original, publish
        self.selected_calls = 0
        self.result = dict(
            status="waiting",
            verified_tiles=0,
            verified_queries=0,
            scope="All32 real2048-query tiles in first compressed64K prefill layer; ABBA timing on last tile is diagnostic overhead, not model TPS; baseline outputs continue through model.",
        )
        started = time.monotonic()
        compiled = build_full_output(64, 512, scale)
        self.result.update(
            prepare_seconds=time.monotonic() - started,
            candidate_source_sha256=hashlib.sha256(
                (
                    Path(__file__).resolve().parents[1]
                    / "python/ds41_attention_full_output.py"
                ).read_bytes()
            ).hexdigest(),
            generated_source_sha256=hashlib.sha256(
                compiled.get_kernel_source().encode()
            ).hexdigest(),
        )
        publish(self.result)

    def __call__(self, q, kv, sink, ids, scale):
        expected = self.original(q, kv, sink, ids, scale)
        if (
            ids.shape[-1] != 640
            or q.shape[1] != 2048
            or self.result["status"] == "complete"
        ):
            return expected
        self.selected_calls += 1
        if self.selected_calls < 32:
            actual = sparse_attn(q, kv, sink, ids, scale)
            assert torch.equal(actual.view(torch.int16), expected.view(torch.int16)), (
                "real tile",
                self.selected_calls,
            )
            self.result.update(
                status="checking",
                verified_tiles=self.selected_calls,
                verified_queries=self.selected_calls * 2048,
            )
            self.publish(self.result)
            return expected
        self.result.update(
            status="checking",
            q_shape=list(q.shape),
            kv_shape=list(kv.shape),
            ids_shape=list(ids.shape),
            selected_call=self.selected_calls,
        )
        self.publish(self.result)
        with torch.inference_mode():
            actual = sparse_attn(q, kv, sink, ids, scale)
            torch.cuda.synchronize()
            assert torch.isfinite(expected).all() and torch.isfinite(actual).all()
            exact = torch.equal(actual.view(torch.int16), expected.view(torch.int16))
            delta = actual.float() - expected.float()
            self.result.update(
                bit_exact=exact,
                nmse=float(
                    delta.square().sum()
                    / expected.float().square().sum().clamp_min(1e-30)
                ),
                max_abs=float(delta.abs().max()),
            )
            self.publish(self.result)
            assert exact, "real captured attention tile changed outputs"
            samples = []
            for label, fn in (
                ("baseline", self.original),
                ("candidate", sparse_attn),
                ("candidate", sparse_attn),
                ("baseline", self.original),
            ):
                torch.cuda.synchronize()
                start = time.monotonic()
                out = fn(q, kv, sink, ids, scale)
                torch.cuda.synchronize()
                elapsed = time.monotonic() - start
                assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
                samples.append(dict(mode=label, seconds=elapsed))
            for row in (0, 1024, 2047):
                out = sparse_attn(
                    q[:, row : row + 1].contiguous(),
                    kv,
                    sink,
                    ids[:, row : row + 1].contiguous(),
                    scale,
                )
                assert torch.equal(
                    out.view(torch.int16), expected[:, row : row + 1].view(torch.int16)
                ), ("row replay", row)
            self.result.update(
                status="complete",
                verified_tiles=32,
                verified_queries=65536,
                samples=samples,
                row_replay_exact=[0, 1024, 2047],
            )
            self.publish(self.result)
        return expected
