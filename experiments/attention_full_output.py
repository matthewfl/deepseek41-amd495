"""Isolated full-output experiment: reuse QK/softmax for both output halves.

Based on ds41_attention_kernel.py at1c649e4; not a serving default.
AMD-sized experimental adaptation of DeepSeek's released TileLang attention.

Adapted from official inference/kernel.py (DeepSeek MIT; see
third_party/licenses/DeepSeek-MIT.txt). Preserves 64-key online softmax and
unnormalized BF16 probabilities; changes head/dimension tiling and dot order.
Not selected by the serving runtime until numerical/performance qualification.
"""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
import tilelang
import tilelang.language as T


WAVE32_REDUCTION = (
    Path(__file__).resolve().parents[1] / "src/hip/tilelang_wave32_reduce.h"
).read_text()


@tilelang.jit(
    pass_configs={
        tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
        tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
    }
)
def build_full_output(
    h: int, d: int, scale: float, debug: bool = False, head_tile: int = 32
):
    assert h % 32 == 0 and d == 512
    b, m, n, topk = (T.symbolic(x) for x in ("b", "m", "n", "topk"))
    bh, dk, block = head_tile, 256, 64
    assert bh in (16, 32) and h % bh == 0
    parts = d // dk

    @T.prim_func
    def run(
        q: T.Tensor[(b, m, h, d), "bfloat16"],
        kv: T.Tensor[(b, n, d), "bfloat16"],
        out: T.Tensor[(b, m, h, d), "bfloat16"],
        sink: T.Tensor[(h,), "float32"],
        ids: T.Tensor[(b, m, topk), "int32"],
    ):
        with T.Kernel(m, h // bh, b, threads=256) as (pos, head, batch_part):
            T.import_source(WAVE32_REDUCTION)
            batch = batch_part
            qs = T.alloc_shared((bh, dk), "bfloat16")
            ks = T.alloc_shared((block, dk), "bfloat16")
            ps = T.alloc_shared((bh, block), "bfloat16")
            scores = T.alloc_fragment((bh, block), "float32")
            acc0 = T.alloc_fragment((bh, dk), "float32")
            acc1 = T.alloc_fragment((bh, dk), "float32")
            maximum = T.alloc_fragment((bh,), "float32")
            previous = T.alloc_fragment((bh,), "float32")
            rescale = T.alloc_fragment((bh,), "float32")
            denominator = T.alloc_fragment((bh,), "float32")
            sums = T.alloc_fragment((bh,), "float32")
            idx = T.alloc_shared((block,), "int32")
            T.clear(acc0)
            T.clear(acc1)
            T.clear(denominator)
            T.fill(maximum, -1e30)
            for tile in T.serial(T.ceildiv(topk, block)):
                for j in T.Parallel(block):
                    idx[j] = T.if_then_else(
                        tile * block + j < topk, ids[batch, pos, tile * block + j], -1
                    )
                T.clear(scores)
                for part in T.serial(parts):
                    T.copy(
                        q[
                            batch,
                            pos,
                            head * bh : (head + 1) * bh,
                            part * dk : (part + 1) * dk,
                        ],
                        qs,
                    )
                    for i, j in T.Parallel(block, dk):
                        ks[i, j] = T.if_then_else(
                            idx[i] != -1, kv[batch, idx[i], part * dk + j], 0
                        )
                    T.gemm(
                        qs,
                        ks,
                        scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                for i, j in T.Parallel(bh, block):
                    scores[i, j] = T.if_then_else(
                        idx[j] != -1, scores[i, j] * scale, -T.infinity("float32")
                    )
                T.copy(maximum, previous)
                T.reduce_max(scores, maximum, dim=1, clear=True)
                for i in T.Parallel(bh):
                    maximum[i] = T.max(previous[i], maximum[i])
                    rescale[i] = T.exp(previous[i] - maximum[i])
                for i, j in T.Parallel(bh, block):
                    scores[i, j] = T.exp(scores[i, j] - maximum[i])
                T.reduce_sum(scores, sums, dim=1)
                for i in T.Parallel(bh):
                    denominator[i] = denominator[i] * rescale[i] + sums[i]
                T.copy(scores, ps)
                for i, j in T.Parallel(bh, dk):
                    acc0[i, j] *= rescale[i]
                    acc1[i, j] *= rescale[i]
                for i, j in T.Parallel(block, dk):
                    ks[i, j] = T.if_then_else(idx[i] != -1, kv[batch, idx[i], j], 0)
                T.gemm(ps, ks, acc0, policy=T.GemmWarpPolicy.FullRow)
                for i, j in T.Parallel(block, dk):
                    ks[i, j] = T.if_then_else(
                        idx[i] != -1, kv[batch, idx[i], dk + j], 0
                    )
                T.gemm(ps, ks, acc1, policy=T.GemmWarpPolicy.FullRow)
            for i in T.Parallel(bh):
                denominator[i] += T.exp(sink[head * bh + i] - maximum[i])
            for i, j in T.Parallel(bh, dk):
                out[batch, pos, head * bh + i, j] = acc0[i, j] / denominator[i]
                out[batch, pos, head * bh + i, dk + j] = acc1[i, j] / denominator[i]

    return run


def sparse_attn(q, kv, sink, ids, scale, *, head_tile=32):
    import torch

    out = torch.empty_like(q)
    build_full_output(q.shape[2], q.shape[3], scale, head_tile=head_tile)(
        q, kv, out, sink, ids
    )
    return out
