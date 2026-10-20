"""Isolated score-reuse kernel with 16 heads, 128 keys and four output quarters.

Based on ds41_attention_kernel.py at1c649e4; DeepSeek MIT attribution/licenses
in that module apply. Online softmax remains in64-key order, not128-key order.
"""

from pathlib import Path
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
def build_quad(h: int, d: int, scale: float):
    assert h % 16 == 0 and d == 512
    b, m, n, topk = (T.symbolic(x) for x in ("b", "m", "n", "topk"))
    bh, dk, block = 16, 128, 128

    @T.prim_func
    def run(
        q: T.Tensor[(b, m, h, d), "bfloat16"],
        kv: T.Tensor[(b, n, d), "bfloat16"],
        out: T.Tensor[(b, m, h, d), "bfloat16"],
        sink: T.Tensor[(h,), "float32"],
        ids: T.Tensor[(b, m, topk), "int32"],
    ):
        with T.Kernel(m, h // bh, b, threads=256) as (pos, head, batch):
            T.import_source(WAVE32_REDUCTION)
            qs = T.alloc_shared((bh, dk), "bfloat16")
            ks = T.alloc_shared((block, dk), "bfloat16")
            ps = T.alloc_shared((bh, 64), "bfloat16")
            all_scores = T.alloc_fragment((bh, block), "float32")
            scores = T.alloc_fragment((bh, 64), "float32")
            score_exchange = T.alloc_shared((bh, block), "float32")
            a0 = T.alloc_fragment((bh, dk), "float32")
            a1 = T.alloc_fragment((bh, dk), "float32")
            a2 = T.alloc_fragment((bh, dk), "float32")
            a3 = T.alloc_fragment((bh, dk), "float32")
            maximum = T.alloc_fragment((bh,), "float32")
            previous = T.alloc_fragment((bh,), "float32")
            denominator = T.alloc_fragment((bh,), "float32")
            rescale = T.alloc_fragment((bh,), "float32")
            sums = T.alloc_fragment((bh,), "float32")
            idx = T.alloc_shared((block,), "int32")
            state_max = T.alloc_shared((bh,), "float32")
            state_den = T.alloc_shared((bh,), "float32")
            state_scale = T.alloc_shared((bh,), "float32")
            T.clear(a0)
            T.clear(a1)
            T.clear(a2)
            T.clear(a3)
            T.clear(state_den)
            T.fill(state_max, -1e30)
            for tile in T.serial(T.ceildiv(topk, block)):
                for j in T.Parallel(block):
                    idx[j] = T.if_then_else(
                        tile * block + j < topk, ids[batch, pos, tile * block + j], -1
                    )
                T.clear(all_scores)
                for part in T.serial(4):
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
                        all_scores,
                        transpose_B=True,
                        policy=T.GemmWarpPolicy.FullRow,
                    )
                T.copy(all_scores, score_exchange)
                for segment in T.serial(2):
                    for i, j in T.Parallel(bh, 64):
                        scores[i, j] = T.if_then_else(
                            idx[segment * 64 + j] != -1,
                            score_exchange[i, segment * 64 + j] * scale,
                            -T.infinity("float32"),
                        )
                    T.copy(state_max, previous)
                    T.copy(state_den, denominator)
                    T.reduce_max(scores, maximum, dim=1, clear=True)
                    for i in T.Parallel(bh):
                        maximum[i] = T.max(previous[i], maximum[i])
                        rescale[i] = T.exp(previous[i] - maximum[i])
                    for i, j in T.Parallel(bh, 64):
                        scores[i, j] = T.exp(scores[i, j] - maximum[i])
                    T.reduce_sum(scores, sums, dim=1)
                    for i in T.Parallel(bh):
                        denominator[i] = denominator[i] * rescale[i] + sums[i]
                    T.copy(denominator, state_den)
                    T.copy(maximum, state_max)
                    T.copy(rescale, state_scale)
                    T.copy(scores, ps)
                    for i, j in T.Parallel(bh, dk):
                        a0[i, j] *= state_scale[i]
                        a1[i, j] *= state_scale[i]
                        a2[i, j] *= state_scale[i]
                        a3[i, j] *= state_scale[i]
                    for part in T.serial(4):
                        for i, j in T.Parallel(64, dk):
                            ks[i, j] = T.if_then_else(
                                idx[segment * 64 + i] != -1,
                                kv[batch, idx[segment * 64 + i], part * dk + j],
                                0,
                            )
                        if part == 0:
                            T.gemm(ps, ks[:64, :], a0, policy=T.GemmWarpPolicy.FullRow)
                        elif part == 1:
                            T.gemm(ps, ks[:64, :], a1, policy=T.GemmWarpPolicy.FullRow)
                        elif part == 2:
                            T.gemm(ps, ks[:64, :], a2, policy=T.GemmWarpPolicy.FullRow)
                        else:
                            T.gemm(ps, ks[:64, :], a3, policy=T.GemmWarpPolicy.FullRow)
            for i in T.Parallel(bh):
                state_den[i] += T.exp(sink[head * bh + i] - state_max[i])
            for i, j in T.Parallel(bh, dk):
                out[batch, pos, head * bh + i, j] = a0[i, j] / state_den[i]
                out[batch, pos, head * bh + i, dk + j] = a1[i, j] / state_den[i]
                out[batch, pos, head * bh + i, 2 * dk + j] = a2[i, j] / state_den[i]
                out[batch, pos, head * bh + i, 3 * dk + j] = a3[i, j] / state_den[i]

    return run


def sparse_attn(q, kv, sink, ids, scale, **kwargs):
    import torch

    out = torch.empty_like(q)
    build_quad(q.shape[2], q.shape[3], scale)(q, kv, out, sink, ids)
    return out
