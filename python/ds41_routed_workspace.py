"""Conservative admission reservation for compiled routed FFN batches.

This plans tensor/workspace headroom; it is not an allocator or a claim that all
model-prefill temporaries fit. Weights, source activations, KV and derived dense
caches have separate owners. Shared expert pointwise work is conservatively
included even when its matmuls use bounded chunks.
"""

import operator


def routed_ffn_workspace(rows, dim, inter, topk, *, context_rows=None):
    rows, dim, inter, topk = map(operator.index, (rows, dim, inter, topk))
    context_rows = rows if context_rows is None else operator.index(context_rows)
    if not (
        1 <= rows <= 65536
        and rows <= context_rows
        and dim > 0
        and inter > 0
        and 1 <= topk <= 32
    ):
        raise ValueError("invalid routed workspace geometry")
    if max(rows * dim, rows * topk * inter) > 2**31 - 1:
        raise ValueError("routed activation exceeds native quantizer indexing")
    # Distinct liveness phases: gate/up plus fused hidden output; hidden QAT;
    # down output plus quantized hidden; down output plus eager shared FFN;
    # final combination. Include route/sort scratch, alignment and vendor scratch.
    per_row = (
        max(
            2 * dim + 6 * topk * inter,
            6 * topk * inter,
            2 * topk * (dim + inter),
            2 * topk * dim + 18 * inter + 2 * dim,
            2 * topk * dim + 10 * dim,
        )
        + 512 * topk
    )
    retained = (context_rows - rows) * dim * 2
    return rows * per_row + retained + (256 << 20)


def runtime_routed_workspace(runtime):
    pool = runtime.pool
    if getattr(pool, "routed_wmma", None) is None:
        return 0
    args = runtime.args
    rows = min(pool.routed_chunk_rows, args.max_seq_len)
    return routed_ffn_workspace(
        rows,
        args.dim,
        args.moe_inter_dim,
        args.n_activated_experts,
        context_rows=args.max_seq_len,
    )
