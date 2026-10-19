"""AMD-sized experimental adaptation of DeepSeek's released TileLang attention.

Adapted from official inference/kernel.py (DeepSeek MIT; see
third_party/licenses/DeepSeek-MIT.txt). Preserves 64-key online softmax and
unnormalized BF16 probabilities; changes head/dimension tiling and dot order.
Not selected by the serving runtime until numerical/performance qualification.
"""
from pathlib import Path
import tilelang
import tilelang.language as T


WAVE32_REDUCTION = (Path(__file__).resolve().parents[1] / "src/hip/tilelang_wave32_reduce.h").read_text()

@tilelang.jit(pass_configs={
    tilelang.PassConfigKey.TL_DISABLE_WARP_SPECIALIZED: True,
    tilelang.PassConfigKey.TL_DISABLE_TMA_LOWER: True,
})
def build_attention(h: int, d: int, scale: float, debug: bool = False):
    assert h % 32 == 0 and d == 512
    b, m, n, topk = (T.symbolic(x) for x in ('b', 'm', 'n', 'topk'))
    bh, dk, block = 32, 256, 64
    parts = d // dk

    @T.prim_func
    def run(q: T.Tensor[(b, m, h, d), 'bfloat16'],
            kv: T.Tensor[(b, n, d), 'bfloat16'],
            out: T.Tensor[(b, m, h, d), 'bfloat16'],
            sink: T.Tensor[(h,), 'float32'],
            ids: T.Tensor[(b, m, topk), 'int32']):
        with T.Kernel(m, h // bh, b * 2, threads=256) as (pos, head, batch_part):
            T.import_source(WAVE32_REDUCTION)
            batch = batch_part // 2
            output_part = batch_part % 2
            qs = T.alloc_shared((bh, dk), 'bfloat16')
            ks = T.alloc_shared((block, dk), 'bfloat16')
            ps = T.alloc_shared((bh, block), 'bfloat16')
            scores = T.alloc_fragment((bh, block), 'float32')
            acc = T.alloc_fragment((bh, dk), 'float32')
            maximum = T.alloc_fragment((bh,), 'float32')
            previous = T.alloc_fragment((bh,), 'float32')
            rescale = T.alloc_fragment((bh,), 'float32')
            denominator = T.alloc_fragment((bh,), 'float32')
            sums = T.alloc_fragment((bh,), 'float32')
            idx = T.alloc_shared((block,), 'int32')
            T.clear(acc)
            T.clear(denominator)
            T.fill(maximum, -1e30)
            for tile in T.serial(T.ceildiv(topk, block)):
                for j in T.Parallel(block):
                    idx[j] = T.if_then_else(tile*block+j < topk, ids[batch,pos,tile*block+j], -1)
                T.clear(scores)
                for part in T.unroll(parts):
                    T.copy(q[batch,pos,head*bh:(head+1)*bh,part*dk:(part+1)*dk], qs)
                    for i,j in T.Parallel(block,dk):
                        ks[i,j] = T.if_then_else(idx[i] != -1, kv[batch,idx[i],part*dk+j], 0)
                    T.gemm(qs,ks,scores,transpose_B=True,policy=T.GemmWarpPolicy.FullRow)
                for i,j in T.Parallel(bh,block):
                    scores[i,j] = T.if_then_else(idx[j] != -1, scores[i,j]*scale, -T.infinity('float32'))
                T.copy(maximum, previous)
                T.reduce_max(scores,maximum,dim=1,clear=True)
                for i in T.Parallel(bh):
                    maximum[i] = T.max(previous[i], maximum[i])
                    rescale[i] = T.exp(previous[i]-maximum[i])
                for i,j in T.Parallel(bh,block):
                    scores[i,j] = T.exp(scores[i,j]-maximum[i])
                T.reduce_sum(scores,sums,dim=1)
                for i in T.Parallel(bh):
                    denominator[i] = denominator[i]*rescale[i]+sums[i]
                T.copy(scores,ps)
                for i,j in T.Parallel(bh,dk):
                    acc[i,j] *= rescale[i]
                for i,j in T.Parallel(block,dk):
                    ks[i,j] = T.if_then_else(idx[i] != -1,kv[batch,idx[i],output_part*dk+j],0)
                T.gemm(ps,ks,acc,policy=T.GemmWarpPolicy.FullRow)
            for i in T.Parallel(bh):
                denominator[i] += T.exp(sink[head*bh+i]-maximum[i])
            for i,j in T.Parallel(bh,dk):
                out[batch,pos,head*bh+i,output_part*dk+j] = acc[i,j]/denominator[i]
            if debug:
                if output_part == 0:
                    for i,j in T.Parallel(bh,block):
                        out[batch,pos,head*bh+i,j] = scores[i,j]
                    for i in T.Parallel(bh):
                        out[batch,pos,head*bh+i,64] = denominator[i]
                        out[batch,pos,head*bh+i,65] = maximum[i]
    return run


def sparse_attn(q, kv, sink, ids, scale):
    import torch
    out = torch.empty_like(q)
    build_attention(q.shape[2],q.shape[3],scale)(q,kv,out,sink,ids)
    return out
