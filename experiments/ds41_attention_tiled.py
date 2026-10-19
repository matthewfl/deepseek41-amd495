"""Probe entry point for the opt-in AMD-sized TileLang kernel."""
import tilelang
import tilelang.language as T
from ds41_attention_kernel import build_attention, sparse_attn

@tilelang.jit
def build_qk(h: int, d: int):
    b,m,n,topk=(T.symbolic(x) for x in ('b','m','n','topk'))
    @T.prim_func
    def run(q:T.Tensor[(b,m,h,d),'bfloat16'],kv:T.Tensor[(b,n,d),'bfloat16'],ids:T.Tensor[(b,m,topk),'int32'],out:T.Tensor[(b,m,h,64),'float32']):
        with T.Kernel(m,h//16,b,threads=128) as (pos,head,batch):
            qs=T.alloc_shared((16,256),'bfloat16')
            ks=T.alloc_shared((64,256),'bfloat16')
            acc=T.alloc_fragment((16,64),'float32')
            T.clear(acc)
            for part in T.unroll(2):
                T.copy(q[batch,pos,head*16:(head+1)*16,part*256:(part+1)*256],qs)
                for i,j in T.Parallel(64,256):
                    ks[i,j]=T.if_then_else(i<topk,kv[batch,ids[batch,pos,i],part*256+j],0)
                T.gemm(qs,ks,acc,transpose_B=True,policy=T.GemmWarpPolicy.FullRow)
            T.copy(acc,out[batch,pos,head*16:(head+1)*16,:])
    return run
