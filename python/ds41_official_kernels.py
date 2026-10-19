"""Operator bridge for the official checkpoint's inference/model.py.

Import this as `kernel` in an isolated execution-host process before importing
that model. The quantized linear operators use native packed HIP kernels.
Attention/HC/FP4 activation-quantization integration is still pending: explicit
errors prevent silently substituting an incomplete full-model implementation.
"""
import torch
from ds41_native import NativeOps

_ops = None


def ops():
    global _ops
    if _ops is None:
        _ops = NativeOps()
    return _ops


def act_quant(x, block_size=128, scale_fmt=None, scale_dtype=torch.float32, inplace=False):
    if block_size != 32 or scale_fmt != 'ue8m0' or scale_dtype != torch.float8_e8m0fnu:
        raise NotImplementedError('bridge requires native block32 UE8M0 activation format')
    q, s = ops().quantize(x.contiguous())
    if inplace:
        scale = torch.ldexp(torch.ones_like(s, dtype=torch.float32), s.int()-127)
        expanded = (q.float().reshape(*s.shape, 32) * scale.unsqueeze(-1)).flatten(-2)
        x.copy_(expanded.to(torch.bfloat16))
        return x
    return q, s.view(torch.float8_e8m0fnu)


def fp4_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, act_block_size=128):
    if act_block_size != 32 or scale_dtype != torch.float8_e8m0fnu:
        raise NotImplementedError('bridge requires native block32 FP4 format')
    return ops().linear(a, a_s, b, b_s, bits=4)


def fp8_gemm(a, a_s, b, b_s, scale_dtype=torch.float32, block_size=128):
    if block_size != 32 or scale_dtype != torch.float8_e8m0fnu:
        raise NotImplementedError('bridge requires native block32 FP8 format')
    return ops().linear(a, a_s, b, b_s, bits=8)


def fp4_act_quant(*args, **kwargs):
    raise NotImplementedError('native FP4 KV round-trip integration pending')


def hc_split_sinkhorn(*args, **kwargs):
    raise NotImplementedError('native hyperconnection integration pending')


def sparse_attn(*args, **kwargs):
    raise NotImplementedError('native sparse attention integration pending')
