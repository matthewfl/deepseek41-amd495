"""Operator bridge for the official checkpoint's inference/model.py.

Import this as `kernel` in an isolated execution-host process before importing
that model. The quantized linear operators use native packed HIP kernels.
The attention/HC/FP4 KV operations below port the official reference semantics
to bounded PyTorch operations. They are correctness implementations, not tuned
attention kernels. See third_party/licenses/DeepSeek-MIT.txt for attribution.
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


def fp4_act_quant(x, block_size=32, inplace=False, scale_dtype=torch.float8_e8m0fnu):
    if x.dtype != torch.bfloat16 or block_size not in (16, 32) or x.ndim < 1 or not x.numel() or x.shape[-1] % block_size:
        raise ValueError('FP4 activation quantization requires nonempty BF16 block16/32 rows')
    if scale_dtype not in (torch.float8_e8m0fnu, torch.float8_e4m3fn):
        raise ValueError('unsupported FP4 activation scale dtype')
    blocks = x.float().reshape(*x.shape[:-1], x.shape[-1] // block_size, block_size)
    maximum = blocks.abs().amax(-1)
    if scale_dtype == torch.float8_e4m3fn:
        scale = (maximum.clamp_min(6 * 2**-9) / 6).to(scale_dtype).float()
        stored_scale = scale.to(scale_dtype)
    else:
        normalized = maximum.clamp_min(6 * 2**-126) * (1.0 / 6)
        mantissa, exponent = torch.frexp(normalized)
        power = exponent - (mantissa == .5).int()
        scale = torch.ldexp(torch.ones_like(maximum), power)
        stored_scale = (power + 127).to(torch.uint8).view(scale_dtype)
    value = (blocks / scale.unsqueeze(-1)).clamp(-6, 6)
    boundaries = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5], device=x.device)
    magnitude = value.abs().contiguous()
    code = torch.bucketize(magnitude, boundaries)
    tie_boundary = boundaries[code.clamp_max(6)]
    code += ((magnitude == tie_boundary) & ((code & 1) != 0)).long()
    code = code.to(torch.uint8) | (torch.signbit(value).to(torch.uint8) << 3)
    if inplace:
        table = torch.tensor([0, .5, 1, 1.5, 2, 3, 4, 6], device=x.device)
        decoded = table[(code & 7).long()]
        decoded = torch.where((code & 8) != 0, -decoded, decoded)
        x.copy_((decoded * scale.unsqueeze(-1)).reshape(x.shape).to(x.dtype))
        return x
    flat = code.reshape(*x.shape)
    packed = flat[..., ::2] | (flat[..., 1::2] << 4)
    return packed.contiguous().view(torch.float4_e2m1fn_x2), stored_scale


def hc_split_sinkhorn(mixes, hc_scale, hc_base, hc_mult=4, sinkhorn_iters=20, eps=1e-6):
    import math
    width = (2 + hc_mult) * hc_mult
    if hc_mult <= 0 or sinkhorn_iters < 1 or not math.isfinite(eps) or eps <= 0:
        raise ValueError('invalid hyperconnection configuration')
    if mixes.ndim != 3 or mixes.shape[-1] != width or hc_scale.shape != (3,) or hc_base.shape != (width,):
        raise ValueError('invalid hyperconnection tensor shapes')
    if any(t.dtype != torch.float32 or t.device != mixes.device for t in (mixes, hc_scale, hc_base)):
        raise ValueError('hyperconnection operands require same-device F32')
    pre = torch.sigmoid(mixes[..., :hc_mult] * hc_scale[0] + hc_base[:hc_mult]) + eps
    post = 2 * torch.sigmoid(mixes[..., hc_mult:2*hc_mult] * hc_scale[1] + hc_base[hc_mult:2*hc_mult])
    comb = (mixes[..., 2*hc_mult:] * hc_scale[2] + hc_base[2*hc_mult:]).reshape(*mixes.shape[:-1], hc_mult, hc_mult)
    comb = comb.softmax(-1) + eps
    comb = comb / (comb.sum(-2, keepdim=True) + eps)
    for _ in range(sinkhorn_iters - 1):
        comb = comb / (comb.sum(-1, keepdim=True) + eps)
        comb = comb / (comb.sum(-2, keepdim=True) + eps)
    return pre, post, comb


def sparse_attn(q, kv, attn_sink, topk_idxs, softmax_scale):
    import math
    if q.ndim != 4 or kv.ndim != 3 or topk_idxs.ndim != 3:
        raise ValueError('invalid sparse attention rank')
    b, sequence, heads, dim = q.shape
    if kv.shape[0] != b or kv.shape[2] != dim or topk_idxs.shape[:2] != (b, sequence) or attn_sink.shape != (heads,):
        raise ValueError('invalid sparse attention shapes')
    if q.dtype != torch.bfloat16 or kv.dtype != torch.bfloat16 or attn_sink.dtype != torch.float32 or topk_idxs.dtype != torch.int32:
        raise ValueError('invalid sparse attention dtypes')
    if any(t.device != q.device for t in (kv, attn_sink, topk_idxs)) or not math.isfinite(softmax_scale) or softmax_scale <= 0:
        raise ValueError('invalid sparse attention device/scale')
    if not topk_idxs.shape[-1]:
        return torch.zeros_like(q)
    if not kv.shape[1]:
        raise ValueError('nonempty attention index list requires KV storage')
    result = torch.empty_like(q)
    # Bound gathered KV and score temporaries independently of total prompt
    # length. Preserve the original 64-key online softmax and BF16 probability
    # rounding before value accumulation (ordinary SDPA is not equivalent).
    for begin in range(0, sequence, 16):
        end = min(sequence, begin + 16)
        query = q[:, begin:end].float()
        maximum = torch.full((b, end-begin, heads), -1e30, dtype=torch.float32, device=q.device)
        denominator = torch.zeros_like(maximum)
        output = torch.zeros_like(query)
        for key_begin in range(0, topk_idxs.shape[-1], 64):
            idx = topk_idxs[:, begin:end, key_begin:key_begin+64]
            safe = torch.where(idx == -1, 0, idx).long()
            selected = torch.gather(kv.unsqueeze(1).expand(-1, end-begin, -1, -1), 2,
                                    safe.unsqueeze(-1).expand(-1, -1, -1, dim)).float()
            scores = torch.einsum('bshd,bskd->bshk', query, selected) * softmax_scale
            scores = scores.masked_fill((idx == -1).unsqueeze(-2), -torch.inf)
            previous = maximum
            maximum = torch.maximum(maximum, scores.amax(-1))
            rescale = (previous - maximum).exp()
            probability = (scores - maximum.unsqueeze(-1)).exp()
            denominator = denominator * rescale + probability.sum(-1)
            output = output * rescale.unsqueeze(-1) + torch.einsum('bshk,bskd->bshd', probability.to(torch.bfloat16).float(), selected)
        denominator = denominator + (attn_sink - maximum).exp()
        result[:, begin:end] = (output / denominator.unsqueeze(-1)).to(q.dtype)
    return result
