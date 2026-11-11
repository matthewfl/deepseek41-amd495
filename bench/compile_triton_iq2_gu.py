#!/usr/bin/env python3
"""Compile-only IQ2 fused-GU scheduling discriminator, never initialize a GPU.

Private identity-routed tile, not an engine adapter. Exact decoder expressions
and BF16 operand boundary; changed F32 reduction order requires later oracles.
"""
import argparse
import hashlib
import json
from pathlib import Path

import triton
import triton.language as tl
from triton.backends.compiler import GPUTarget
from triton.compiler import ASTSource


@triton.jit
def decode(Q, Grid, Signs, row, k, K: tl.constexpr):
    block = row * (K // 256) + k // 256
    group = k % 256 // 32
    lane = k % 32 // 8
    elem = k % 8
    scale = tl.load((Q + block * 66).to(tl.pointer_type(tl.float16))).to(tl.float32)
    qs = Q + block * 66 + 2 + group * 8
    # Four original uint16 payload words, without unaligned uint32 loads.
    a = tl.load(qs.to(tl.pointer_type(tl.uint16))).to(tl.uint32)
    a |= tl.load((qs + 2).to(tl.pointer_type(tl.uint16))).to(tl.uint32) << 16
    c = tl.load((qs + 4).to(tl.pointer_type(tl.uint16))).to(tl.uint32)
    c |= tl.load((qs + 6).to(tl.pointer_type(tl.uint16))).to(tl.uint32) << 16
    grid = tl.load(Grid + ((a >> (lane * 8)) & 255))
    magnitude = ((grid >> (elem * 8)) & 255).to(tl.float32)
    sign = tl.load(Signs + ((c >> (7 * lane)) & 127))
    d = (scale * (0.5 + (c >> 28).to(tl.float32))) * 0.25
    value = (d * magnitude) * tl.where((sign & (1 << elem)) != 0, -1., 1.)
    return value.to(tl.bfloat16)


@triton.jit
def decode_packed(Q, Grid, Signs, rows, start, K: tl.constexpr,
                  BM: tl.constexpr, BK: tl.constexpr):
    # Compute packet addresses and shared scale/sign/grid once per eight
    # weights, then broadcast their eight elements. Preserve original order.
    k = start + 8 * tl.arange(0, BK // 8)
    block = rows[:, None] * (K // 256) + k[None, :] // 256
    group = k[None, :] % 256 // 32
    lane = k[None, :] % 32 // 8
    scale = tl.load((Q + block * 66).to(tl.pointer_type(tl.float16))).to(tl.float32)
    qs = Q + block * 66 + 2 + group * 8
    a = tl.load(qs.to(tl.pointer_type(tl.uint16))).to(tl.uint32)
    a |= tl.load((qs + 2).to(tl.pointer_type(tl.uint16))).to(tl.uint32) << 16
    c = tl.load((qs + 4).to(tl.pointer_type(tl.uint16))).to(tl.uint32)
    c |= tl.load((qs + 6).to(tl.pointer_type(tl.uint16))).to(tl.uint32) << 16
    grid = tl.load(Grid + ((a >> (lane * 8)) & 255))
    sign = tl.load(Signs + ((c >> (7 * lane)) & 127))
    d = (scale * (0.5 + (c >> 28).to(tl.float32))) * 0.25
    elem = tl.arange(0, 8)
    magnitude = ((grid[:, :, None] >> (elem[None, None, :] * 8)) & 255).to(tl.float32)
    value = (d[:, :, None] * magnitude) * tl.where(
        (sign[:, :, None] & (1 << elem[None, None, :])) != 0, -1., 1.)
    return tl.reshape(value.to(tl.bfloat16), (BM, BK))


@triton.jit
def decode_probe(Q, Y, Grid, Signs, K: tl.constexpr, B: tl.constexpr):
    index = tl.program_id(0) * B + tl.arange(0, B)
    tl.store(Y + index, decode(Q, Grid, Signs, index // K, index % K, K))


@triton.jit
def grouped_gu(G, U, X, Y, Grid, Signs, Ids, M: tl.constexpr, N: tl.constexpr,
               K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    expert = tl.program_id(2)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    queries = tl.program_id(1) * BN + tl.arange(0, BN)
    source = tl.load(Ids + expert * N + queries)
    kk = tl.arange(0, BK)
    gate = tl.full((BM, BN), 0, tl.float32)
    up = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, K, BK):
        k = start + kk
        g = decode(G + expert * M * (K // 256) * 66, Grid, Signs, rows[:, None], k[None, :], K)
        u = decode(U + expert * M * (K // 256) * 66, Grid, Signs, rows[:, None], k[None, :], K)
        x = tl.load(X + source[None, :] * K + k[:, None])
        gate = tl.dot(g, x, gate)
        up = tl.dot(u, x, up)
    gate = tl.minimum(gate, 10.)
    up = tl.maximum(tl.minimum(up, 10.), -10.)
    hidden = ((gate / (1. + tl.exp(-gate))) * up).to(tl.bfloat16)
    tl.store(Y + (expert * N + queries[None, :]) * M + rows[:, None], hidden)


@triton.jit
def grouped_gu_sequential(G, U, X, Y, Grid, Signs, Ids, M: tl.constexpr, N: tl.constexpr,
               K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
               PACKED: tl.constexpr = False):
    expert = tl.program_id(2)
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    queries = tl.program_id(1) * BN + tl.arange(0, BN)
    source = tl.load(Ids + expert * N + queries)
    kk = tl.arange(0, BK)
    gate = tl.full((BM, BN), 0, tl.float32)
    up = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, K, BK):
        k = start + kk
        if PACKED:
            g = decode_packed(G + expert * M * (K // 256) * 66, Grid, Signs, rows, start, K, BM, BK)
        else:
            g = decode(G + expert * M * (K // 256) * 66, Grid, Signs, rows[:, None], k[None, :], K)
        x = tl.load(X + source[None, :] * K + k[:, None])
        gate = tl.dot(g, x, gate)
        if PACKED:
            u = decode_packed(U + expert * M * (K // 256) * 66, Grid, Signs, rows, start, K, BM, BK)
        else:
            u = decode(U + expert * M * (K // 256) * 66, Grid, Signs, rows[:, None], k[None, :], K)
        up = tl.dot(u, x, up)
    gate = tl.minimum(gate, 10.)
    up = tl.maximum(tl.minimum(up, 10.), -10.)
    hidden = ((gate / (1. + tl.exp(-gate))) * up).to(tl.bfloat16)
    tl.store(Y + (expert * N + queries[None, :]) * M + rows[:, None], hidden)


@triton.jit
def fused_gu(G, U, X, Y, Grid, Signs, M: tl.constexpr, N: tl.constexpr,
             K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    queries = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    gate = tl.full((BM, BN), 0, tl.float32)
    up = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, K, BK):
        k = start + kk
        g = decode(G, Grid, Signs, rows[:, None], k[None, :], K)
        u = decode(U, Grid, Signs, rows[:, None], k[None, :], K)
        x = tl.load(X + queries[None, :] * K + k[:, None])
        gate = tl.dot(g, x, gate)
        up = tl.dot(u, x, up)
    gate = tl.minimum(gate, 10.)
    up = tl.maximum(tl.minimum(up, 10.), -10.)
    hidden = ((gate / (1. + tl.exp(-gate))) * up).to(tl.bfloat16)
    tl.store(Y + queries[None, :] * M + rows[:, None], hidden)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', type=Path)
    parser.add_argument('--stages', type=int, choices=(1, 2), default=2)
    parser.add_argument('--tile', type=int, choices=(64, 128), default=64)
    parser.add_argument('--query-tile', type=int, choices=(64, 128))
    parser.add_argument('--grouped-sequential', action='store_true')
    parser.add_argument('--packed', action='store_true')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    signature = {'G': '*u8', 'U': '*u8', 'X': '*bf16', 'Y': '*bf16',
                 'Grid': '*u64', 'Signs': '*u8'}
    constants = {'M': 2304, 'N': 128, 'K': 5120, 'BM': args.tile, 'BN': args.query_tile or args.tile, 'BK': 64}
    function = fused_gu
    if args.grouped_sequential:
        signature["Ids"] = "*i32"
        function = grouped_gu_sequential
        constants['PACKED'] = args.packed
    else:
        assert not args.packed
    compiled = triton.compile(ASTSource(function, signature, constants),
                              target=GPUTarget('hip', 'gfx1151', 32),
                              options={'num_warps': 8, 'num_stages': args.stages, 'enable_fp_fusion': False})
    pins = {}
    for name, value in compiled.asm.items():
        path = args.output / ('kernel.' + name)
        path.write_bytes(value if isinstance(value, bytes) else value.encode())
        pins[path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
    receipt = {'scope': 'compile only; no GPU, no numerical or performance qualification',
               'triton': triton.__version__, 'constants': constants,
               'metadata': compiled.metadata._asdict(), 'artifacts_sha256': pins,
               'source_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (args.output / 'receipt.json').write_text(json.dumps(receipt, indent=2, default=str) + '\n')
    print(json.dumps(receipt, indent=2, default=str))


if __name__ == '__main__':
    main()
