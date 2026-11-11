#!/usr/bin/env python3
"""CPU census of exact radix-128 INT8 encodings of captured BF16 blocks.

This is an encoding/operand budget, not an integer GEMM performance result.
Digits are signed [-127,127] with shared power-of-two scales; no rounding.
"""
import argparse
import collections
import hashlib
import json
from pathlib import Path

import numpy as np


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(4 << 20), b''):
            digest.update(block)
    return digest.hexdigest()


def widths(bits):
    exponent = ((bits >> 7) & 255).astype(np.int16)
    assert not np.any(exponent == 255), 'nonfinite BF16 sample'
    mantissa = (bits & 127).astype(np.int16) + np.where(exponent != 0, 128, 0)
    exponent = np.maximum(exponent, 1) - 134
    trailing = np.array([((i & -i).bit_length()-1) if i else 0 for i in range(256)], np.int16)
    length = np.array([i.bit_length() for i in range(256)], np.int16)
    lower = np.min(np.where(mantissa != 0, exponent + trailing[mantissa], 32767), axis=1)
    upper = np.max(np.where(mantissa != 0, exponent + length[mantissa], -32767), axis=1)
    return np.where(np.any(mantissa != 0, axis=1),
                    upper.astype(np.int32)-lower.astype(np.int32), 0), lower


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('snapshot', type=Path)
    args = parser.parse_args()
    zero = np.zeros((1, 32), np.uint16)
    assert widths(zero)[0][0] == 0
    assert widths(np.full((1, 32), 0x3f80, np.uint16))[0][0] == 1
    adjacent = zero.copy()
    adjacent[0, :2] = [0x3f80, 0x3f81]  # 1 and its next BF16 neighbour.
    assert widths(adjacent)[0][0] == 8
    extremes = zero.copy()
    extremes[0, :2] = [0x0001, 0x7f7f]
    assert widths(extremes)[0][0] == 261
    records = []
    for name in ['compact-input.bf16', 'native-input.bf16']:
        path = args.snapshot/name
        before = sha(path)
        data = np.memmap(path, dtype='<u2', mode='r')
        assert data.size == 8192*5120 and data.size % 32 == 0
        blocks = data.reshape(-1, 32)
        counts = collections.Counter()
        for first in range(0, len(blocks), 65536):
            width, _ = widths(blocks[first:first+65536])
            values, n = np.unique(width, return_counts=True)
            counts.update({int(k): int(v) for k, v in zip(values, n)})
        planes = collections.Counter()
        for width, count in counts.items():
            planes[(width+6)//7] += count
        # Independent scalar reconstruction of distributed values, including
        # signs and subnormals, from signed int8 digits and binary exponents.
        checks = 0
        for index in np.linspace(0, len(blocks)-1, 128).astype(int):
            b = blocks[index]
            width, unit = widths(b[None, :])
            for bits in b:
                raw = int(bits); e = (raw >> 7) & 255
                mantissa = (raw & 127) + (128 if e else 0)
                exp = max(e, 1)-134
                shift = exp-int(unit[0])
                integer = (mantissa << shift) if shift >= 0 else (mantissa >> -shift)
                sign = -1 if raw & 32768 else 1
                decoded = 0.
                for plane in range((int(width[0])+6)//7):
                    digit = ((integer >> (7*plane)) & 127)*sign
                    assert -127 <= digit <= 127
                    decoded += float(digit)*2.**(int(unit[0])+7*plane)
                gold = np.array([raw << 16], np.uint32).view(np.float32)[0]
                assert decoded == float(gold), (raw, decoded, gold)
                checks += 1
        assert sha(path) == before
        records.append({'file': str(path), 'sha256': before, 'blocks':len(blocks),
                        'width_bits_histogram':dict(sorted(counts.items())),
                        'exact_radix128_planes_histogram':dict(sorted(planes.items())),
                        'block_fraction_by_planes':{str(k):v/len(blocks) for k,v in sorted(planes.items())},
                        'mean_planes':sum(k*v for k,v in planes.items())/len(blocks),
                        'independent_scalar_reconstructions':checks})
    print(json.dumps({'scope':'One retained layer8/position2048 real input snapshot; exact BF16 operand encoding only; not global model quality, runtime or best possible factorization. Power-of-two unit per32-element block; seven payload bits per signed int8 digit.',
                      'zero_constant_adjacent_extreme_self_checks_pass':True,
                      'source_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(), 'records':records}, indent=2))


if __name__ == '__main__':
    main()
