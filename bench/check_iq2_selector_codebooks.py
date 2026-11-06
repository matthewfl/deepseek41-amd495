#!/usr/bin/env python3
"""CPU proof for immutable IQ2 permute selectors, not a GPU performance test."""
import hashlib
import json
from pathlib import Path
import re

import numpy as np

header_path = Path(__file__).resolve().parents[1] / 'runtime/deps/llama.cpp/ggml/src/ggml-common.h'
header = header_path.read_text()


def table(name, count):
    match = re.search(r'GGML_TABLE_BEGIN\([^\n]*, ' + name + r', \d+\)(.*?)GGML_TABLE_END', header, re.S)
    values = [int(x, 0) for x in re.findall(r'0x[0-9a-fA-F]+|\b\d+\b', match.group(1))]
    assert len(values) == count
    return values


grids = table('iq2xxs_grid', 256)
signs = table('ksigns_iq2xs', 128)
magnitude_index = np.array([[(value >> (8*j)) & 255 for j in range(8)]
                            for value in grids], dtype=np.uint32) >> 4
assert set(magnitude_index.ravel()) == {0, 1, 2}
assert all(((value >> (8*j)) & 255) == [8, 25, 43][int(magnitude_index[i, j])]
           for i, value in enumerate(grids) for j in range(8))
selectors = np.zeros((256, 4), dtype=np.uint32)
sign_masks = np.zeros((128, 4), dtype=np.uint32)
for pair in range(4):
    lo, hi = 2*magnitude_index[:, 2*pair], 2*magnitude_index[:, 2*pair+1]
    selectors[:, pair] = lo | ((lo+1) << 8) | (hi << 16) | ((hi+1) << 24)
    sign_masks[:, pair] = np.array([(((s >> (2*pair)) & 1) << 15) |
                                    (((s >> (2*pair+1)) & 1) << 31)
                                    for s in signs], dtype=np.uint32)

# Production module-owned constants must remain exact derivatives of the original
# tables. This catches stale generated data independently of decoder arithmetic.
production_path = header_path.parent / 'ggml-cuda/mmb-iq2-selector-tables.cuh'
production = production_path.read_text()
for name, count, expected in [('iq2_selector_grid', 256, selectors),
                              ('iq2_selector_sign', 128, sign_masks)]:
    match = re.search(r'uint4 ' + name + r'\[' + str(count) + r'\] = \{(.*?)\n\};', production, re.S)
    assert match, name
    actual = np.array([int(value, 16) for value in re.findall(r'0x([0-9a-fA-F]+)u', match.group(1))], dtype=np.uint32).reshape(count, 4)
    assert np.array_equal(actual, expected), name

# v_perm_b32(table_hi, table_lo, selectors) selects bytes0..3 from
# table_lo and bytes4..7 from table_hi. Model this directly on the CPU.
cases = [np.array([int(i == magnitude) << bit for i in range(3)], dtype=np.uint16)
         for magnitude in range(3) for bit in range(16)]
cases += [np.array(x, dtype=np.uint16) for x in
          [(0, 0x8000, 0xffff), (0x3f80, 0x4120, 0xc248), (0xffff,)*3]]
for magnitudes in cases:
    source_bytes = np.array([int(v) for word in [*magnitudes, 0]
                             for v in [int(word) & 255, int(word) >> 8]], dtype=np.uint32)
    packed = sum(source_bytes[(selectors >> (8*b)) & 255] << (8*b) for b in range(4))
    actual = packed[None, :, :] ^ sign_masks[:, None, :]
    expected = magnitudes[magnitude_index][None, :, :].astype(np.uint32)
    sign_bits = np.array([[(s >> j) & 1 for j in range(8)] for s in signs], dtype=np.uint32)
    expected = expected ^ (sign_bits[:, None, :] << 15)
    expected = expected[:, :, ::2] | (expected[:, :, 1::2] << 16)
    assert np.array_equal(actual, expected)
print(json.dumps({'status': 'PASS', 'scope': 'CPU byte selection/sign packing only; no GPU lowering or speed claim. '
                  'Finite-scale rounding/sign identity is a separate existing proof in check_iq2_nibble_arithmetic.py.',
                  'header_sha256': hashlib.sha256(header_path.read_bytes()).hexdigest(),
                  'grid_entries': 256, 'sign_entries': 128, 'selector_bytes': selectors.nbytes,
                  'sign_mask_bytes': sign_masks.nbytes, 'codebook_bytes': selectors.nbytes+sign_masks.nbytes,
                  'magnitude_cases': len(cases), 'eight_weight_packets_checked': len(cases)*256*128,
                  'packed_words_checked': len(cases)*256*128*4}, indent=2))
