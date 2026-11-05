#!/usr/bin/env python3
"""CPU-only exact representation proof and actual-histogram traffic gate."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import numpy as np


def table(text, ctype, name, count):
    body = text.split(f'GGML_TABLE_BEGIN({ctype}, {name}, {count})', 1)[1].split('GGML_TABLE_END()', 1)[0]
    values = [int(x, 0) for x in re.findall(r'0x[0-9a-fA-F]+|\b\d+\b', body)]
    assert len(values) == count
    return values


def proof(source):
    text = source.read_text()
    grids = table(text, 'uint64_t', 'iq2xxs_grid', 256)
    signs = table(text, 'uint8_t', 'ksigns_iq2xs', 128)
    levels = {8: 0, 25: 1, 43: 2}
    seen, packets = set(), 0
    for grid in grids:
        for sign in signs:
            codes, original = [], []
            for j in range(8):
                magnitude = (grid >> (8 * j)) & 255
                seen.add(magnitude)
                codes.append(levels[magnitude] | (((sign >> j) & 1) << 2))
                original.append((magnitude, (sign >> j) & 1))
            packed = sum(code << (3 * j) for j, code in enumerate(codes))
            assert packed < 1 << 24
            decoded = [((8, 25, 43)[((packed >> (3 * j)) & 7) & 3],
                        ((packed >> (3 * j)) >> 2) & 1) for j in range(8)]
            assert decoded == original
            packets += 1
    # Metadata bitfields are retained, not numerically recomputed. Test each
    # nibble position independently; disjoint masks prove all combinations.
    for index in range(8):
        for nibble in range(16):
            word = nibble << (4 * index)
            assert ((word >> (4 * index)) & 15) == nibble
    bits = np.arange(65536, dtype=np.uint16)
    with np.errstate(invalid='ignore', over='ignore'):
        scales = bits.view(np.float16).astype(np.float32)
        d = (scales[:, None] * (np.arange(16, dtype=np.float32)[None, :] + np.float32(.5))) * np.float32(.25)
        mismatches = 0
        for magnitude in (8, 25, 43):
            for sign in (1, -1):
                # Same unsigned magnitude then separate sign operation; no
                # reassociation of d*(signed magnitude), including NaN/Inf.
                old = (d * np.float32(magnitude)) * np.float32(sign)
                new = (d * np.float32((8, 25, 43)[levels[magnitude]])) * np.float32(sign)
                mismatches += int(np.count_nonzero(old.view(np.uint32) != new.view(np.uint32)))
                ob = old.view(np.uint32); nb = new.view(np.uint32)
                assert np.array_equal(((ob + np.uint32(0x7fff) + ((ob >> 16) & 1)) >> 16).astype(np.uint16),
                                      ((nb + np.uint32(0x7fff) + ((nb >> 16) & 1)) >> 16).astype(np.uint16))
    assert mismatches == 0 and seen == {8, 25, 43}
    return {'scope': 'CPU encoding/unchanged arithmetic proof, NOT GPU lowering/performance',
            'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'numpy': np.__version__,
            'grid_sign_packets': packets, 'decoded_values': packets * 8,
            'magnitudes': sorted(seen), 'signed_levels': 6, 'bits_per_weight': 3,
            'all_f16_bit_patterns': 65536, 'subscales': 16, 'signed_magnitude_cases': 65536 * 16 * 6,
            'f32_bit_mismatches': mismatches, 'bf16_bit_mismatches': 0,
            'nonfinite_note': 'same magnitude/sign operation association retained; not signed-multiply reassociation',
            'bytes_per_256': {'original': 66, 'three_bit_tight': 102, 'three_bit_align4': 104,
                              'four_bit_tight': 134, 'four_bit_align4': 136, 'closed_f32_scale_nibbles': 160}}


def histograms(directory):
    rows = []
    hashes = []
    blocks_gu = 2 * 2304 * 5120 // 256
    for path in sorted(directory.glob('*.json')):
        raw = path.read_bytes(); d = json.loads(raw)
        assert sum(d['expert_counts']) == d['tokens'] * 6
        compact = [n for n, f in zip(d['expert_counts'], d['formats']) if f == 16]
        for threshold in (256, 512, 1024):
            hot = [n for n in compact if n >= threshold]
            tiles = sum((n + 127) // 128 for n in hot)
            rows.append({'band': d['band_anchor'], 'layer': d['layer'], 'threshold': threshold,
                         'compact_routes': sum(compact), 'all_compact_n_tiles': sum((n + (127 if n >= d['threshold'] else 63)) // (128 if n >= d['threshold'] else 64) for n in compact), 'hot_experts': len(hot), 'hot_routes': sum(hot),
                         'n_tiles': tiles,
                         'additional_owner_102B': len(hot) * blocks_gu * 102,
                         'additional_owner_104B': len(hot) * blocks_gu * 104,
                         'pack_logical_bytes_102B': len(hot) * blocks_gu * (66 + 102),
                         'baseline_repeated_payload': tiles * blocks_gu * 66,
                         'three_bit_repeated_payload': tiles * blocks_gu * 102,
                         'three_bit_pack_plus_repeated': (tiles * 102 + len(hot) * (66 + 102)) * blocks_gu,
                         'closed_160B_pack_plus_repeated': (tiles * 160 + len(hot) * (66 + 160)) * blocks_gu})
        hashes.append({'file': str(path), 'sha256': hashlib.sha256(raw).hexdigest()})
    summaries = {}
    for threshold in (256, 512, 1024):
        r = [x for x in rows if x['threshold'] == threshold]
        total = sum(x['compact_routes'] for x in r)
        summaries[str(threshold)] = {'invocations': len(r), 'compact_routes_observed': total,
            'hot_routes': sum(x['hot_routes'] for x in r),
            'hot_route_fraction': sum(x['hot_routes'] for x in r) / total if total else None,
            'hot_n_tiles': sum(x['n_tiles'] for x in r),
            'all_compact_n_tiles': sum(x['all_compact_n_tiles'] for x in r),
            'hot_n_tile_fraction': sum(x['n_tiles'] for x in r) / sum(x['all_compact_n_tiles'] for x in r) if r else None,
            'max_hot_experts_one_layer': max((x['hot_experts'] for x in r), default=0),
            'max_additional_owner_104B': max((x['additional_owner_104B'] for x in r), default=0),
            'sum_pack_logical_bytes_102B': sum(x['pack_logical_bytes_102B'] for x in r),
            'sum_baseline_repeated_payload': sum(x['baseline_repeated_payload'] for x in r),
            'sum_three_bit_pack_plus_repeated': sum(x['three_bit_pack_plus_repeated'] for x in r),
            'sum_closed_160B_pack_plus_repeated': sum(x['closed_160B_pack_plus_repeated'] for x in r)}
    return {'scope': '85 selected-band snapshots, not full-run census; logical encoded payload, NOT DDR counters',
            'input_count': len(hashes), 'input_hashes': hashes, 'summaries': summaries, 'records': rows}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--histograms', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    result = {'proof': proof(root/'runtime/deps/llama.cpp/ggml/src/ggml-common.h'),
              'histograms': histograms(args.histograms)}
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'proof': result['proof'], 'histogram_summary': result['histograms']['summaries']}, indent=2))
