#!/usr/bin/env python3
"""Supplement maintained kernel/window analysis with explicit FFN-name budgets.

Names identify kernel implementation, not draft/target attribution. Durations
below are summed kernel time, not an additive union/critical-path decomposition.
"""
import argparse
import json
import re
from pathlib import Path
import sys
# When run from tools/diagnostics, use the maintained analyzer one level up.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

PATTERNS = [
    ('compact_gate_up', r'ds41_mixed::compact_gate_up'),
    ('compact_q2_down', r'ds41_iq1::(?:route_q2_k|route_gemv<10,)'),
    ('compact_other_projection', r'ds41_iq1::route_gemv'),
    ('native_gate_up', r'(?:\b|::)routed<4,\s*true>'),
    ('native_down', r'(?:\b|::)routed<4,\s*false>'),
    ('native_input_prepare', r'ds41_mixed::prepare_native|ds41_fp4::prepare\('),
    ('native_hidden_quantize', r'ds41_fp4::quantize_hidden'),
    ('native_output_copy', r'ds41_fp4::copy_outputs'),
    ('compact_q8_activation', r'ds41_iq1::quantize_rows'),
    ('ffn_init_expand_combine', r'ds41_mixed::initialize_output|ds41_(?:expand_token_routes|sum_batched_routes|sum_weighted_routes)'),
]


def supplement(report):
    output = {'clock': report['clock'], 'clock_status': report['clock_status'],
              'limitations': report['limitations'] + [
                  'Name budgets are summed time; overlapping durations are not critical-path savings.',
                  'Kernel source names do not prove draft versus target ownership.',
                  'Journals and generic pointwise kernels are excluded from the named FFN total.'],
              'cases': []}
    for case in report['cases']:
        item = {'name': case['name'], 'spec_summary': case['spec_summary'],
                'round_count_status': case['round_count_status']}
        window = case.get('native_session')
        if window:
            steps = case['spec_summary']['steps']
            groups = {}
            for row in window['top_kernels']:
                for label, pattern in PATTERNS:
                    if re.search(pattern, row['name']):
                        group = groups.setdefault(label, {'count': 0, 'summed_ns': 0, 'kernels': []})
                        group['count'] += row['count']
                        group['summed_ns'] += row['summed_ns']
                        group['kernels'].append(row)
                        break
            total = sum(g['summed_ns'] for g in groups.values())
            for group in groups.values():
                group['ms_per_round'] = group['summed_ns'] / steps / 1e6 if steps else None
                group['share_of_named_ffn_summed_time'] = group['summed_ns'] / total if total else None
                group['share_of_all_kernel_summed_time'] = group['summed_ns'] / window['kernel_summed_ns'] if window['kernel_summed_ns'] else None
            item.update({'groups': groups, 'named_ffn_ms_per_round': total / steps / 1e6 if steps else None,
                         'all_kernel_sum_ms_per_round': window['kernel_summed_ns'] / steps / 1e6 if steps else None,
                         'kernel_union_ms_per_round': window['kernel_union_ns'] / steps / 1e6 if steps else None,
                         'native_wall_ms_per_round': window['wall_ns'] / steps / 1e6 if steps else None})
        output['cases'].append(item)
    return output


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', type=Path)
    parser.add_argument('--clock-probe', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    from analyze_kernel_profile import analyze
    args.output.write_text(json.dumps(supplement(analyze(args.run, args.clock_probe, top=100000)), indent=2) + '\n')
