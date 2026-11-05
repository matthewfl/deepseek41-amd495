#!/usr/bin/env python3
"""Validate complete four-stream diagnostic captures and measure KV overlap."""
import argparse
import hashlib
import json
from pathlib import Path
import re

from selected_id_overlap import analyze


def collect(directory, sources, streams=4, sources_by_frontier=None, query_endpoint=131072):
    if sources_by_frontier is None:
        sources_by_frontier = {f: sources for f in (65536, 131072)}
    expected = {(s, layer, frontier) for s in range(streams)
                for frontier, layers in sources_by_frontier.items() for layer in layers}
    records = {}
    identities = {}
    for path in sorted(directory.glob('stream-*-source-*-frontier-*.json')):
        match = re.fullmatch(r'stream-(\d+)-source-(\d+)-frontier-(\d+)', path.stem)
        if not match:
            raise ValueError(f'invalid filename: {path}')
        key = tuple(map(int, match.groups()))
        if key not in expected or key in records:
            raise ValueError(f'unexpected or duplicate capture: {key}')
        stream, source, frontier = key
        meta = json.loads(path.read_text())
        query_end = min(frontier, query_endpoint)
        if query_end < frontier-1:
            raise ValueError('execution endpoint too short for capture window')
        required = {'schema': 'ds41-final-selection-v1', 'diagnostic_untimed': True,
                    'source_layer': source, 'context_frontier': frontier,
                    'query_first': query_end-512, 'query_rows': 512,
                    'selected_columns': 512, 'output_bytes': 1048576,
                    'raw_window_included': False}
        for field, value in required.items():
            if meta.get(field) != value:
                raise ValueError(f'{path}: {field} expected {value!r}')
        if 'query_end_exclusive' in meta and meta['query_end_exclusive'] != query_end:
            raise ValueError(f'{path}: wrong executed query endpoint')
        if ('actual_prefill_query_endpoint' in meta and
                meta['actual_prefill_query_endpoint'] != query_endpoint):
            raise ValueError(f'{path}: actual prefill endpoint differs from execution plan')
        identity = meta.get('stream_cache_identity')
        if not identity or identity in ('(nil)', '0x0'):
            raise ValueError(f'{path}: missing stream identity')
        if identities.setdefault(stream, identity) != identity:
            raise ValueError(f'{path}: stream identity changed')
        binary = path.with_suffix('.i32')
        if binary.stat().st_size != 1048576:
            raise ValueError(f'{binary}: invalid payload size')
        result = analyze(binary, 512, 512)
        # Captures contain absolute compressed-history IDs. A conservative
        # context-token bound is valid for ratios >=1, without assuming an
        # inclusive/exclusive compressor frontier convention.
        if result['selected_id_max'] >= frontier:
            raise ValueError(f'{binary}: selected ID exceeds context frontier')
        records[key] = {'metadata': meta, 'metadata_sha256': hashlib.sha256(
            path.read_bytes()).hexdigest(), 'overlap': result}
    missing = expected-records.keys()
    if missing:
        raise ValueError(f'missing {len(missing)} captures: {sorted(missing)}')
    if len(set(identities.values())) != streams:
        raise ValueError('stream slots alias the same cache identity')
    return {'schema': 'ds41-long-context-selection-overlap-v1',
            'coverage_complete': True, 'streams': streams,
            'sources': sorted(sources), 'frontiers': [65536, 131072],
            'expected_sources_by_frontier': sources_by_frontier,
            'scope': 'actual per-stream selected compressed history; raw window excluded',
            'timing_scope': 'diagnostic only; no throughput claim',
            'captures': {f'{s}/{layer}/{frontier}': value
                         for (s, layer, frontier), value in records.items()}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', required=True, type=Path)
    parser.add_argument('--checkpoint-config', required=True, type=Path)
    parser.add_argument('--execution-plan', required=True, type=Path,
                        help='Source-derived expected coverage, including causal pruning')
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    config = json.loads(args.checkpoint_config.read_text())
    sources = config.get('text_config', config)['index_source_layer_ids']
    plan = json.loads(args.execution_plan.read_text())
    expected = {int(f): layers for f, layers in plan['expected_sources_by_frontier'].items()}
    if set(expected) != {65536, 131072} or any(
            not layers or len(layers) != len(set(layers)) or not set(layers) <= set(sources)
            for layers in expected.values()):
        raise ValueError('invalid execution-plan coverage')
    result = collect(args.directory, sources, sources_by_frontier=expected,
                     query_endpoint=plan['endpoint'])
    result['execution_plan'] = plan
    result['execution_plan_sha256'] = hashlib.sha256(args.execution_plan.read_bytes()).hexdigest()
    result['execution_plan_excluded_sources_by_frontier'] = {
        str(f): sorted(set(sources)-set(layers)) for f, layers in expected.items()}
    result['checkpoint_config_sha256'] = hashlib.sha256(
        args.checkpoint_config.read_bytes()).hexdigest()
    result['analyzer_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    args.output.write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
