#!/usr/bin/env python3
"""Index native DS4.1 safetensors byte ranges; never read/requantize payloads."""
import argparse
from contextlib import closing
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import struct
import tempfile

DTYPE_BYTES = {'F64': 8, 'F32': 4, 'F16': 2, 'BF16': 2, 'I64': 8,
               'I32': 4, 'I16': 2, 'I8': 1, 'U8': 1, 'BOOL': 1,
               'F8_E4M3': 1, 'F8_E5M2': 1, 'F8_E8M0': 1}
EXPERT = re.compile(r'^(layers|mtp)\.(\d+)\.ffn\.experts\.(\d+)\.(w[123])\.(weight|scale)$')
SCHEMA = '''
PRAGMA foreign_keys=ON;
CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL);
CREATE TABLE shards(name TEXT PRIMARY KEY, bytes INTEGER NOT NULL,
 mtime_ns INTEGER NOT NULL, data_start INTEGER NOT NULL,
 header_sha256 TEXT NOT NULL, prior_verified_sha256 TEXT);
CREATE TABLE tensors(name TEXT PRIMARY KEY, shard TEXT NOT NULL REFERENCES shards(name),
 offset INTEGER NOT NULL, bytes INTEGER NOT NULL, dtype TEXT NOT NULL,
 shape TEXT NOT NULL, category TEXT NOT NULL);
CREATE TABLE expert_parts(family TEXT NOT NULL, layer INTEGER NOT NULL,
 expert INTEGER NOT NULL, projection TEXT NOT NULL, kind TEXT NOT NULL,
 tensor TEXT NOT NULL REFERENCES tensors(name),
 PRIMARY KEY(family,layer,expert,projection,kind));
CREATE INDEX expert_lookup ON expert_parts(family,layer,expert);
'''


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f'duplicate JSON key: {key}')
        result[key] = value
    return result


def decode_json(data):
    return json.loads(data, object_pairs_hook=unique_object)


def contained(root, relative):
    rel = Path(relative)
    if rel.is_absolute() or '..' in rel.parts:
        raise ValueError(f'unsafe shard path: {relative}')
    path = (root / rel).resolve(strict=True)
    if not path.is_relative_to(root):
        raise ValueError(f'shard escapes checkpoint root: {relative}')
    return path


def category(name):
    if name.startswith('mtp.'):
        return 'mtp'
    if name.startswith(('vision.', 'aligner.', 'image_')):
        return 'vision'
    if '.ffn.experts.' in name:
        return 'routed_experts'
    if '.ffn.shared_experts.' in name:
        return 'shared_experts'
    if '.engram.embed.' in name:
        return 'engram_tables'
    if '.engram.' in name:
        return 'engram_projections'
    if '.hc_' in name:
        return 'hc'
    if '.ffn.gate.' in name:
        return 'routers'
    if '.attn.indexer.' in name or '.attn.compressor.' in name:
        return 'attention_indexer_compressor'
    if name in ('embed.weight', 'head.weight'):
        return 'embedding' if name == 'embed.weight' else 'output_head'
    if 'norm' in name or 'attn_sink' in name:
        return 'norms_sinks'
    if '.attn.' in name:
        return 'attention'
    raise ValueError(f'unclassified tensor: {name}')


def read_header(path):
    with path.open('rb') as f:
        before = os.fstat(f.fileno())
        prefix = f.read(8)
        if len(prefix) != 8:
            raise ValueError(f'truncated header prefix: {path}')
        length, = struct.unpack('<Q', prefix)
        if not 2 <= length <= 64 * 1024 * 1024 or length > before.st_size - 8:
            raise ValueError(f'invalid header length: {path}')
        raw = f.read(length)
        if len(raw) != length:
            raise ValueError(f'truncated header: {path}')
        header = decode_json(raw)
        after = os.fstat(f.fileno())
        if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
            raise ValueError(f'shard changed during header read: {path}')
    return header, before, 8 + length, hashlib.sha256(raw).hexdigest()


def validate_experts(tensors, config):
    expected = set()
    dim, hidden = config['hidden_size'], config['moe_intermediate_size']
    if dim % 32 or hidden % 32:
        raise ValueError('expert widths must be multiples of the official 32-weight scale block')
    for prefix, layers, experts in [
        ('layers', config['num_hidden_layers'], config['n_routed_experts']),
        ('mtp', config.get('num_nextn_predict_layers', 0), config.get('dspark_n_routed_experts', 0))]:
        for layer in range(layers):
            for expert in range(experts):
                for proj, out_dim, in_dim in [('w1', hidden, dim), ('w2', dim, hidden), ('w3', hidden, dim)]:
                    base = f'{prefix}.{layer}.ffn.experts.{expert}.{proj}'
                    for kind, dtype, shape in [('weight', 'I8', [out_dim, in_dim // 2]),
                                                ('scale', 'F8_E8M0', [out_dim, in_dim // 32])]:
                        name = base + '.' + kind
                        expected.add(name)
                        tensor = tensors.get(name)
                        if tensor is None or tensor['dtype'] != dtype or tensor['shape'] != shape:
                            raise ValueError(f'invalid native FP4 expert tensor: {name}')
    actual = {name for name in tensors if EXPERT.fullmatch(name)}
    if actual != expected:
        raise ValueError('unexpected or incomplete main/MTP expert layout')


def build_catalog(root, output, revision, source_record=None, replace=False):
    root, output = Path(root).resolve(strict=True), Path(output).absolute()
    if not revision or '\n' in revision:
        raise ValueError('source revision is required')
    if output.exists() and not replace:
        raise FileExistsError(output)
    config_raw = (root / 'config.json').read_bytes()
    config = decode_json(config_raw)
    text = config['text_config']
    if config['quantization_config'].get('expert_dtype') != 'fp4':
        raise ValueError('this catalog requires the official FP4 expert layout')
    index_raw = (root / 'model.safetensors.index.json').read_bytes()
    index = decode_json(index_raw)['weight_map']
    prior = {}
    if source_record:
        record = decode_json(Path(source_record).read_bytes())
        if record.get('revision') != revision or not record.get('verification_complete'):
            raise ValueError('source verification record is incomplete or for another revision')
        prior = {item['file']: item for item in record['files']}
    tensors, shards = {}, []
    for name in sorted(set(index.values())):
        path = contained(root, name)
        header, stat, start, digest = read_header(path)
        verified = prior.get(name, {})
        if source_record and (verified.get('bytes') != stat.st_size or not verified.get('verified_sha256')):
            raise ValueError(f'prior verification does not cover shard: {name}')
        shards.append((name, stat.st_size, stat.st_mtime_ns, start, digest, verified.get('verified_sha256')))
        intervals = []
        for tensor_name, info in header.items():
            if tensor_name == '__metadata__':
                continue
            if tensor_name in tensors or index.get(tensor_name) != name:
                raise ValueError(f'index mismatch/duplicate tensor: {tensor_name}')
            dtype, shape, offsets = info['dtype'], info['shape'], info['data_offsets']
            if (dtype not in DTYPE_BYTES or not isinstance(shape, list)
                or any(type(x) is not int or x < 0 for x in shape)
                or len(offsets) != 2 or any(type(x) is not int for x in offsets)):
                raise ValueError(f'invalid tensor metadata: {tensor_name}')
            lo, hi = offsets
            size = math.prod(shape) * DTYPE_BYTES[dtype]
            if not 0 <= lo <= hi <= stat.st_size - start or hi - lo != size:
                raise ValueError(f'invalid payload bounds/size: {tensor_name}')
            if size > 2**63 - 1 or start + lo > 2**63 - 1:
                raise ValueError('tensor exceeds catalog integer range')
            if size:
                intervals.append((lo, hi, tensor_name))
            tensors[tensor_name] = dict(info, shard=name, offset=start + lo, bytes=size,
                                       category=category(tensor_name))
        intervals.sort()
        for previous, current in zip(intervals, intervals[1:]):
            if previous[1] > current[0]:
                raise ValueError(f'overlapping tensor ranges: {previous[2]}, {current[2]}')
    if set(tensors) != set(index):
        raise ValueError('checkpoint index/header coverage mismatch')
    validate_experts(tensors, text)
    block_rows, block_cols = config['quantization_config'].get('weight_block_size', [32, 32])
    if block_rows != 32 or block_cols != 32:
        raise ValueError('unsupported official FP8 scale layout')
    for name, tensor in tensors.items():
        if tensor['dtype'] == 'F8_E4M3' and name.endswith('.weight'):
            if len(tensor['shape']) != 2:
                raise ValueError(f'unsupported FP8 tensor rank: {name}')
            rows, cols = tensor['shape']
            expected = [rows if '.engram.embed.' in name else (rows + 31) // 32, (cols + 31) // 32]
            scale = tensors.get(name[:-7] + '.scale')
            if scale is None or scale['dtype'] != 'F8_E8M0' or scale['shape'] != expected:
                raise ValueError(f'invalid native FP8 scale layout: {name}')
    identity_data = dict(revision=revision, config_sha256=hashlib.sha256(config_raw).hexdigest(),
                         index_sha256=hashlib.sha256(index_raw).hexdigest(),
                         shard_headers=[(r[0], r[1], r[4], r[5]) for r in shards])
    identity = hashlib.sha256(json.dumps(identity_data, sort_keys=True).encode()).hexdigest()
    totals, types = {}, {}
    output.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(prefix=output.name + '.', dir=output.parent)
    os.close(fd)
    try:
        with closing(sqlite3.connect(temp)) as db:
            db.executescript(SCHEMA)
            meta = {'schema_version': '1', 'source_root': str(root), 'source_revision': revision,
                    'source_identity': identity, 'config_sha256': identity_data['config_sha256'],
                    'index_sha256': identity_data['index_sha256'], 'native_expert_format': 'e2m1_ue8m0_block32',
                    'payload_rehashed_for_catalog': 'false'}
            db.executemany('INSERT INTO metadata VALUES (?,?)', meta.items())
            db.executemany('INSERT INTO shards VALUES (?,?,?,?,?,?)', shards)
            for name, t in tensors.items():
                db.execute('INSERT INTO tensors VALUES (?,?,?,?,?,?,?)',
                           (name, t['shard'], t['offset'], t['bytes'], t['dtype'], json.dumps(t['shape']), t['category']))
                match = EXPERT.fullmatch(name)
                if match:
                    family, layer, expert, proj, kind = match.groups()
                    db.execute('INSERT INTO expert_parts VALUES (?,?,?,?,?,?)',
                               ('main' if family == 'layers' else 'mtp', int(layer), int(expert), proj, kind, name))
                totals[t['category']] = totals.get(t['category'], 0) + t['bytes']
                types[t['dtype']] = types.get(t['dtype'], 0) + t['bytes']
            db.commit()
            assert db.execute('PRAGMA integrity_check').fetchone() == ('ok',)
        with open(temp, 'rb') as f:
            os.fsync(f.fileno())
        if output.exists() and not replace:
            raise FileExistsError(output)
        if replace:
            os.replace(temp, output)
        else:
            os.link(temp, output)  # Atomic no-clobber publication for concurrent builders.
        parent_fd = os.open(output.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(parent_fd)
        finally:
            os.close(parent_fd)
    finally:
        Path(temp).unlink(missing_ok=True)
    return {'status': 'catalog-built', 'source_revision': revision, 'source_identity': identity,
            'shards': len(shards), 'tensors': len(tensors), 'categories_bytes': totals,
            'dtype_payload_bytes': types, 'payload_bytes': sum(totals.values()),
            'main_experts': text['num_hidden_layers'] * text['n_routed_experts'],
            'mtp_experts': text.get('num_nextn_predict_layers', 0) * text.get('dspark_n_routed_experts', 0),
            'source_payload_read': False, 'source_payload_rehashed': False,
            'prior_download_verification_record': str(source_record) if source_record else None,
            'catalog': str(output), 'catalog_sha256': hashlib.sha256(output.read_bytes()).hexdigest()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--checkpoint', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--revision', required=True)
    p.add_argument('--source-record', type=Path)
    p.add_argument('--replace', action='store_true')
    a = p.parse_args()
    print(json.dumps(build_catalog(a.checkpoint, a.output, a.revision, a.source_record, a.replace), indent=2))


if __name__ == '__main__':
    main()
