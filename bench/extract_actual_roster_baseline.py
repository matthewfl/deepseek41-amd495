#!/usr/bin/env python3
"""Extract prepared-GGUF baseline bytes; NOT authenticated captured payloads."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'runtime/deps/llama.cpp/gguf-py'))
from gguf import GGUFReader

ROLES = {
    'gate': ('IQ2_XXS', (5120, 2304, 384), 1167851520),
    'up': ('IQ2_XXS', (5120, 2304, 384), 1167851520),
    'down': ('Q2_K', (2304, 5120, 384), 1486356480),
}
LABEL = ('prepared-GGUF baseline-weight control with actual captured roster/input, '
         'epoch0 consistent, NOT authenticated captured payloads')


def identity(s):
    return {k: getattr(s, k) for k in
            ('st_dev', 'st_ino', 'st_size', 'st_mtime_ns', 'st_ctime_ns')}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--capture', required=True, type=Path)
    ap.add_argument('--output', required=True, type=Path)
    args = ap.parse_args()
    receipt_path = args.capture / 'receipt.json'
    raw_receipt = receipt_path.read_bytes()
    receipt = json.loads(raw_receipt)
    models = [Path(x) for x in receipt['command'] if x.endswith('.gguf')]
    if len(models) != 1:
        raise ValueError('capture must identify exactly one GGUF command argument')
    model = models[0].resolve(strict=True)
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / 'payloads.json'
    if manifest_path.exists() or any((output / (r + '.bin')).exists() for r in ROLES):
        raise FileExistsError('refusing to overwrite previous extraction')
    fd = os.open(model, os.O_RDONLY | os.O_CLOEXEC)
    try:
        before = identity(os.fstat(fd))
        reader = GGUFReader(f'/proc/self/fd/{fd}', mode='r')
        selected = {}
        for tensor in reader.tensors:
            for role, (codec, shape, size) in ROLES.items():
                if tensor.name != f'blk.8.ffn_{role}_exps.weight':
                    continue
                if role in selected or tensor.tensor_type.name != codec or tuple(map(int, tensor.shape)) != shape or tensor.n_bytes != size:
                    raise ValueError('unexpected/duplicate tensor geometry or codec')
                selected[role] = tensor
        if set(selected) != set(ROLES):
            raise ValueError('missing exact layer8 expert projections')
        parts = []
        for role in ROLES:
            t = selected[role]
            offset, size = int(t.data_offset), int(t.n_bytes)
            if offset < 0 or offset + size > before['st_size']:
                raise ValueError('tensor outside opened file')
            digest = hashlib.sha256()
            temp = output / (role + '.bin.partial')
            with temp.open('xb') as dest:
                done = 0
                while done < size:
                    data = os.pread(fd, min(8 << 20, size - done), offset + done)
                    if not data:
                        raise IOError('short model read')
                    digest.update(data)
                    dest.write(data)
                    done += len(data)
                dest.flush()
                os.fsync(dest.fileno())
            if identity(os.fstat(fd)) != before or identity(model.stat()) != before:
                raise RuntimeError('source identity changed during extraction')
            final = output / (role + '.bin')
            temp.rename(final)
            parts.append({'role': role, 'tensor': t.name, 'codec': t.tensor_type.name,
                          'shape': list(map(int, t.shape)), 'offset': offset,
                          'bytes': size, 'bytes_per_expert': size // 384,
                          'sha256': digest.hexdigest(), 'path': str(final)})
            print(role, size, digest.hexdigest(), flush=True)
        after = identity(os.fstat(fd))
        if after != before or identity(model.stat()) != before:
            raise RuntimeError('source identity changed before publication')
        manifest = {'schema': 1, 'label': LABEL, 'captured_payload_authenticated': False,
                    'capture_receipt': str(receipt_path.resolve()),
                    'capture_receipt_sha256': hashlib.sha256(raw_receipt).hexdigest(),
                    'capture_source_commit': receipt['source'], 'source': str(model),
                    'source_stat_before': before, 'source_stat_after': after,
                    'layer': 8, 'total_bytes': sum(x['bytes'] for x in parts),
                    'parts': parts, 'whole_model_sha256_computed': False}
        manifest_path.write_text(json.dumps(manifest, indent=2) + '\n')
        print('COMPLETE', manifest['total_bytes'], LABEL, flush=True)
    finally:
        os.close(fd)


if __name__ == '__main__':
    main()
