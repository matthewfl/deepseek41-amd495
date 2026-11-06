#!/usr/bin/env python3
"""Read GGUF metadata only; never map or load tensor payloads."""
import argparse
import hashlib
import json
import pathlib
import struct

p = argparse.ArgumentParser()
p.add_argument('--descriptors', type=pathlib.Path, default=pathlib.Path('docs/evidence/prefill-dot-budget/descriptors.json'))
p.add_argument('--output', type=pathlib.Path, required=True)
a = p.parse_args()
model = pathlib.Path(json.loads(a.descriptors.read_text())['model_path'])
formats = {0:'B', 1:'b', 2:'H', 3:'h', 4:'I', 5:'i', 6:'f', 7:'?', 10:'Q', 11:'q', 12:'d'}
with model.open('rb') as f:
    def number(fmt):
        return struct.unpack('<' + fmt, f.read(struct.calcsize('<' + fmt)))[0]
    def string(keep=True):
        n = number('Q')
        if keep:
            return f.read(n).decode('utf8')
        f.seek(n, 1)
    def value(t, keep):
        if t == 8:
            return string(keep)
        if t == 9:
            subtype, count = number('I'), number('Q')
            if not keep and subtype in formats:
                f.seek(count * struct.calcsize('<' + formats[subtype]), 1)
                return None
            result = [value(subtype, keep) for _ in range(count)]
            return result if keep else None
        return number(formats[t])
    assert f.read(4) == b'GGUF'
    version, tensors, fields = number('I'), number('Q'), number('Q')
    assert version == 3
    metadata = {}
    for _ in range(fields):
        key = string()
        keep = key.startswith('deepseek41.') and 'engram' not in key and key != 'deepseek41.config'
        item = value(number('I'), keep)
        if keep:
            metadata[key] = item
    end = f.tell()
    f.seek(0)
    digest = hashlib.sha256(f.read(end)).hexdigest()
result = {'scope':'GGUF architecture metadata only, excluding Engram tables/config/tokenizer; no tensor payload read',
          'model_path':str(model), 'file_bytes':model.stat().st_size,
          'metadata_end':end, 'metadata_prefix_sha256':digest,
          'GGUF_version':version, 'tensor_count':tensors, 'metadata_count':fields,
          'metadata':metadata}
a.output.parent.mkdir(parents=True, exist_ok=True)
a.output.write_text(json.dumps(result, indent=2) + '\n')
print(f'Read {end} metadata bytes; retained {len(metadata)} architecture fields; no tensor payload read')
