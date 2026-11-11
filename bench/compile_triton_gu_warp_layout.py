#!/usr/bin/env python3
"""Re-lower one retained TTGIR with production-like four-M/two-N warp bases.

No AST arithmetic, decoder, tile, memory layout or precision edits. This uses
Triton's documented compiler input-file interface and does not initialize HIP.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re

import triton
from triton.backends.compiler import GPUTarget


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    source = args.source.read_text()
    old = 'warp = [[0, 1], [0, 2], [1, 0]]'
    new = 'warp = [[1, 0], [2, 0], [0, 1]]'
    assert source.count(old) == 1
    args.output.mkdir(parents=True, exist_ok=False)
    edited = source.replace(old, new)
    path = args.output/'input.ttgir'
    path.write_text(edited)
    compiled = triton.compile(str(path), target=GPUTarget('hip', 'gfx1151', 32),
        options={'num_warps': 8, 'num_stages': 1, 'enable_fp_fusion': False})
    pins = {}
    for name, value in compiled.asm.items():
        artifact = args.output/('kernel.'+name)
        artifact.write_bytes(value if isinstance(value, bytes) else value.encode())
        pins[artifact.name] = hashlib.sha256(artifact.read_bytes()).hexdigest()
    assembly = compiled.asm['amdgcn']
    resource = {}
    for key, pattern in {'VGPR':r'amdhsa_next_free_vgpr (\d+)',
                         'private_bytes':r'amdhsa_private_segment_fixed_size (\d+)',
                         'VGPR_spills':r'\.vgpr_spill_count:\s*(\d+)'}.items():
        resource[key] = int(re.search(pattern, assembly)[1])
    result = {'scope':'compile only; no GPU or numerical/timing qualification',
              'original_ttgi_sha256': hashlib.sha256(source.encode()).hexdigest(),
              'edited_ttgi_sha256': hashlib.sha256(edited.encode()).hexdigest(),
              'only_change':{'old':old, 'new':new}, 'resources':resource,
              'metadata': compiled.metadata._asdict(), 'artifacts_sha256':pins}
    (args.output/'receipt.json').write_text(json.dumps(result, indent=2, default=str)+'\n')
    print(json.dumps(result, indent=2, default=str))


if __name__ == '__main__':
    main()
