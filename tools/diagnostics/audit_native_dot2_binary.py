"""Audit an already-built native dot2 diagnostic; no compilation or GPU work."""
import argparse
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess

parser = argparse.ArgumentParser()
parser.add_argument('binary', type=Path)
parser.add_argument('--llvm-bin', type=Path, default=Path('/opt/rocm/llvm/bin'))
parser.add_argument('--output', type=Path, required=True)
args = parser.parse_args()
binary = args.binary.resolve()
subprocess.run([str(args.llvm_bin / 'llvm-objdump'), '--offloading', str(binary)], check=True, capture_output=True)
objects = list(binary.parent.glob(binary.name + '.*hipv4*gfx1151*'))
assert len(objects) == 1, objects
obj = objects[0]
notes = subprocess.check_output([str(args.llvm_bin / 'llvm-readelf'), '--notes', str(obj)], text=True)
isa = subprocess.check_output([str(args.llvm_bin / 'llvm-objdump'), '-d', '--demangle', str(obj)], text=True)
resources = []
for block in notes.split('  - .args:'):
    name = re.search(r'^    \.name:\s+(\S+)', block, re.M)
    if not name or not ('routed_dot2' in name[1] or 'GLOBAL__N_16routedILi4E' in name[1]):
        continue
    result = {'mangled_name': name[1]}
    for key in ['group_segment_fixed_size', 'private_segment_fixed_size', 'vgpr_count', 'sgpr_count', 'vgpr_spill_count', 'sgpr_spill_count', 'max_flat_workgroup_size', 'wavefront_size']:
        found = re.search(r'^    \.' + key + r':\s+(\d+)', block, re.M)
        result[key] = int(found[1]) if found else None
    resources.append(result)
heads = list(re.finditer(r'^([0-9a-f]+) <(.+)>:\s*$', isa, re.M))
instructions = []
for i, head in enumerate(heads):
    name = head[2]
    if 'routed_dot2<' not in name and '(anonymous namespace)::routed<4,' not in name:
        continue
    body = isa[head.end():heads[i + 1].start() if i + 1 < len(heads) else len(isa)]
    ops = collections.Counter(re.findall(r'^\s+([a-z][a-z0-9_]*)\s', body, re.M))
    instructions.append({'name': name, 'static_instructions': sum(ops.values()), 'dot2': ops['v_dot2_f32_f16'], 'perm': ops['v_perm_b32'], 'branches': sum(v for k, v in ops.items() if k.startswith('s_cbranch') or k == 's_branch'), 'global_loads': sum(v for k, v in ops.items() if k.startswith('global_load')), 'ds_memory': {k: v for k, v in ops.items() if k.startswith('ds_')}, 'scratch': sum(v for k, v in ops.items() if k.startswith('scratch_'))})
result = {'binary_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(), 'code_object_sha256': hashlib.sha256(obj.read_bytes()).hexdigest(), 'resources': resources, 'instructions': instructions, 'scope': 'static compiled resource/instruction audit; no GPU occupancy counters or new compilation'}
args.output.write_text(json.dumps(result, indent=2) + '\n')
print(json.dumps(result, indent=2))
