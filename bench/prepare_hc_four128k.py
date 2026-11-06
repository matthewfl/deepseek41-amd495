#!/usr/bin/env python3
"""Freeze a four-stream benchmark; refuse launch until model quality is reviewed."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
home = Path.home()
repo = Path(__file__).resolve().parents[1]
baseline = home / 'ds41-benchmarks/prefill1000/four128k-selector-prepare-timing-v1'
composed = home / '.cache/ds41-runs/hc-f32-rms-fusion-selector-composed-v1/libggml-hip.so.0.9.11'

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

old = json.loads((baseline / 'snapshot-receipt.json').read_text())
assert old['qualification'] == 'PASS'
for name, digest in old['pins'].items():
    assert sha(baseline / 'runtime' / name) == digest, name
for name, digest in old['source_pins'].items():
    assert sha(Path(name)) == digest, name
assert sha(composed) == '686a4136539ca3978c7867f4623753d08218fcd464095c6bffad438ff6a0ee74'
assert not a.output.exists(), 'use a new immutable benchmark directory'
a.output.mkdir(parents=True)
shutil.copytree(baseline / 'runtime', a.output / 'runtime')
shutil.copy2(composed, a.output / 'runtime/libggml-hip.so.0')
names = ['launch.py', 'control.py', 'diagnostic_driver.py', 'profile_clock.py',
         'sample.py', 'server.toml']
for name in names:
    shutil.copy2(baseline / name, a.output / name)
launch = a.output / 'launch.py'
text = launch.read_text()
needle = "env.update(GGML_CUDA_DS41_PREFILL_FUSED64='1', LUCE_DS41_RAW_RING_TAIL_SPANS='1')"
assert text.count(needle) == 1
text = text.replace(needle, needle + "\nenv['LUCE_DS41_HC_F32_RMS_DOT']='1'")
text = text.replace("'scope':'private cached-selector production integration plus qualified prepare subphase timing, fresh4x128K actual2048 without rocprofv3/gprofng; unchanged policy/power; CPU-wall macrospans only'",
                    "'scope':'HC F32 fusion plus qualified selector, fresh4x128K actual2048; unchanged policy/power; CPU-wall macrospans only'")
launch.write_text(text)
pins = {name: sha(a.output / 'runtime' / name) for name in old['pins']}
source_pins = dict(old['source_pins'])
source_pins.update({str((a.output / name).resolve()): sha(a.output / name) for name in names})
source_pins[str(composed)] = sha(composed)
source_pins[str(Path(__file__).resolve())] = sha(Path(__file__).resolve())
receipt = dict(old, qualification='PENDING_MODEL_QUALITY_REVIEW', pins=pins,
               source_pins=source_pins,
               note='Preparation only; launch.py refuses this pending qualification. '
                    'No GPU/server process started. Model quality and HC dispatch evidence '
                    'must be reviewed and pinned before qualification becomes PASS.')
(a.output / 'snapshot-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
plan = {'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip(),
        'baseline': str(baseline), 'output': str(a.output.resolve()),
        'workload': 'four independent fresh 131072-token prompts; zero cached tokens',
        'changed': ['HIP DSO: qualified selector plus HC fusion', 'HC fusion opt-in enabled'],
        'unchanged': ['server executable', 'server configuration', 'prompts', '2048-row cohort',
                      'context capacity', 'expert policy', 'power mode', 'timing instrumentation'],
        'launch_authorized': False, 'qualification': receipt['qualification'],
        'pins': pins}
(a.output / 'PLAN.json').write_text(json.dumps(plan, indent=2) + '\n')
print(json.dumps({'prepared': str(a.output), 'qualification': receipt['qualification'],
                  'server_started': False}))
