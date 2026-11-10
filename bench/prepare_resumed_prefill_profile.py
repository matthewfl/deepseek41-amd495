#!/usr/bin/env python3
"""Freeze current text runtime for the existing reviewed four128K HIP trace protocol."""
import argparse, hashlib, json, pathlib, shutil, subprocess, sys
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
from server import ServerConfig
p = argparse.ArgumentParser(description=__doc__)
p.add_argument('--output', type=pathlib.Path, required=True)
a = p.parse_args()
out = a.output.resolve()
out.mkdir(parents=True, exist_ok=False)
old = pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-hip-profile-v4')
# Reuse the already exercised process-tree watchdog, clocks, correlation controller,
# diverse prompts and telemetry. Do not mutate or rerun the old evidence directory.
for name in ('launch.py', 'control.py', 'sample.py', 'profile_clock.py', 'diagnostic_driver.py'):
    shutil.copy2(old / name, out / name)
shutil.copytree(old / 'expected-prompts', out / 'expected-prompts')
config_text = (old / 'server.toml').read_text().replace('mtp = false', 'mtp = false\nvision = false')
(out / 'server.toml').write_text(config_text)
c = ServerConfig.read(out / 'server.toml')
build = ROOT / 'build/server'
runtime = out / 'runtime'
runtime.mkdir()
files = {'ds41-server': build / 'ds41-server'}
ggml = build / 'runtime/deps/llama.cpp/ggml/src'
for name in ('libggml.so.0', 'libggml-base.so.0', 'libggml-cpu.so.0'):
    files[name] = ggml / name
files['libggml-hip.so.0'] = ggml / 'ggml-hip/libggml-hip.so.0'
sha = lambda q: hashlib.file_digest(q.open('rb'), 'sha256').hexdigest()
pins = {}
for name, source in files.items():
    target = runtime / name
    shutil.copy2(source.resolve(), target)
    pins[str(target)] = sha(target)
    assert pins[str(target)] == sha(source)
# Public current AR configuration, with the same read-only trace flag as before.
env = c.environment({}, profile=True)
env['LUCE_DS41_PROFILE_DECODE_ONLY'] = '0'
env.update(GGML_CUDA_DS41_PREFILL_FUSED64='1', LUCE_DS41_RAW_RING_TAIL_SPANS='1')
(out / 'baseline-environment.json').write_text(json.dumps(env, indent=2) + '\n')
(out / 'native-command.json').write_text(json.dumps(c.command(runtime / 'ds41-server'), indent=2) + '\n')
for q in [*out.glob('*.py'), out / 'server.toml', out / 'baseline-environment.json', out / 'native-command.json', *sorted((out / 'expected-prompts').glob('*.json'))]:
    pins[str(q)] = sha(q)
(out / 'pins.json').write_text(json.dumps(pins, indent=2) + '\n')
receipt = {'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(),
           'scope': 'Fresh current-build 4x131072 kernel+HIP+ROCTX attribution, not untraced TPS',
           'context_capacity': c.context, 'slots': c.concurrency, 'member_rows': c.chunk,
           'vision': c.vision, 'mtp': c.mtp, 'power': 'unchanged balanced',
           'precision': 'unchanged adaptive baseline/current best loaded experts',
           'old_protocol': str(old), 'runtime_files': {k: pins[str(runtime/k)] for k in files}}
(out / 'snapshot-receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
for q in out.glob('*.py'):
    compile(q.read_text(), str(q), 'exec')
print(json.dumps(receipt, indent=2))
