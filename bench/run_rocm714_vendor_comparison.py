#!/usr/bin/env python3
"""Execute the prepared, sequential vendor control; never changes installed libraries."""
import argparse, hashlib, json, math, os, pathlib, signal, subprocess, sys, time
ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'tools'))
from gpu_lock import exclusive_gpu

def digest(path):
    with open(path, 'rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('plan', type=pathlib.Path)
    args = p.parse_args()
    plan = json.loads(args.plan.read_text())
    out = args.plan.parent
    result_file = out/'execution.json'
    if result_file.exists():
        raise SystemExit('This plan has execution evidence already; do not overwrite it')
    pins = {**plan['same_binary'], **plan['same_converters']}
    for arm in plan['arms'].values():
        pins.update(arm['elf_resolution_sha256'])
    def verify():
        for path, expected in pins.items():
            if digest(path) != expected:
                raise RuntimeError('Dependency changed: ' + path)
    result = {'status': 'RUNNING', 'scope': 'isolated short same-shape vendor comparison', 'cases': []}
    def save():
        result_file.write_text(json.dumps(result, indent=2)+'\n')
    with exclusive_gpu():
        verify()
        save()
        try:
            for case in plan['commands_after_gpu_release_and_parent_review']:
                arm = plan['arms'][case['arm']]
                env = {k:v for k,v in os.environ.items() if not k.startswith(('LUCE_', 'GGML_', 'DS41_', 'ROCP', 'ATT_', 'HSA_TOOLS'))}
                for key in arm['unset_environment']:
                    env.pop(key, None)
                env.update(arm['set_environment'])
                env.update(case['environment_add'])
                started = time.monotonic()
                with open(case['log'], 'x') as log:
                    proc = subprocess.Popen(case['argv'], env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    try:
                        code = proc.wait(timeout=case['timeout_seconds'])
                    except BaseException:
                        os.killpg(proc.pid, signal.SIGTERM)
                        try: proc.wait(timeout=5)
                        except subprocess.TimeoutExpired:
                            os.killpg(proc.pid, signal.SIGKILL)
                            proc.wait()
                        raise
                entry = {'arm':case['arm'], 'role':case['role'], 'rows':case['rows'], 'returncode':code, 'wall_s':time.monotonic()-started, 'log':case['log']}
                result['cases'].append(entry)
                save()
                if code != 0:
                    raise RuntimeError('Benchmark failed; inspect '+case['log'])
                lines = [s for s in pathlib.Path(case['log']).read_text().splitlines() if s.startswith('RESULT ')]
                if len(lines) != 1:
                    raise RuntimeError('Missing/ambiguous RESULT')
                row = dict(word.split('=',1) for word in lines[0].split()[1:])
                for key in ('full_NMSE', 'fp64_reference_NMSE', 'fp64_lt_NMSE'):
                    value = float(row[key])
                    if not math.isfinite(value) or value > (1e-6 if key == 'full_NMSE' else 1e-4):
                        raise RuntimeError('Numerical screen failed '+key)
                maps = pathlib.Path(case['environment_add']['DS41_VENDOR_MAPS']).read_text()
                mapped_paths = {str(pathlib.Path(s.split()[-1]).resolve()) for s in maps.splitlines() if s.split()[-1].startswith('/')}
                for path, expected in arm['elf_resolution_sha256'].items():
                    if str(pathlib.Path(path).resolve()) not in mapped_paths or digest(path) != expected:
                        raise RuntimeError('Runtime mapping mismatch: '+path)
                entry['result'] = row
                entry['actual_runtime_maps_verified'] = True
                save()
                print(case['arm'], case['role'], 'rocBLAS', row['gemm_rocblas_ms'], 'Lt', row['gemm_lt_ms'], flush=True)
            verify()
            result['status'] = 'PASS'
        except BaseException as error:
            result['status'] = 'FAILED'
            result['error'] = repr(error)
            raise
        finally:
            save()

if __name__ == '__main__':
    main()
