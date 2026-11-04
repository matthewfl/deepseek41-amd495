#!/usr/bin/env python3
"""Copy an executable and its project libraries, then verify loader resolution."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess


def resolved_libraries(binary: Path, environment: dict[str, str]) -> dict[str, Path]:
    output = subprocess.check_output(['ldd', str(binary)], env=environment, text=True)
    result = {}
    for line in output.splitlines():
        fields = line.split()
        if len(fields) >= 3 and fields[1] == '=>':
            if fields[2] == 'not':
                raise RuntimeError('Unresolved library: ' + line.strip())
            result[fields[0]] = Path(fields[2]).resolve(strict=True)
    return result


def digest(path: Path) -> str:
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def snapshot(binary: Path, project: Path, destination: Path) -> dict:
    binary, project = binary.resolve(strict=True), project.resolve(strict=True)
    environment = dict(os.environ)
    environment.pop('LD_LIBRARY_PATH', None)
    libraries = {name: path for name, path in resolved_libraries(binary, environment).items()
                 if path.is_relative_to(project)}
    if not libraries:
        raise RuntimeError('No project libraries found; refusing an unverified snapshot')
    destination.mkdir(parents=True, exist_ok=False)
    destination = destination.resolve()
    target = destination / binary.name
    shutil.copy2(binary, target)
    for name, path in libraries.items():
        shutil.copy2(path, destination / name)
    environment['LD_LIBRARY_PATH'] = str(destination)
    loaded = resolved_libraries(target, environment)
    for name in libraries:
        expected = destination / name
        if loaded.get(name) != expected:
            raise RuntimeError(f'{name} resolves outside snapshot: {loaded.get(name)}')
    receipt = {
        'executable': str(target), 'source_executable': str(binary),
        'executable_sha256': digest(target), 'LD_LIBRARY_PATH': str(destination),
        'libraries': {name: {'source': str(source), 'snapshot': str(destination / name),
                             'sha256': digest(destination / name)}
                      for name, source in libraries.items()},
        'verified': True,
    }
    (destination / 'snapshot.json').write_text(json.dumps(receipt, indent=2) + '\n')
    return receipt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--binary', type=Path, required=True)
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(snapshot(args.binary, args.project, args.output), indent=2))


if __name__ == '__main__':
    main()
