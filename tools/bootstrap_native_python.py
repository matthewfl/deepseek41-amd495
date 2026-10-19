#!/usr/bin/env python3
"""Restore private ABI dependencies for the existing ROCm PyTorch environment.

Does not install or modify system packages or the PyTorch environment. Artifact
URLs/hashes are pinned in the checked-in dependency records. OpenMPI additionally
requires successful pacman-key signature verification using the host keyring.
"""
from pathlib import Path
import hashlib
import json
import subprocess
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / 'cache/dependencies'


def download(url, digest=None):
    path = CACHE / url.rsplit('/', 1)[1]
    if not path.exists() or digest and hashlib.sha256(path.read_bytes()).hexdigest() != digest:
        temporary = path.with_name(path.name + '.partial')
        with urllib.request.urlopen(url, timeout=60) as response, temporary.open('wb') as output:
            while chunk := response.read(1024 * 1024):
                output.write(chunk)
        if digest and hashlib.sha256(temporary.read_bytes()).hexdigest() != digest:
            temporary.unlink()
            raise RuntimeError('artifact SHA256 mismatch: ' + url)
        temporary.replace(path)
    return path


def main():
    CACHE.mkdir(parents=True, exist_ok=True)
    mpi = json.loads((ROOT / 'records/private-openmpi.json').read_text())
    package = download(mpi['source'], mpi['sha256'])
    signature = download(mpi['source'] + '.sig')
    subprocess.run(['pacman-key', '--verify', str(signature), str(package)], check=True)
    prefix = CACHE / 'openmpi4'
    prefix.mkdir(exist_ok=True)
    subprocess.run(['bsdtar', '-xf', str(package), '-C', str(prefix)], check=True)
    prefix = CACHE / 'rocm72'
    prefix.mkdir(exist_ok=True)
    record = json.loads((ROOT / 'records/private-rocm-dependencies.json').read_text())
    for dependency in record['packages']:
        package = download(dependency['url'], dependency['sha256'])
        members = subprocess.check_output(['ar', 't', str(package)], text=True).splitlines()
        member = next(x for x in members if x.startswith('data.tar'))
        archive = CACHE / (package.name + '.data.tar')
        with archive.open('wb') as output:
            subprocess.run(['ar', 'p', str(package), member], stdout=output, check=True)
        subprocess.run(['bsdtar', '-xf', str(archive), '-C', str(prefix)], check=True)
        archive.unlink()
    print('Private dependencies restored; run scripts/native-python.sh.')


if __name__ == '__main__':
    main()
