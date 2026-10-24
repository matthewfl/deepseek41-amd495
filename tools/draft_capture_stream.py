#!/usr/bin/env python3
"""One-shot draft-capture rearming; diagnostic only, never waits in the engine.

Use ``with DraftCaptureStream(capture_dir, archive_dir, provenance=...)`` ONLY
around an instrumented diagnostic request after benchmark timing. Missing arms
skip rounds; this helper neither guarantees complete sampling nor labels targets.
"""
from __future__ import annotations
import argparse
import copy
import json
import math
import os
from pathlib import Path
import signal
import threading
import time
import uuid

PAYLOADS = ('features.f32', 'noise.f32', 'noise_ids.i32', 'hidden.f32', 'confidence_hidden.f32')
ARCHIVE_FILES = ('claimed', *PAYLOADS, 'metadata.json')
CASE_ID = 'capture_case_id'


class DraftCaptureStream:
    def __init__(self, directory: Path, archive: Path, *, provenance: dict | None = None,
                 poll_seconds: float = .005, max_captures: int = 256,
                 claimed_timeout: float = 60., max_step_tokens: int | None = None,
                 parent_pid: int | None = None):
        self.directory, self.archive = Path(directory).resolve(), Path(archive).resolve()
        if poll_seconds <= 0 or claimed_timeout <= 0 or not 1 <= max_captures <= 4096:
            raise ValueError('invalid poll/timeout/capture bound')
        if max_step_tokens is not None and max_step_tokens < 1:
            raise ValueError('max_step_tokens must be positive')
        if parent_pid is not None and parent_pid < 1:
            raise ValueError('parent_pid must be positive')
        self.provenance = copy.deepcopy(provenance or {})
        self.poll_seconds, self.max_captures = poll_seconds, max_captures
        self.claimed_timeout, self.max_step_tokens, self.parent_pid = claimed_timeout, max_step_tokens, parent_pid
        self.session_id = uuid.uuid4().hex
        self._stop, self._ready = threading.Event(), threading.Event()
        self._thread = None
        self._lock = threading.Lock()
        self._expected = None
        self._claim_seen = None
        self._partial_archive = None
        self._manifest = {'schema': 'ds41-draft-stream-v1', 'scope': 'instrumented diagnostic only',
                          'complete_round_sampling_guaranteed': False,
                          'session_id': self.session_id, 'cases': [], 'gaps': [], 'errors': [],
                          'stop_reason': None, 'pending_on_stop': None}

    @property
    def manifest_path(self):
        return self.archive / 'manifest.json'

    def snapshot(self):
        with self._lock:
            return copy.deepcopy(self._manifest)

    def _save(self):
        temp = self.archive / '.manifest.tmp'
        temp.write_text(json.dumps(self.snapshot(), indent=2) + '\n')
        os.replace(temp, self.manifest_path)

    def _parent_alive(self):
        if self.parent_pid is None:
            return True
        try:
            os.kill(self.parent_pid, 0)
            return True
        except ProcessLookupError:
            return False
        except PermissionError:
            return True

    def _arm(self):
        if self._stop.is_set() or not self._parent_alive():
            return False
        if any((self.directory / name).exists() for name in ('arm', 'claimed', 'metadata.json')):
            raise ValueError('another arm or unarchived capture exists')
        index = len(self._manifest['cases'])
        self._expected = f'{self.session_id}:{index}'
        value = {**self.provenance, CASE_ID: self._expected}
        temp = self.directory / f'.arm.{self.session_id}.tmp'
        try:
            temp.write_text(json.dumps(value) + '\n')
            if self._stop.is_set():
                return False
            # Publish only a complete JSON document. Engine atomically claims it.
            os.replace(temp, self.directory / 'arm')
        finally:
            temp.unlink(missing_ok=True)
        self._claim_seen = None
        return True

    @staticmethod
    def _validate_payloads(directory, metadata):
        sizes = {'features.f32': math.prod(metadata['features_shape']) * 4,
                 'noise.f32': math.prod(metadata['noise_shape']) * 4,
                 'noise_ids.i32': metadata['block_size'] * 4,
                 'hidden.f32': math.prod(metadata['hidden_shape']) * 4,
                 'confidence_hidden.f32': math.prod(metadata['hidden_shape']) * 4}
        if metadata.get('dtype') != 'float32-native-endian' or any(v < 0 for v in sizes.values()):
            raise ValueError('unsupported capture dtype/shape')
        for name, size in sizes.items():
            if (directory / name).stat().st_size != size:
                raise ValueError(f'incomplete payload: {name}')

    def _consume(self):
        metadata_file = self.directory / 'metadata.json'
        if not metadata_file.exists():
            return False
        if self._expected is None:
            raise ValueError('unarmed metadata publication')
        metadata = json.loads(metadata_file.read_text())
        if metadata.get('provenance', {}).get(CASE_ID) != self._expected:
            raise ValueError('stale or unexpected capture case ID')
        if metadata.get('forward_success') is not True:
            raise ValueError('draft capture reports forward failure')
        claimed = json.loads((self.directory / 'claimed').read_text())
        if claimed.get(CASE_ID) != self._expected:
            raise ValueError('claimed provenance differs from metadata')
        self._validate_payloads(self.directory, metadata)
        index = len(self._manifest['cases'])
        destination = self.archive / f'{index:03d}'
        staging = self.archive / f'.{index:03d}.pending'
        self._partial_archive = staging
        staging.mkdir()  # Never overwrite an existing archive, even on failure.
        for name in ARCHIVE_FILES:
            os.rename(self.directory / name, staging / name)
        os.rename(staging, destination)
        self._partial_archive = None
        position = int(metadata['position'])
        with self._lock:
            previous = self._manifest['cases'][-1] if self._manifest['cases'] else None
            if previous:
                delta = position - previous['position']
                if delta <= 0:
                    self._manifest['gaps'].append({'kind': 'position_reset_or_repeat', 'previous_position': previous['position'], 'position': position})
                elif self.max_step_tokens and delta > self.max_step_tokens:
                    self._manifest['gaps'].append({'kind': 'position_jump', 'previous_position': previous['position'], 'position': position,
                        'minimum_uncaptured_rounds': (delta - 1) // self.max_step_tokens})
            self._manifest['cases'].append({'name': f'{index:03d}', 'capture': str(destination),
                'metadata': str(destination / 'metadata.json'), 'position': position,
                'seed_token': metadata['seed_token'], CASE_ID: self._expected})
        self._expected = None
        self._save()
        return True

    def _run(self):
        try:
            self._arm()
            self._ready.set()
            while True:
                self._consume()  # Drain an already completed capture on stop too.
                if self._stop.is_set() or not self._parent_alive():
                    with self._lock:
                        self._manifest['stop_reason'] = 'stopped' if self._stop.is_set() else 'parent_exited'
                    break
                if len(self._manifest['cases']) >= self.max_captures:
                    with self._lock:
                        self._manifest['stop_reason'] = 'capture_limit'
                    break
                if self._expected is None:
                    self._arm()
                if (self.directory / 'claimed').exists():
                    if self._claim_seen is None:
                        self._claim_seen = time.monotonic()
                    elif time.monotonic() - self._claim_seen > self.claimed_timeout:
                        raise TimeoutError('claimed capture did not publish metadata')
                self._stop.wait(self.poll_seconds)
        except Exception as error:
            with self._lock:
                self._manifest['errors'].append({'case_id': self._expected, 'error': str(error)})
                self._manifest['stop_reason'] = 'error'
        finally:
            # Own arm only; claimed/partial payloads belong to the engine and
            # are preserved if it has not published a completion record.
            arm = self.directory / 'arm'
            if arm.exists():
                try:
                    if json.loads(arm.read_text()).get(CASE_ID) == self._expected:
                        arm.unlink(missing_ok=True)
                except (OSError, ValueError):
                    pass
            if self._expected and (self.directory / 'claimed').exists():
                with self._lock:
                    self._manifest['pending_on_stop'] = {'case_id': self._expected, 'directory': str(self.directory)}
            if self._partial_archive is not None:
                with self._lock:
                    self._manifest['partial_archive'] = str(self._partial_archive)
            try:
                self._save()
            except OSError as error:
                with self._lock:
                    self._manifest['errors'].append({'case_id': self._expected, 'error': str(error)})
                    self._manifest['stop_reason'] = 'error'
            finally:
                self._ready.set()

    def __enter__(self):
        if self._thread is not None:
            raise RuntimeError('capture stream cannot be restarted')
        if self.directory == self.archive:
            raise ValueError('capture and archive directories must differ')
        self.directory.mkdir(parents=True, exist_ok=True)
        self.archive.mkdir(parents=True, exist_ok=True)
        if self.directory.stat().st_dev != self.archive.stat().st_dev:
            raise ValueError('capture archival requires the same filesystem')
        if any((self.directory / name).exists() for name in ('arm', *ARCHIVE_FILES, 'metadata.json.tmp')):
            raise ValueError('capture directory contains a stale or active capture')
        if any(self.archive.iterdir()):
            raise ValueError('archive directory must be empty')
        self._thread = threading.Thread(target=self._run, name='draft-capture-stream', daemon=True)
        self._thread.start()
        if not self._ready.wait(5.):
            self.close()
            raise TimeoutError('capture watcher did not start')
        if self.snapshot()['errors']:
            self.close()
            raise RuntimeError(self.snapshot()['errors'][0]['error'])
        return self

    def close(self):
        if self._thread is not None:
            self._stop.set()
            self._thread.join()
        return self.snapshot()

    def __exit__(self, kind, value, traceback):
        result = self.close()
        if kind is None and result['errors']:
            raise RuntimeError('draft capture stream: ' + result['errors'][0]['error'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path, required=True)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--parent-pid', type=int, required=True)
    parser.add_argument('--provenance', type=Path)
    parser.add_argument('--max-captures', type=int, default=256)
    parser.add_argument('--max-step-tokens', type=int)
    args = parser.parse_args()
    provenance = json.loads(args.provenance.read_text()) if args.provenance else {}
    with DraftCaptureStream(args.directory, args.archive, provenance=provenance,
                            parent_pid=args.parent_pid, max_captures=args.max_captures,
                            max_step_tokens=args.max_step_tokens) as watcher:
        for sig in (signal.SIGINT, signal.SIGTERM):
            signal.signal(sig, lambda *_: watcher._stop.set())
        while watcher._thread.is_alive():
            watcher._thread.join(.2)
    print(watcher.manifest_path)


if __name__ == '__main__':
    main()
