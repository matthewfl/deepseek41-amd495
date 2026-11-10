#!/usr/bin/env python3
"""One bounded documented-UMC response test; no HWCR or GPU operations."""
import argparse
import fcntl
import json
import os
import pathlib
import signal
import struct
import sys
import time
from probe_umc_msr_readonly import TARGET, PPR, cpu0_info, cpu0_online

ENABLE = 1 << 31
CONTROL_BASE = 0xC0010800
COUNTER_BASE = 0xC0010801
USED = tuple(4 * umc for umc in range(16))
BUFFER_BYTES = 256 * 1024 * 1024
DEADLINE_SECONDS = 9

class ProbeStopped(Exception):
    pass

class Device:
    def __init__(self, fd, journal):
        self.fd, self.journal = fd, journal
        self.journal_errors = []
    def read(self, address):
        data = os.pread(self.fd, 8, address)
        if len(data) != 8:
            raise OSError('Short MSR read')
        return struct.unpack('<Q', data)[0]
    def log(self, row, restoring):
        try:
            self.journal.write(json.dumps(row) + '\n'); self.journal.flush()
            os.fsync(self.journal.fileno())
        except OSError as exc:
            self.journal_errors.append(str(exc))
            if not restoring: raise
            # A failed disk must never prevent stopping/restoring a counter.
            print(json.dumps({'emergency_restore_journal': row, 'journal_error': str(exc)}),
                  file=sys.stderr, flush=True)
    def write(self, address, value, phase):
        restoring = phase.startswith('restore_')
        row = {'phase': phase, 'address': hex(address), 'value': hex(value),
               'monotonic_ns': time.monotonic_ns(), 'status': 'attempt'}
        self.log(row, restoring)  # Persist intent before any possible side effect.
        try:
            if os.pwrite(self.fd, struct.pack('<Q', value), address) != 8:
                raise OSError('Short MSR write')
        except BaseException as exc:
            row.update(status='error', error=str(exc))
            self.log(row, restoring)
            raise
        row['status'] = 'completed'
        self.log(row, restoring)

def check_target():
    info = cpu0_info(pathlib.Path('/proc/cpuinfo').read_text())
    if any(info.get(k) != v for k, v in TARGET.items()):
        raise ValueError('Wrong CPU0 target; no MSR writes permitted')
    if not cpu0_online(pathlib.Path('/sys/devices/system/cpu/online').read_text()):
        raise ValueError('CPU0 is offline')
    return {k: info.get(k) for k in (*TARGET, 'model name', 'stepping', 'microcode')}

def response(device, workload, deadline):
    """All hardware writes are confined here, with restoration in finally."""
    report = {'status': 'not_started', 'used_slots': list(USED), 'writes_attempted': False,
              'restore_errors': [], 'restore_verified': False}
    saved = {}
    dirty = False
    touched = set()
    try:
        controls = [device.read(CONTROL_BASE + 2*i) for i in range(64)]
        report['initial_controls'] = [hex(x) for x in controls]
        if any(x & ENABLE for x in controls):
            raise RuntimeError('At least one of all64 UMC slots is enabled; refusing all writes')
        saved = {i: (controls[i], device.read(COUNTER_BASE + 2*i)) for i in USED}
        report['saved_used_slots'] = {str(i): {'control': hex(c), 'counter': hex(n)}
                                      for i, (c, n) in saved.items()}
        if time.monotonic() >= deadline:
            raise TimeoutError('Deadline before programming')
        dirty = True
        report['writes_attempted'] = True
        # Only slot0 of each four-slot UMC is touched. HWCR is never accessed.
        for i in USED:
            touched.add(i)  # Intent precedes the first possible partial write.
            device.write(COUNTER_BASE + 2*i, 0, 'reset_free_slot')
            device.write(CONTROL_BASE + 2*i, ENABLE | 0x0a, 'enable_CAS_both_directions')
        initial = [device.read(COUNTER_BASE + 2*i) for i in USED]
        begin = time.monotonic_ns()
        result = workload(deadline)
        end = time.monotonic_ns()
        for i in USED:
            device.write(CONTROL_BASE + 2*i, 0, 'stop_measurement')
        final = [device.read(COUNTER_BASE + 2*i) for i in USED]
        if any(b < a for a, b in zip(initial, final)):
            raise RuntimeError('Nonmonotonic counter; no wrap or width assumption permitted')
        deltas = [b-a for a, b in zip(initial, final)]
        report.update(workload=result, begin_monotonic_ns=begin, end_monotonic_ns=end,
                      initial_counts=initial, final_counts=final, deltas=deltas)
        if not any(deltas):
            raise RuntimeError('All16 counters stayed zero; stop without retry or undocumented enable')
        report['status'] = 'response_observed_not_byte_calibrated'
    except BaseException as exc:
        report['status'] = 'terminal_failure'
        report['error'] = {'type': type(exc).__name__, 'message': str(exc)}
    finally:
        if dirty:
            # Further SIGINT/SIGTERM must not interrupt restoration. SIGKILL cannot be handled.
            blocked = signal.pthread_sigmask(signal.SIG_BLOCK, {signal.SIGINT, signal.SIGTERM, signal.SIGALRM})
            handlers = {s: signal.signal(s, signal.SIG_IGN) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM)}
            signal.setitimer(signal.ITIMER_REAL, 0)
            try:
                restore_slots = [i for i in USED if i in touched]
                report['restore_slots'] = restore_slots
                # Unattempted slots remain unchanged; restore every attempted slot even after errors.
                for i in restore_slots:
                    try: device.write(CONTROL_BASE + 2*i, 0, 'restore_disable')
                    except BaseException as exc: report['restore_errors'].append(f'disable slot{i}: {exc}')
                for i in restore_slots:
                    control, counter = saved[i]
                    for address, value, phase in [(COUNTER_BASE+2*i, counter, 'restore_counter'),
                                                   (CONTROL_BASE+2*i, control, 'restore_control')]:
                        try: device.write(address, value, phase)
                        except BaseException as exc: report['restore_errors'].append(f'{phase} slot{i}: {exc}')
                for i in restore_slots:
                    control, counter = saved[i]
                    try:
                        if device.read(CONTROL_BASE+2*i) != control or device.read(COUNTER_BASE+2*i) != counter:
                            raise RuntimeError('Restored value mismatch')
                    except BaseException as exc: report['restore_errors'].append(f'verify slot{i}: {exc}')
                report['restore_verified'] = not report['restore_errors']
                if report['restore_errors']: report['status'] = 'RESTORATION_FAILED_requires_review'
            finally:
                signal.pthread_sigmask(signal.SIG_SETMASK, blocked)
                for s, handler in handlers.items(): signal.signal(s, handler)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=pathlib.Path, required=True)
    parser.add_argument('--read-receipt', type=pathlib.Path, default=pathlib.Path('/home/llm-server/ds41-adaptive-runtime/state/umc-msr-readonly.json'))
    parser.add_argument('--run', action='store_true', required=True,
                        help='Explicitly authorize documented counter programming for this response test')
    args = parser.parse_args()
    started = time.monotonic(); deadline = started + DEADLINE_SECONDS
    result = {'schema': 1, 'PPR': PPR, 'limit_seconds_excluding_restoration': DEADLINE_SECONDS,
              'scope': 'CPU read response only. CAS byte conversion, DRAM traffic and GPU coverage NOT qualified.',
              'MSR_writes': 'Only16fixed documented slot0 control/counter pairs; no HWCR access'}
    def stop(signum, frame): raise ProbeStopped(f'Signal{signum}; restore then stop')
    handlers = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGALRM)}
    signal.setitimer(signal.ITIMER_REAL, DEADLINE_SECONDS)
    fd = lock = None
    try:
        # Refuse wrong target before opening the MSR device or allocating the workload.
        result['cpu0'] = check_target()
        receipt = json.loads(args.read_receipt.read_text())
        expected_addresses = {'0xc0010800', '0xc0010801', '0xc001087e', '0xc001087f'}
        if receipt.get('status') != 'readable_not_counting_qualified' or {x.get('address') for x in receipt.get('registers', [])} != expected_addresses:
            raise ValueError('Missing or failed four-endpoint read-only receipt')
        if any(receipt.get('cpu0', {}).get(k) != v for k, v in TARGET.items()):
            raise ValueError('Read-only receipt target mismatch')
        result['read_receipt_path'] = str(args.read_receipt)
        with args.output.open('x') as output, pathlib.Path(str(args.output)+'.writes.jsonl').open('x') as journal:
            try:
                # Existing project lock only; do not create/chown/chmod it or the MSR device.
                lock = os.open('/home/llm-server/.cache/ds41-gpu.lock', os.O_RDONLY | os.O_CLOEXEC)
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                payload = bytearray(b'\x01') * BUFFER_BYTES  # touch pages before programming
                def workload(limit):
                    checksum = 0
                    for _ in range(2):
                        if time.monotonic() >= limit: raise TimeoutError('Workload deadline')
                        checksum += sum(payload)
                    if checksum != 2*BUFFER_BYTES: raise RuntimeError('CPU read checksum mismatch')
                    if time.monotonic() >= limit: raise TimeoutError('Workload deadline')
                    return {'logical_bytes_read': 2*BUFFER_BYTES, 'passes': 2,
                            'buffer_bytes': BUFFER_BYTES, 'checksum': checksum, 'expected_checksum': 2*BUFFER_BYTES}
                fd = os.open('/dev/cpu/0/msr', os.O_RDWR | os.O_CLOEXEC | os.O_NOFOLLOW)
                device = Device(fd, journal)
                result.update(response(device, workload, deadline))
                result['journal_errors'] = device.journal_errors
                if device.journal_errors: result['status'] = 'terminal_failure_journal_error'
            except BaseException as exc:
                result.update(status='terminal_failure', error={'type': type(exc).__name__, 'message': str(exc)})
            finally:
                if fd is not None: os.close(fd)
                if lock is not None: os.close(lock)
                result['elapsed_seconds_including_restoration'] = time.monotonic()-started
                json.dump(result, output, indent=2); output.write('\n')
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for s, handler in handlers.items(): signal.signal(s, handler)
    print(f'{result["status"]}: {args.output}')
    return 0 if result.get('status') == 'response_observed_not_byte_calibrated' and result.get('restore_verified') else 2

if __name__ == '__main__': sys.exit(main())
