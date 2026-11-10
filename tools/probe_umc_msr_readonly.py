#!/usr/bin/env python3
"""One-shot, read-only UMC MSR visibility probe. Never programs a counter."""
import argparse
import errno
import hashlib
import json
import os
import pathlib
import platform
import struct
import sys
import time

TARGET = {'vendor_id': 'AuthenticAMD', 'cpu family': '26', 'model': '112'}
MSRS = [('control_first', 0xC0010800), ('counter_first', 0xC0010801),
        ('control_last', 0xC001087E), ('counter_last', 0xC001087F)]
PPR = {'document': '57930 Rev 3.00, 2025-04-30, Family 1Ah Model 70h A0',
       'pdf_sha256': 'f16ccd11834e5b153a716fe8b7da4867344697403c7d35e4f499cabe6d9dee39',
       'sections': 'UMC_PerfMonCtl pp238-239; UMC_PerfMonCntr p240',
       'range': '64 control/counter pairs, C0010800..C001087F; this probe reads four endpoints only'}
PRIOR_CPUID = {'scope': 'Earlier unprivileged local CPUID probe, not re-executed by this script',
               'leaf': '0x80000022', 'subleaf': 0,
               'eax': '0x00000007', 'ebx': '0x00402106', 'ecx': '0x0000ffff', 'edx': '0x00000000',
               'df_pmcs': 8, 'umc_pmcs': 0,
               'source_sha256': '589ef560f9555d475226b5794bf083b8a276d909e46fb67556208fa4dbc77af1',
               'binary_sha256': '0c3aa7fc2622eb7ae6d291b73a826b77abefb770cfde733e4adcbb96f83033d3'}

def cpu0_info(text):
    for block in text.split('\n\n'):
        fields = dict(line.split(':', 1) for line in block.splitlines() if ':' in line)
        fields = {k.strip(): v.strip() for k, v in fields.items()}
        if fields.get('processor') == '0':
            return fields
    raise ValueError('CPU0 missing from /proc/cpuinfo')

def cpu0_online(text):
    for item in text.strip().split(','):
        bounds = item.split('-')
        if int(bounds[0]) <= 0 <= int(bounds[-1]):
            return True
    return False

def probe():
    report = {'schema': 1, 'time_ns': time.time_ns(), 'kernel': platform.release(),
              'script_sha256': hashlib.sha256(pathlib.Path(__file__).read_bytes()).hexdigest(),
              'PPR': PPR, 'prior_CPUID': PRIOR_CPUID, 'device': '/dev/cpu/0/msr',
              'access': 'O_RDONLY; one pread of 8 bytes per endpoint; no retries',
              'registers': [], 'writes_performed': False,
              'limits': ['Read success does not establish active or implemented UMC counters.',
                         'Zero values can mean unsupported counters; no counting or traffic claim.',
                         'No HWCR access, no counter programming, no permission changes.']}
    fd = None
    try:
        info = cpu0_info(pathlib.Path('/proc/cpuinfo').read_text())
        report['cpu0'] = {k: info.get(k) for k in (*TARGET, 'model name', 'stepping', 'microcode')}
        if any(info.get(k) != v for k, v in TARGET.items()):
            raise ValueError('CPU0 is not the qualified AuthenticAMD family26 model112 target')
        online = pathlib.Path('/sys/devices/system/cpu/online').read_text().strip()
        report['online_cpus'] = online
        if not cpu0_online(online):
            raise ValueError('CPU0 is offline')
        fd = os.open('/dev/cpu/0/msr', os.O_RDONLY | os.O_CLOEXEC | os.O_NOFOLLOW)
        for name, address in MSRS:
            data = os.pread(fd, 8, address)
            if len(data) != 8:
                raise OSError(errno.EIO, 'Short MSR read; stopping without retry')
            report['registers'].append({'name': name, 'address': f'0x{address:08x}',
                                        'value': f'0x{struct.unpack("<Q", data)[0]:016x}'})
        report['status'] = 'readable_not_counting_qualified'
    except (OSError, ValueError) as exc:
        report['status'] = 'terminal_failure_no_retry'
        report['error'] = {'type': type(exc).__name__, 'errno': getattr(exc, 'errno', None),
                           'message': str(exc)}
    finally:
        if fd is not None:
            os.close(fd)
    return report

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=pathlib.Path, required=True,
                        help='New JSON path; an existing file is never overwritten')
    args = parser.parse_args()
    # Reserve output before touching MSRs. A destination mistake must not trigger a probe.
    fd = os.open(args.output, os.O_WRONLY | os.O_CREAT | os.O_EXCL | os.O_CLOEXEC | os.O_NOFOLLOW, 0o644)
    with os.fdopen(fd, 'w') as stream:
        report = probe()
        json.dump(report, stream, indent=2)
        stream.write('\n')
    print(f'{report["status"]}: {args.output}')
    return 0 if report['status'] == 'readable_not_counting_qualified' else 2

if __name__ == '__main__':
    sys.exit(main())
