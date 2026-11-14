#!/usr/bin/env python3
"""Record full-profile committed expert precision observations during a pi test.

Start before pi, stop with Ctrl-C after its requests finish. No GPU readback or
server restart: this reads the existing asynchronous /metrics snapshots.
"""
import argparse
import json
from pathlib import Path
import time
from urllib.request import urlopen


def summarize(samples):
    total = native = resets = 0
    for previous, current in zip(samples, samples[1:]):
        a, b = previous['routes'], current['routes']
        dt, dn = b['total'] - a['total'], b['native'] - a['native']
        if dt < 0 or dn < 0 or dn > dt:
            resets += 1
            continue
        total += dt
        native += dn
    return dict(observed_expert_selections=total, native_fp4=native,
                compact_iq2_q2=total-native,
                native_fp4_percent=100*native/total if total else None,
                compact_iq2_q2_percent=100*(total-native)/total if total else None,
                excluded_reset_intervals=resets)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--url', default='http://127.0.0.1:8142')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--interval', type=float, default=5)
    p.add_argument('--duration', type=float, default=0, help='seconds; 0 means until Ctrl-C')
    args = p.parse_args()
    if args.interval <= 0 or args.duration < 0:
        p.error('interval must be positive and duration nonnegative')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result = dict(scope='full-profile committed journal observations; server-wide, not per HTTP request',
                  limitations=['Excludes fast-profile demand and rejected speculative work.',
                               'Snapshots lag inference; allow an idle tail before stopping.',
                               'Compact is IQ2/Q2, not a measured IQ1 category.',
                               'Counter-reset intervals are excluded; do not combine across restarts.'],
                  samples=[])

    def sample():
        with urlopen(args.url.rstrip('/') + '/metrics', timeout=10) as response:
            metrics = json.load(response)
        backend = metrics['backend']
        if not backend.get('owner_snapshot_valid', False):
            raise RuntimeError('owner snapshot is not valid')
        owner = backend['owner']
        routes = owner['route_observations']
        if routes['scope'] != 'committed_journal_snapshot':
            raise RuntimeError('unexpected route counter scope')
        result['samples'].append(dict(time=time.time(), routes=routes,
                                      hot_versions=owner['hot_versions'],
                                      hot_bytes=owner['hot_bytes'],
                                      capacity_deferrals=owner['capacity_deferrals'],
                                      owner=owner,
                                      maintenance=backend.get('maintenance', {}),
                                      memory=backend.get('memory', {}),
                                      baseline=backend.get('baseline', {})))
        result['summary'] = summarize(result['samples'])
        temp = args.output.with_suffix(args.output.suffix + '.tmp')
        temp.write_text(json.dumps(result, indent=2) + '\n')
        temp.replace(args.output)

    started = time.monotonic()
    try:
        sample()
        print('Recording expert precision. Start pi now; Ctrl-C after requests finish.', flush=True)
        while not args.duration or time.monotonic() - started < args.duration:
            remaining = args.duration - (time.monotonic()-started) if args.duration else args.interval
            time.sleep(min(args.interval, max(0, remaining)))
            sample()
    except KeyboardInterrupt:
        sample()
    print(json.dumps(result['summary'], indent=2))


if __name__ == '__main__':
    main()
