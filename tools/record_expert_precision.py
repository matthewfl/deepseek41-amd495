#!/usr/bin/env python3
"""Record full-profile committed expert precision observations during a pi test.

Start before pi, stop with Ctrl-C after its requests finish. No GPU readback or
server restart: this reads /metrics and one bulk /admin/experts/usage snapshot.
The latter copies existing CPU counters, without requesting a GPU readback.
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
                non_native=total-native,
                native_fp4_percent=100*native/total if total else None,
                non_native_percent=100*(total-native)/total if total else None,
                excluded_reset_intervals=resets)


def usage_entries(snapshot):
    if snapshot.get('scope') != 'committed_journal_snapshot' or snapshot.get('native_counter') != 'exact_committed_native_fp4':
        raise ValueError('unexpected expert usage counter scope')
    result = {}
    for entry in snapshot['entries']:
        key = (entry['layer'], entry['expert'])
        if key in result:
            raise ValueError('duplicate expert usage entry')
        for field in ('layer', 'expert', 'total', 'native', 'last_window', 'observed_version'):
            if type(entry[field]) is not int or entry[field] < 0:
                raise ValueError('invalid expert usage ' + field)
        if entry['native'] > entry['total']:
            raise ValueError('native counter exceeds total')
        result[key] = entry
    return result


class UsageRecorder:
    """Keep one previous roster and cumulative deltas, not N full rosters.

    Exact native counts come from journal counters. Neither observed formats
    nor frequency estimates assign precision to an interval's selections.
    """
    def __init__(self):
        self.previous = None
        self.sequence = None
        self.histogram = {}
        self.excluded_entries = 0
        self.excluded_snapshots = 0

    def observe(self, snapshot):
        current = usage_entries(snapshot)
        sequence = snapshot['sequence']
        interval = dict(sequence=sequence, age_ms=snapshot['age_ms'],
                        initialized=bool(sequence), total=0, native=0, excluded_entries=0)
        if self.previous is not None:
            # A changed roster or backwards sequence cannot be one coherent
            # process interval. Resume from this sample as a new baseline.
            if current.keys() != self.previous.keys() or sequence < self.sequence:
                self.excluded_snapshots += 1
                interval['excluded_snapshot'] = True
            else:
                misses = []
                for key, entry in current.items():
                    old = self.previous[key]
                    total = entry['total'] - old['total']
                    native = entry['native'] - old['native']
                    if total < 0 or native < 0 or native > total:
                        self.excluded_entries += 1
                        interval['excluded_entries'] += 1
                        continue
                    row = self.histogram.setdefault(key, dict(total=0, native=0))
                    row['total'] += total
                    row['native'] += native
                    interval['total'] += total
                    interval['native'] += native
                    if total > native:
                        misses.append(dict(layer=key[0], expert=key[1], total=total,
                            native=native, non_native=total-native,
                            frequency=entry['frequency'], last_window=entry['last_window'],
                            observed_format=entry['observed_format'],
                            observed_version=entry['observed_version']))
                interval['largest_non_native'] = sorted(misses,
                    key=lambda row: (-row['non_native'], row['layer'], row['expert']))[:32]
        self.previous, self.sequence = current, sequence
        interval['native_fp4_percent'] = 100*interval['native']/interval['total'] if interval['total'] else None
        return interval

    def report(self):
        ranked = sorted(self.histogram.items(), key=lambda row: (-row[1]['total'], row[0]))
        total = sum(row['total'] for _, row in ranked)
        native = sum(row['native'] for _, row in ranked)
        roster = self.previous or {}
        rows = []
        for key, counts in ranked:
            if not counts['total']:
                continue
            current = roster.get(key, {})
            rows.append(dict(layer=key[0], expert=key[1], **counts,
                non_native=counts['total']-counts['native'],
                frequency=current.get('frequency'), last_window=current.get('last_window'),
                observed_format=current.get('observed_format'),
                observed_version=current.get('observed_version')))
        concentration = []
        for percent in (1, 5, 10, 20, 50):
            n = max(1, (len(roster)*percent+99)//100) if roster else 0
            selected = sum(counts['total'] for _, counts in ranked[:n])
            concentration.append(dict(expert_percent=percent, experts=n,
                selection_percent=100*selected/total if total else None))
        return dict(observed_expert_selections=total, native_fp4=native,
            non_native=total-native,
            native_fp4_percent=100*native/total if total else None,
            roster_experts=len(roster), used_experts=len(rows),
            concentration=concentration, experts=rows,
            excluded_entry_intervals=self.excluded_entries,
            excluded_snapshot_intervals=self.excluded_snapshots)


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
                               'Non-native is an exact remainder, not a split into IQ1/IQ2/Q2.',
                               'Observed format/version describe the last consumed journal snapshot, not every selection in its interval.',
                               'Per-expert intervals and /metrics may have different observation times.',
                               'Counter-reset intervals are excluded; do not combine across restarts.'],
                  samples=[])

    usage_recorder = UsageRecorder()

    def sample():
        with urlopen(args.url.rstrip('/') + '/metrics', timeout=10) as response:
            metrics = json.load(response)
        backend = metrics['backend']
        if not backend.get('owner_snapshot_valid', False):
            raise RuntimeError('owner snapshot is not valid')
        owner = backend['owner']
        owner_routes = owner['route_observations']
        if owner_routes['scope'] != 'committed_journal_snapshot':
            raise RuntimeError('unexpected route counter scope')
        with urlopen(args.url.rstrip('/') + '/admin/experts/usage', timeout=10) as response:
            usage = json.load(response)
        usage_interval = usage_recorder.observe(usage)
        # Use the same fresh committed CPU roster as the per-expert histogram.
        # An owner /metrics snapshot can legitimately predate this observation.
        routes = dict(scope=usage['scope'],
                      total=sum(entry['total'] for entry in usage['entries']),
                      native=sum(entry['native'] for entry in usage['entries']),
                      sequence=usage['sequence'], age_ms=usage['age_ms'])
        result['samples'].append(dict(time=time.time(), routes=routes,
                                      owner_route_observations=owner_routes,
                                      expert_usage_interval=usage_interval,
                                      hot_versions=owner['hot_versions'],
                                      hot_bytes=owner['hot_bytes'],
                                      native_resident_bytes=owner.get('native_resident_bytes'),
                                      resident_owned_bytes=owner.get('resident_owned_bytes'),
                                      capacity_deferrals=owner['capacity_deferrals'],
                                      owner=owner,
                                      maintenance=backend.get('maintenance', {}),
                                      memory=backend.get('memory', {}),
                                      baseline=backend.get('baseline', {})))
        result['summary'] = summarize(result['samples'])
        result['per_expert'] = usage_recorder.report()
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
