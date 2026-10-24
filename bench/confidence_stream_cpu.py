"""Join a single native request's traced q3 states to captured confidence rows.

Scores are teacher-forced, one-step cost scenarios, never rollout TPS predictions.
"""
import argparse
import collections
import json
from pathlib import Path
import re
import numpy as np
from confidence_width_cpu import headers, bf16


def request_rounds(text, request):
    pending = []; selected = []
    for line in text.splitlines():
        if '[ds4-spec-token]' in line or '[ds4-spec-cmp]' in line:
            pending.append(line)
        if '[ds4-spec-summary]' not in line:
            continue
        fields = dict(re.findall(r'(\w+)=([^\s]+)', line))
        if int(fields['request']) == request:
            selected.append((fields, pending))
        pending = []
    if len(selected) != 1:
        raise ValueError('request must have exactly one terminal summary')
    summary, lines = selected[0]
    if summary['ok'] != '1' or summary['stop_requested'] != '0':
        raise ValueError('failed/stopped request cannot supply acceptance labels')
    groups = collections.defaultdict(list); cmp = {}
    for line in lines:
        m = re.search(r'out=(\d+) step=(\d+) slot=(\d+) token=(\d+)( bonus)?', line)
        if m:
            out, step, slot, token = map(int, m.group(1, 2, 3, 4))
            groups[step].append((out, slot, token, bool(m.group(5))))
        m = re.search(r'step=(\d+) pos=(\d+) draft=\[([^]]*)\].*acc=(\d+)', line)
        if m:
            cmp[int(m[1])] = (int(m[2]), list(map(int, m[3].split())), int(m[4]))
    if sorted(groups) != list(range(int(summary['steps']))):
        raise ValueError('missing or nonconsecutive traced steps')
    position = int(summary['start_pos']); expected_out = None; rounds = []; seed = None
    for step, records in sorted(groups.items()):
        if not 1 <= len(records) <= 3 or [r[1] for r in records] != list(range(1, len(records)+1)):
            raise ValueError('not a complete fixed-q3 token trace')
        if [r[3] for r in records] != [False]*(len(records)-1)+[True]:
            raise ValueError('missing final bonus or truncated token trace')
        for out, *_ in records:
            if expected_out is not None and out != expected_out:
                raise ValueError('nonconsecutive output trace')
            expected_out = out+1
        accepted = len(records)-1
        p1 = records[0][2] if accepted else None
        if step in cmp:
            pos, proposals, acc = cmp[step]
            if pos != position or acc != len(records):
                raise ValueError('comparison disagrees with reconstructed position/acceptance')
            p1 = proposals[0]
        rounds.append(dict(step=step, position=position, accepted=accepted, proposal1=p1, seed=seed))
        seed = records[-1][2]
        position += len(records)
    if sum(1+r['accepted'] for r in rounds) != int(summary['generated']):
        raise ValueError('summary generation count disagrees with trace')
    # Last round may be shortened by output budget/EOS. Never train or score it.
    return summary, rounds[:-1]


def join(manifest, rounds, model):
    h = headers(model)
    def read(name, dtype, shape):
        return np.memmap(model, mode='r', dtype=dtype, offset=h[name][2], shape=shape)
    w = bf16(read('dflash.dspark.confidence.weight', '<u2', (5376,))).astype(np.float64)
    bias = float(read('dflash.dspark.confidence.bias', '<f4', (1,))[0])
    markov = read('dflash.dspark.markov.w1', '<u2', (129280, 256))
    by_position = {r['position']: r for r in rounds}; result = []; seen = set()
    for case in json.loads(manifest.read_text())['cases']:
        metadata = json.loads(Path(case['metadata']).read_text()); pos = metadata['position']
        if pos not in by_position: continue
        if pos in seen: raise ValueError('duplicate capture position in selected request')
        seen.add(pos); r = dict(by_position[pos])
        if r['seed'] is not None and metadata['seed_token'] != r['seed']:
            raise ValueError('capture seed disagrees with selected request; wrong request/context')
        raw = np.fromfile(Path(case['capture'])/'confidence_hidden.f32', dtype='<f4').reshape(-1, 5120)
        if len(raw) < 2 or not np.isfinite(raw).all(): raise ValueError('invalid confidence capture')
        probs = []
        for i, prev in enumerate((metadata['seed_token'], r['proposal1'])):
            if prev is None: probs.append(None); continue
            z = float(w[:5120]@raw[i].astype(np.float64)+w[5120:]@bf16(markov[prev]).astype(np.float64)+bias)
            probs.append(float(np.exp(-np.logaddexp(0., -z))))
        r.update(probabilities=probs, case=case['name']); result.append(r)
    return sorted(result, key=lambda r:r['step'])


def evaluate(rows, costs, widths):
    split = len(rows)//2; train, test = rows[:split], rows[split:]
    if not train or not test: raise ValueError('need at least two joined states')
    # Missing p2 never selects q2 from a p2 threshold: safe fixed-q3 fallback.
    def choose(r, t1, t2):
        p1, p2 = r['probabilities']
        if 1 in widths and p1 < t1: return 1
        if p2 is not None and p2 < t2: return 2
        return 3
    def score(data, policy):
        qs = [policy(r) for r in data]
        outputs = sum(1+min(r['accepted'], q-1) for r,q in zip(data,qs))
        seconds = sum(costs[q] for q in qs)
        return dict(outputs=outputs, scenario_seconds=seconds, rate=outputs/seconds,
                    widths=dict(collections.Counter(qs)))
    t1s = sorted({0., 1.} | {r['probabilities'][0] for r in train}) if 1 in widths else [0.]
    t2s = sorted({0., 1.} | {r['probabilities'][1] for r in train if r['probabilities'][1] is not None})
    best = max(((a,b) for a in t1s for b in t2s), key=lambda t:score(train,lambda r:choose(r,*t))['rate'])
    return dict(train_count=len(train), heldout_count=len(test), thresholds=best,
        heldout=score(test, lambda r:choose(r,*best)), fixed3=score(test, lambda r:3),
        oracle_ceiling=score(test, lambda r:max(widths, key=lambda q:(1+min(r['accepted'],q-1))/costs[q])),
        missing_p2=sum(r['probabilities'][1] is None for r in test))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for flag in ('manifest','log','model','output'): p.add_argument('--'+flag,type=Path,required=True)
    p.add_argument('--request',type=int,required=True)
    p.add_argument('--cost-ms',type=float,nargs=3,required=True,metavar=('Q1','Q2','Q3'))
    p.add_argument('--budget-disabled',action='store_true',required=True,
                   help='assert diagnostic has no thinking-budget token substitutions')
    a=p.parse_args()
    if any(not np.isfinite(v) or v<=0 for v in a.cost_ms): p.error('costs must be finite positive')
    summary, rounds=request_rounds(a.log.read_text(errors='replace'),a.request)
    rows=join(a.manifest,rounds,a.model); costs=dict(zip((1,2,3),(v/1000 for v in a.cost_ms)))
    result=dict(scope='conditional one-step heldout scenarios; no rollout/TPS claim',summary=summary,
                terminal_round_censored=True,trace_rounds=len(rounds),joined=len(rows),cost_seconds=costs,
                q23=evaluate(rows,costs,(2,3)),q123=evaluate(rows,costs,(1,2,3)),rows=rows)
    a.output.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__': main()
