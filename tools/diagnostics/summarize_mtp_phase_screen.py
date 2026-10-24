"""Summarize offline block-screen bounds, never a serving TPS forecast."""
import argparse
import json
from pathlib import Path
import statistics


def summarize(rows):
    baselines={r['case']:r for r in rows if r['block']==2}
    assert len(rows)==3*len(baselines)
    result={'scope':'same-state offline proposal approximation; not serving TPS',
            'serving_equivalence':all(r['matches_recorded_proposals'] for r in baselines.values()),
            'excluded_baseline_mismatches':[dict(case=r['case'],proposal=r['proposal'],recorded=r['recorded'])
                                            for r in baselines.values() if not r['matches_recorded_proposals']],
            'phases':{}}
    for phase in ('cold','continued'):
        phase_result={}
        for scope in ('all_uncensored','baseline_matched_uncensored'):
            selected=[r for r in rows if r['phase']==phase and not r['labels_censored'] and
                      (scope=='all_uncensored' or baselines[r['case']]['matches_recorded_proposals'])]
            phase_result[scope]={}
            for block in (2,3,5):
                group=[r for r in selected if r['block']==block]
                phase_result[scope][str(block)]={
                    'cases':len(group),
                    'first_correct':sum(r['proposal'][1]==r['target_old_branch'][0] for r in group),
                    'prefix_lower':sum(r['prefix_lower'] for r in group),
                    'prefix_upper':sum(r['prefix_upper'] for r in group),
                    'unknown_second':sum(r['second_label_unknown'] for r in group),
                    'mean_core_ms':statistics.mean(r['core_ms'] for r in group),
                    'mean_forward_plus_q3_head_ms':statistics.mean(r['forward_plus_q3_head_ms'] for r in group)}
        result['phases'][phase]=phase_result
    return result

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('rows',type=Path);p.add_argument('output',type=Path);a=p.parse_args()
    result=summarize(json.loads(a.rows.read_text()));a.output.write_text(json.dumps(result,indent=2)+'\n')
    print(json.dumps(result,indent=2))
