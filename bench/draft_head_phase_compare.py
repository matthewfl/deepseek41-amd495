"""Conditional proposal yield bounds; never reuse labels after changed prefix."""
import argparse,json,collections
from pathlib import Path

def prefix_bounds(proposals, recorded, known):
    accepted=0
    for i,p in enumerate(proposals):
        # A target row is valid only under the original preceding token IDs.
        if proposals[:i]!=recorded[:i] or i>=len(known) or known[i] is None:
            return accepted,len(proposals)
        if p!=known[i]:return accepted,accepted
        accepted+=1
    return accepted,accepted

def compare(screen,replays,round_ms=144.,extra_ms=None,require_recorded_1k=True):
    if extra_ms is None:extra_ms={0:4.,1024:0.,4096:.45}
    cases={str(Path(c['capture']).resolve()):c for c in screen['cases'] if not c['labels_censored']}
    groups=collections.defaultdict(list)
    for path in replays:
        for line in path.read_text().splitlines():
            try:r=json.loads(line)
            except json.JSONDecodeError:continue
            if r.get('kind')!='stream_head_replay':continue
            key=str(Path(r['capture']).resolve())
            if key not in cases:continue
            c=cases[key]
            if c['position']!=r['position'] or c['capture_case_id']!=r['capture_case_id']:
                raise ValueError('replay provenance mismatch')
            groups[(c['phase'],r['candidates'])].append((c,r))
    result=[]
    for (phase,k),pairs in sorted(groups.items()):
        if len({c['capture'] for c,r in pairs})!=len(pairs):raise ValueError('duplicate replay cases')
        lo=hi=base=first_hits=first_samples=corrected=regressed=0
        for c,r in pairs:
            recorded=c['recorded'];known=c['target_known'];proposals=r['ids'][1:]
            if require_recorded_1k and k==1024 and proposals!=recorded:raise ValueError('1K replay does not reproduce recorded chain')
            a,b=prefix_bounds(proposals,recorded,known); old,old_upper=prefix_bounds(recorded,recorded,known)
            if old!=old_upper:raise ValueError('recorded acceptance label incomplete')
            lo+=a;hi+=b;base+=old
            if known and known[0] is not None:
                first_samples+=1;first_hits+=proposals[0]==known[0]
                corrected+=recorded[0]!=known[0] and proposals[0]==known[0]
                regressed+=recorded[0]==known[0] and proposals[0]!=known[0]
        n=len(pairs)
        result.append(dict(phase=phase,candidates=k,cases=n,
            complete_chain_matches_recorded=sum(r['ids'][1:]==c['recorded'] for c,r in pairs),
            first_target_hits=first_hits,
            first_target_samples=first_samples,first_failures_corrected=corrected,first_successes_lost=regressed,
            accepted_proposals_lower=lo,accepted_proposals_upper=hi,recorded_accepted=base,
            conditional_output_gain_bounds=[(n+v)/(n+base)-1 for v in (lo,hi)],
            break_even_extra_round_ms_bounds=[round_ms*((n+v)/(n+base)-1) for v in (lo,hi)],
            baseline_round_ms_scenario=round_ms,extra_head_ms_scenario=extra_ms[k],
            conditional_rate_gain_bounds=[((n+v)/(n+base))*round_ms/(round_ms+extra_ms[k])-1 for v in (lo,hi)],
            cost_scenario_note='supplied mechanical cost scenario; not measured online variant time'))
    return dict(scope='conditional same-state bounds; original target labels; no rollout TPS claim',
                require_recorded_1k=require_recorded_1k,results=result)

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--screen',type=Path,required=True)
    p.add_argument('--replay',type=Path,nargs='+',required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--round-ms',type=float,default=144.);p.add_argument('--full-extra-ms',type=float,default=4.)
    p.add_argument('--fourk-extra-ms',type=float,default=.45)
    p.add_argument('--allow-changed-chain',action='store_true',
                   help='diagnostic artifact/core replay may change1K proposals; retain original target labels')
    p.add_argument('--variant-extra-ms',type=float,help='measured whole-round cost delta scenario for1K replay')
    a=p.parse_args()
    if a.round_ms<=0 or min(a.full_extra_ms,a.fourk_extra_ms)<0 or (a.variant_extra_ms is not None and a.round_ms+a.variant_extra_ms<=0):p.error('invalid cost scenario')
    a.output.write_text(json.dumps(compare(json.loads(a.screen.read_text()),a.replay,a.round_ms,
        {0:a.full_extra_ms,1024:a.variant_extra_ms or 0.,4096:a.fourk_extra_ms},
        not a.allow_changed_chain),indent=2)+'\n')
if __name__=='__main__':main()
