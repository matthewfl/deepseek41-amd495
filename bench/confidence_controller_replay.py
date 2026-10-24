"""Drive actual C++ controller; conditional cost scenarios, never trajectory TPS."""
import argparse,json,subprocess,collections
from pathlib import Path

def run(binary,rows,costs,reset=()):
    lines=[]
    for i,r in enumerate(rows):
        if i in reset:lines.append('R')
        p=r['probabilities']
        if any(v is None for v in p):raise ValueError('complete head replay required')
        lines.append(f"S {p[0]} {p[1]} {r['accepted']}")
    output=subprocess.check_output([str(binary),*map(str,costs)],input='\n'.join(lines)+'\n',text=True)
    result=[]
    for row,line in zip(rows,output.splitlines()):
        q,n,c,s1,s2=map(float,line.split());result.append(dict(q=int(q),outputs=int(n),cost_ms=c,scales=[s1,s2]))
    if len(result)!=len(rows):raise ValueError('runner output count mismatch')
    return result

def score(rows,decisions,c3):
    seconds=sum(d['cost_ms'] for d in decisions)/1000
    outputs=sum(d['outputs'] for d in decisions)
    fixed=sum(1+r['accepted'] for r in rows)/(len(rows)*c3/1000)
    rate=outputs/seconds
    return dict(states=len(rows),widths=dict(collections.Counter(d['q'] for d in decisions)),
                outputs=outputs,scenario_seconds=seconds,conditional_rate=rate,fixed3_rate=fixed,
                conditional_gain=rate/fixed-1,decisions=decisions)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for x in ('binary','cold','continued','output'):p.add_argument('--'+x,type=Path,required=True)
    p.add_argument('--cost-ms',type=float,nargs=2,required=True)
    a=p.parse_args();cold=json.loads(a.cold.read_text())['rows'];cont=json.loads(a.continued.read_text())['rows']
    cut=len(cold)//2; both=cold+cont; c2,c3=a.cost_ms
    causal=run(a.binary,both,a.cost_ms)
    fresh=run(a.binary,both,a.cost_ms,reset=(len(cold),))
    result=dict(scope='actual header, teacher-forced states; no rollout or deployment TPS claim',
      mechanical_frozen_width_cost_ms=dict(q2=c2,q3=c3),
      cold_chronological_heldout=score(cold[cut:],causal[cut:len(cold)],c3),
      continued_fresh_request=score(cont,fresh[len(cold):],c3),
      continued_hypothetical_cold_calibration_carry=score(cont,causal[len(cold):],c3))
    a.output.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
