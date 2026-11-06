#!/usr/bin/env python3
import pathlib,json,statistics
p=pathlib.Path.home()/'.cache/ds41-runs/native-packed-bf16-compile-v1/qualification';rows=json.loads((p/'results.json').read_text());report=[]
for size in [256,682,2048]:
 rr=[x for x in rows if x['rows']==size]
 if len(rr)!=8:raise SystemExit(f'Incomplete T{size}: {len(rr)}/8')
 for scenario in range(3):
  rounds=[]
  for rnd in range(2):
   group=rr[rnd*4:rnd*4+4];a=[float(x['timings'][scenario][f'packed{size*4}_ms'])for x in group if x['arm']=='baseline'];b=[float(x['timings'][scenario][f'packed{size*4}_ms'])for x in group if x['arm']=='candidate'];rounds.append({'baseline_ms':statistics.mean(a),'candidate_ms':statistics.mean(b),'speedup':statistics.mean(a)/statistics.mean(b)})
  report.append({'T':size,'packed_rows':size*4,'scenario':scenario,'routing':'mixed-original' if size==2048 else 'native-heavy-uniform48' if scenario!=1 else 'native-heavy-hot8','rounds':rounds,'speedup':statistics.mean(x['baseline_ms']for x in rounds)/statistics.mean(x['candidate_ms']for x in rounds)})
gated=[r for r in report if r['T']in [256,682]and r['scenario']==0];passed=all(r['speedup']>=1.20 and all(x['speedup']>=1.20 for x in r['rounds'])for r in gated)
out={'correctness':'24 fullFFN GDB processes normal; tinydecode all524288words; baseline/candidate fullhidden/final SHA identity; split/packed/replay and referenced-weight immutability;64FP64spots firstbaseline/candidate eachsize','gate':'at least1.20x completepackedFFN bothnativeheavyuniform q128/q341 and bothrounds','gate_pass':passed,'integration':'eligible for review' if passed else 'closed: no integration or variants','timings':report,'scope':'complete model-free FFN syntheticactivations/routes;48authenticnativepayloads; owners all384retained. Events before externalhash/FP64 checks are qualified only after all pass. No serving speed or physical bandwidth claim.'};(p/'timing-summary.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out,indent=2))
