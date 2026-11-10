#!/usr/bin/env python3
"""Offline accepted-wave-only LLVM23 packet frontiers. No GPU or clock claims."""
import pathlib,json,collections,statistics
root=pathlib.Path.home()/'.cache/ds41-runs/iree-qb-late-raster-v1'
# loadPC, actual readiness gatePC, first consuming LDS storePC, operand
spec=[(0x1c24,0x1eb8,0x1ed0,'X'),(0x1c2c,0x1eb8,0x1ed8,'W'),(0x1c38,0x1eb8,0x1ef8,'X'),(0x1c40,0x1eb8,0x1ebc,'X'),(0x1c48,0x1ec4,0x1ec8,'X'),(0x1c54,0x1ee0,0x1ee4,'W'),(0x1c5c,0x1eec,0x1ef0,'W'),(0x1c64,0x1f00,0x1f04,'W')]
def stats(v):
 v=sorted(v);return {'count':len(v),'mean':statistics.mean(v),'median':statistics.median(v),'min':v[0],'p90':v[int(.9*(len(v)-1))],'max':v[-1]}
result={'scope':'Accepted complete waves only; raw decoder ticks, successful issue=time+stall. Perwave waits overlap; no exclusive walltime, physical latency or cache-level claim. First shared gate protects several already-issued X/W packets; incremental later gate stalls are not independent packet latencies.','arms':{}}
for arm in ['baseline','mapped']:
 p=root/('att-'+arm+'-v1');gate=json.load(open(p/'independent-integrity-phases.json'));assert gate['status'].startswith('PASS')
 ui=pathlib.Path(gate['UI']);code=json.load(open(ui/'code.json'))['code'];data=collections.defaultdict(lambda:collections.defaultdict(list))
 for name in gate['accepted_wave_files']:
  ins=json.load(open(ui/name))['wave']['instructions'];by=collections.defaultdict(list)
  for i,x in enumerate(ins):by[code[x[4]][5]].append((i,x))
  for load,wait,store,operand in spec:
   ls,ws,ss=by[load],by[wait],by[store];assert len(ls)==len(ws)==len(ss)==39,(name,hex(load),len(ls),len(ws),len(ss))
   for (li,l),(wi,w),(si,s)in zip(ls,ws,ss):
    assert li<wi<si
    between=ins[li+1:wi];mma=sum('wmma' in code[x[4]][0]for x in between);bars=sum('barrier'in code[x[4]][0]for x in between)
    assert mma==32 and bars==2,(name,hex(load),mma,bars)
    vals={'load_issue_to_wait_attempt':w[0]-(l[0]+l[2]),'wait_preissue_stall':w[2],'load_issue_to_wait_success':w[0]+w[2]-(l[0]+l[2]),'wait_success_to_LDS_publication':s[0]+s[2]-(w[0]+w[2]),'WMMA_between':mma,'barriers_between':bars}
    key=f'{operand}_load{load:x}_gate{wait:x}_store{store:x}'
    for k,v in vals.items():assert v>=0;data[key][k].append(v)
 result['arms'][arm]={'accepted_waves':len(gate['accepted_wave_files']),'packet_groups':{k:{n:stats(v)for n,v in d.items()}for k,d in data.items()}}
out=root/'packet-frontiers.json';out.write_text(json.dumps(result,indent=2)+'\n');print(out)
for arm,r in result['arms'].items():
 print(arm)
 for k,d in r['packet_groups'].items():print(k,'lead',round(d['load_issue_to_wait_attempt']['mean'],1),'wait',round(d['wait_preissue_stall']['mean'],1),'publish',round(d['wait_success_to_LDS_publication']['mean'],1))
