#!/usr/bin/env python3
"""Check retained GDB/physical receipts and optionally full external binary dumps."""
import argparse,pathlib,json,re,filecmp
p=argparse.ArgumentParser();p.add_argument('evidence',type=pathlib.Path);p.add_argument('--dumps',type=pathlib.Path);a=p.parse_args();rows=json.load(open(a.evidence/'provider/results.json'));report={}
for label in ['ratio1','ratio2','mixed']:
 off,on=[r for r in rows if r['name'].startswith(label)];assert off['returncode']==on['returncode']==0;assert off['bytes']==on['bytes'] and off['sha256']==on['sha256'];assert off['physical_lines']==on['physical_lines'];assert any('used=0 physical=0 pending=0'in s for s in off['physical_lines'])
 for r in [off,on]:
  s=(a.evidence/'provider'/(r['name']+'.log')).read_text();assert 'committed_routes_exact=1 native_counts_exact=1 perrequest_journals_exact=1'in s;assert 'PASS actual coordinator 4 initial distinct requests'in s;assert 'exited normally'in s
 equal=None
 if a.dumps:equal=filecmp.cmp(a.dumps/(off['name']+'.bin'),a.dumps/(on['name']+'.bin'),shallow=False);assert equal
 report[label]={'sha256':off['sha256'],'bytes':off['bytes'],'physical_receipts':off['physical_lines'],'external_full_byte_compare':equal}
def cases(mode):
 t=(a.evidence/f'fallback-{mode}.log').read_text();assert 'PASS all typed/fallback cases'in t and'exited normally'in t;return re.findall(r'^PASS (.+ bytes=\d+ hash=[0-9a-f]+)$',t,re.M)
assert cases('off')==cases('on') and len(cases('on'))==10
report['fallback_cases']=cases('on');print(json.dumps(report,indent=2))
