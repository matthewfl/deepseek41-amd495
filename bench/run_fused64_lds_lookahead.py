#!/usr/bin/env python3
import pathlib,subprocess,json,hashlib,re,statistics
root=pathlib.Path(__file__).resolve().parents[1];out=pathlib.Path('/home/llm-server/.cache/ds41-runs/fused64-lds-lookahead-v1');records=[]
for index,arm in enumerate(['baseline','candidate','candidate','baseline']):
 tag='-'+str(index)+'-'+arm;cmd=['python3',str(root/'bench/run_check_prefill_fused64_operator.py'),'--backend',str(out),'--tokens','2048','--library-arm',arm,'--tag='+tag];subprocess.run(cmd,check=True,timeout=140);p=out/('operator-2048'+tag);s=(p/'gdb.log').read_text();assert 'exited normally' in s and 'PASS optin fused64' in s
 vals=[float(x)for x in re.findall(r'TIMING .*fused1 HIP_ms([0-9.]+)',s)];records.append({'arm':arm,'path':str(p),'HIP_samples_ms':vals,'median_ms':statistics.median(vals)})
 a=out/'operator-2048-0-baseline'
 if index:
  n=0
  for f in a.glob('output*.bin'):
   with f.open('rb')as old,(p/f.name).open('rb')as new:
    while b:=old.read(8<<20):assert b==new.read(len(b)),f.name;n+=len(b)
  records[-1]['full_output_bytes_bitexact']=n
 (out/'ABBA-results.json').write_text(json.dumps(records,indent=2)+'\n')
old=[x for r in records if r['arm']=='baseline'for x in r['HIP_samples_ms']];new=[x for r in records if r['arm']=='candidate'for x in r['HIP_samples_ms']];print('ABBA',statistics.median(old),statistics.median(new),statistics.median(old)/statistics.median(new))

print('FOLLOWUP_GATE',statistics.median(old)/statistics.median(new)>=1.10 and records[0]['median_ms']>records[1]['median_ms'] and records[3]['median_ms']>records[2]['median_ms'])
