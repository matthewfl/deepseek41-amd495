#!/usr/bin/env python3
"""CPU-only fixed Q_B comparison receipt. Rates are not clock-normalized."""
import argparse,hashlib,json,re,statistics
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--artifact',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();src=a.artifact
text=(src/'q_b-2048.log').read_text()
def fields(s):return dict(re.findall(r'([A-Za-z_][A-Za-z_0-9]*)=([^\s]+)',s))
result={'scope':'single upstream fixed F32acc Q_B instance, synthetic MXFP8 weights/F32 inputs with canonical BF16 boundaries; no serving result','source_commit':'ea3aa74fc984b9d1ef7c48b86cdcc45c93b732b2','full_checks':[fields(s)for s in text.splitlines()if s.startswith('FULL_CHECK')],'results':[fields(s)for s in text.splitlines()if s.startswith('RESULT ')],'raw_windows':[fields(s)for s in text.splitlines()if s.startswith('RAW_WINDOW ')],'all_cost_windows':[fields(s)for s in text.splitlines()if s.startswith('FINAL_ALL_WINDOW ')]}
if len(result['full_checks'])!=4 or len(result['results'])!=3 or len(result['all_cost_windows'])!=6:raise RuntimeError('incomplete run')
lt=min(float(v['all_ms']) for v in result['results'][:2]);ext=float(result['results'][2]['all_ms']);result['best_vendor_over_external_all_cost']=lt/ext;result['material_gate_1_20_pass']=lt/ext>=1.2
result['resource']=json.loads((src.parent/'external-wmma-qb-source-v1/resource-gate.json').read_text())
events=[json.loads(s)for s in(src/'q_b-2048.events.jsonl').read_text().splitlines()];start=next(e['monotonic_ns']for e in events if e['line']=='WARMUP_END');end=max(e['monotonic_ns']for e in events if e['line'].startswith('FINAL_ALL_WINDOW '));samples=[json.loads(s)for s in(src/'q_b-2048.telemetry.jsonl').read_text().splitlines()];samples=[x for x in samples if start<=x['monotonic_ns']<=end]
result['filtered_telemetry_after_warmup']={}
for path in sorted({p for x in samples for p in x['values']}):
 values=[float(x['values'][path])for x in samples if path in x['values']and x['values'][path].isdigit()]
 if values:result['filtered_telemetry_after_warmup'][path]={'samples':len(values),'raw_min':min(values),'raw_median':statistics.median(values),'raw_max':max(values),'unit':'Hz'if 'freq'in path else'uW'}
a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(a.output)
