#!/usr/bin/env python3
import pathlib,json,collections,numpy as np
root=pathlib.Path.home()/'.cache/ds41-runs';result={}
def stats(v):return {'count':len(v),'mean':float(np.mean(v)),'median':float(np.median(v)),'p90':float(np.percentile(v,90)),'min':min(v),'max':max(v)}
for name,ui,pcs,reg in [('IREE',root/'iree-qb-att-v2/capture/ui_output_agent_65343_dispatch_8',{7808},'v[214:217]'),('rocBLAS',root/'dense-qb-rocblas-att/ui_output_agent_37700_dispatch_1',{1966244,1965468},'v[200:203]')]:
 c=json.loads((ui/'code.json').read_text())['code'];d=collections.defaultdict(list)
 for f in ui.glob('se*wv*.json'):
  ins=json.loads(f.read_text())['wave']['instructions'];last=None;mma=bars=0;lastmma=None
  for x in ins:
   op=c[x[4]][0]
   if op.startswith(('buffer_load','global_load'))and reg in op:last=x;mma=bars=0;lastmma=None
   if'wmma'in op:mma+=1;lastmma=x[0]+x[2]
   if'barrier'in op:bars+=1
   if c[x[4]][5]in pcs:
    assert last is not None
    d['load_issue_to_wait_first_attempt'].append(x[0]-(last[0]+last[2]));d['wait_preissue_stall'].append(x[2]);d['load_issue_to_wait_success'].append(x[0]+x[2]-(last[0]+last[2]));d['WMMA_between_load_and_wait'].append(mma);d['barriers_between_load_and_wait'].append(bars)
    if lastmma is not None:d['last_MMA_issue_to_wait_attempt'].append(x[0]-lastmma)
 result[name]={k:stats(v)for k,v in d.items()}
p=root/'iree-qb-att-v2/prefetch-distance.json';p.write_text(json.dumps(result,indent=2)+'\n');print(p.read_text())
