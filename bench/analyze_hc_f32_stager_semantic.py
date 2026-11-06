#!/usr/bin/env python3
"""Summarize semantic diagnostics and learned-choice overlap, without GPU."""
import pathlib,argparse,json,re,hashlib,numpy as np
p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path);a=p.parse_args();d=a.artifact/'references';out={'scope':'synthetic two-layer semantic diagnostic; no model-quality acceptance','arms':{},'choices':[]}
for arm in ['off','on']:
 s=(a.artifact/f'{arm}-gdb.log').read_text();out['arms'][arm]={'structural_completed31_refund0':'STRUCTURAL_DIAGNOSTIC_COMPLETE boundaries31 refunds0' in s,'quality_status':re.findall(r'^QUALITY_GATES_FAILED .*$',s,re.M),'structural_failure':re.findall(r'^FAIL .*$',s,re.M),'boundary_gate_failures':s.count('NUMERICAL_GATE_FAILED boundary'),'reported_choice_differences':s.count('QUALITY_CHOICE_DIFFERENCE'),'head_top1':re.findall(r'^HC_STAGER_HEAD .*$',s,re.M),'worst_boundary_nmse':max([float(x)for x in re.findall(r'^HC_STAGER field=.*? nmse=?([\deE.+-]+)',s,re.M)]or[0]),'worst_boundary_abs':max([float(x)for x in re.findall(r'^HC_STAGER field=.*? maxabs=?([\deE.+-]+)',s,re.M)]or[0])}
for f in sorted(d.glob('choice-arm0-*-selected_ids.bin')):
 b=d/f.name.replace('arm0','arm1');
 if not b.exists():continue
 x=np.fromfile(f,np.int32).reshape(-1,2);y=np.fromfile(b,np.int32).reshape(-1,2);over=np.sum(x[:,:,None]==y[:,None,:],axis=(1,2));out['choices'].append({'key':f.name[len('choice-arm0-'):-len('-selected_ids.bin')],'tokens':len(x),'changed_words':int(np.count_nonzero(x!=y)),'different_order_or_set_tokens':int(np.count_nonzero(np.any(x!=y,axis=1))),'overlap_count_histogram':{str(i):int(np.count_nonzero(over==i))for i in range(3)},'same_set_different_order_tokens':int(np.count_nonzero((over==2)&np.any(x!=y,axis=1)))})
out['choice_snapshot_hashes']={f.name:hashlib.sha256(f.read_bytes()).hexdigest()for f in sorted(d.glob('choice-*'))};(a.artifact/'semantic-analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps({k:v for k,v in out.items()if k!='choice_snapshot_hashes'},indent=2))
