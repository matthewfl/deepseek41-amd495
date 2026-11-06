#!/usr/bin/env python3
import pathlib,yaml,json,hashlib
p=pathlib.Path('/home/llm-server/.cache/ds41-sdk-attach-7.14/share/rocprofiler-sdk/config.yaml');text=p.read_text();c=yaml.safe_load(text)['rocprofiler-sdk']['counters'];names=['SQ_WAVES','SQ_INSTS_VALU','SQ_INSTS_SALU','SQ_INSTS_LDS','SQ_INSTS_ALL','SQ_INSTS_DUAL_VALU_WAVE32','SQ_INST_CYCLES_VALU','SQ_CYCLES','SQ_WAVE_CYCLES','SQ_BUSY_CYCLES','SQ_WAIT_ANY','SQ_WAIT_INST_ANY','SQ_WAIT_INST_LDS','SQ_WAIT_CNT_ANY','SQ_WAIT_BARRIER','SQ_WAIT_IFETCH','SQC_LDS_BANK_CONFLICT','SQC_LDS_IDX_ACTIVE','MeanOccupancyPerCU','MeanOccupancyPerActiveCU','OccupancyPercent','VALUUtilization','VALUBusy','SALUBusy','SQ_INST_CYCLES_SALU','SQ_INSTS_WMMA','SQ_INST_CYCLES_WMMA','SQ_WMMA_ACTIVE'];out={}
for n in names:
 x=next((x for x in c if x['name']==n),None)
 out[n]={'present':x is not None,'literal_gfx1151_supported':bool(x and any('gfx1151'in d.get('architectures',[])for d in x.get('definitions',[]))),'description':x.get('description')if x else None,'definitions':x.get('definitions')if x else [],'line':text[:text.find('- name: '+n+'\n')].count('\n')+1 if x else None}
r={'installed_config':str(p),'sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'availability_scope':'offline advertised gfx1151 definitions, not a newly tested hardware pass','metrics':out,'no_eligible_ready_metric_found':not any(any(w in x['name'].upper()for w in ['ELIGIBLE','WAVE_READY'])and any('gfx1151'in d.get('architectures',[])for d in x.get('definitions',[]))for x in c)}
(pathlib.Path(__file__).parent/'definitions.json').write_text(json.dumps(r,indent=2)+'\n')
