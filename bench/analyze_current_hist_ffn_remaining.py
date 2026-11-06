#!/usr/bin/env python3
import pathlib,json,csv,collections,hashlib
p=pathlib.Path.home()/'.cache/ds41-runs/current-hist-ffn-remaining-v1';plan=json.loads((p/'plan.json').read_text());out={}
for name,t in plan['targets'].items():
 f=next((p/name).glob('*counter_collection.csv'));rows=list(csv.DictReader(f.open()));assert len({x['Dispatch_Id']for x in rows})==1
 v={x['Counter_Name']:float(x['Counter_Value'])for x in rows};assert set(v)=={'GCEA_RDRAM_SIZE_REQ_sum','GCEA_WDRAM_SIZE_REQ_sum'}
 doc=json.loads((p/name/'profile_results.json').read_text())['rocprofiler-sdk-tool'];assert len(doc)==1;d=doc[0];cb=d['callback_records']['counter_collection'];assert len(cb)==1;assert cb[0]['dispatch_data']['dispatch_info']['dispatch_id']==int(rows[0]['Dispatch_Id'])
 names={x['id']['handle']:x['name']for x in d['counters']};summed=collections.Counter()
 for r in cb[0]['records']:summed[names[r['counter_id']['handle']]]+=r['value']
 assert dict(summed)==v;assert len(cb[0]['records'])==2
 dt=(int(rows[0]['End_Timestamp'])-int(rows[0]['Start_Timestamp']))/1e9;read=v['GCEA_RDRAM_SIZE_REQ_sum']*32;write=v['GCEA_WDRAM_SIZE_REQ_sum']*32
 stage=name.split('-')[1];payload={'compactDOWN':3870720,'nativeGU':12533760,'nativeDOWN':6266880}[stage]*t['descriptors'];inp=(184320 if stage=='compactDOWN' else 368640)*t['useful_rows'];output=(4608 if stage=='nativeGU' else 20480)*t['useful_rows']
 out[name]={'target':t,'seconds':dt,'raw_counts':v,'read_bytes':read,'write_bytes':write,'read_GBps':read/dt/1e9,'write_GBps':write/dt/1e9,'useful_TFps':t['useful_FLOPs']/dt/1e12,'issued_TFps':t['issued_FLOPs']/dt/1e12,'read_B_per_issued_WMMA':read/t['issued_WMMA'],'logical_encoded_per_Ntile':payload,'logical_repeated_input':inp,'logical_output':output,'request_read_over_encoded_plus_repeated_input':read/(payload+inp),'request_write_over_output':write/output,'callback_count':1,'raw_records':2,'selected':json.loads((p/(name+'-selection.json')).read_text()),'counter_csv_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'counter_json_sha256':hashlib.sha256((p/name/'profile_results.json').read_bytes()).hexdigest()}
summary={'scope':'six separate GCEA-only captures, currentd42/c382 actualproductionkernels on historicalcounts/formats with reconstructedIDs and finite syntheticinputs/compactweights; same-dispatchrates only; no physicalDDR/busy/globalidle/serverTPS claim','stages':out};(p/'analysis.json').write_text(json.dumps(summary,indent=2)+'\n')
for name,r in out.items():print(name,'ms',round(r['seconds']*1e3,6),'readGB',round(r['read_bytes']/1e9,6),'writeGB',round(r['write_bytes']/1e9,6),'usefulTF',round(r['useful_TFps'],4),'issuedTF',round(r['issued_TFps'],4),'readGBps',round(r['read_GBps'],4),'writeGBps',round(r['write_GBps'],4))
