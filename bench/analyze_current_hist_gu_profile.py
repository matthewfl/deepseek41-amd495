#!/usr/bin/env python3
"""Offline same-dispatch request/work normalization; never labels requests DDR."""
import pathlib,json,csv,collections,math,hashlib
p=pathlib.Path.home()/'.cache/ds41-runs/current-hist-gu-profile-v1';plan=json.loads((p/'plan.json').read_text());result={}
for arm in ['hist','uniform']:
 c=plan['census'][arm]['16-BIG'];r={'census':c,'passes':{}}
 for group in ['GCEA','SQ']:
  path=p/(arm+'-'+group);f=next(path.glob('*counter_collection.csv'));rows=list(csv.DictReader(f.open()));assert len({x['Dispatch_Id']for x in rows})==1
  dt=(int(rows[0]['End_Timestamp'])-int(rows[0]['Start_Timestamp']))/1e9;v={x['Counter_Name']:float(x['Counter_Value'])for x in rows}
  doc=json.loads((path/'profile_results.json').read_text())['rocprofiler-sdk-tool'];assert len(doc)==1;d=doc[0];cb=d['callback_records']['counter_collection'];assert len(cb)==1
  names={x['id']['handle']:x['name']for x in d['counters']};sums=collections.Counter();instances=collections.Counter()
  for x in cb[0]['records']:
   name=names[x['counter_id']['handle']];sums[name]+=x['value'];instances[name]+=1
  assert dict(sums)==v
  assert cb[0]['dispatch_data']['dispatch_info']['dispatch_id']==int(rows[0]['Dispatch_Id'])
  r['passes'][group]={'seconds':dt,'raw':v,'callback_count':1,'raw_records':len(cb[0]['records']),'records_per_metric':dict(instances),'selected':json.loads((p/(arm+'-'+group+'-selection.json')).read_text()),'csv_sha256':hashlib.sha256(f.read_bytes()).hexdigest(),'json_sha256':hashlib.sha256((path/'profile_results.json').read_bytes()).hexdigest()}
  if group=='GCEA':
   read=v['GCEA_RDRAM_SIZE_REQ_sum']*32;write=v['GCEA_WDRAM_SIZE_REQ_sum']*32
   r['GCEA']={'read_bytes':read,'write_bytes':write,'read_GBps':read/dt/1e9,'write_GBps':write/dt/1e9,'useful_TFps':c['GU_useful_FLOPs']/dt/1e12,'issued_TFps':c['GU_issued_FLOPs']/dt/1e12,'read_bytes_per_issued_WMMA':read/c['GU_WMMA'],'read_bytes_per_useful_route':read/c['useful_rows']}
  else:r['SQ_per_issued_WMMA']={k:value/c['GU_WMMA']for k,value in v.items()}
 tiles=c['descriptors'];q=c['useful_rows'];r['logical']={'encoded_codes_unique_per_Ntile':5898240*tiles,'base_scales_unique_per_Ntile':184320*tiles,'B_input_repeated_Mtiles':184320*q,'hidden_output':4608*q,'raw_code_lane_references':23592960*tiles,'cached_scale_lane_references':1474560*tiles,'selector_sign_lane_references':94371840*tiles,'selector_sign_owner':6144,'scope':'source representation and lane references; categories overlap by design, not additive to measuredrequests. NoDDRclaim.'}
 logical_read=6082560*tiles+184320*q;r['GCEA']['read_over_encoded_plus_repeated_input']=r['GCEA']['read_bytes']/logical_read;r['GCEA']['write_over_hidden_payload']=r['GCEA']['write_bytes']/(4608*q)
 result[arm]=r
out={'scope':'one current production selector BIG GU on historicalq/formats with fabricated sixunique/tokenmembership and syntheticfiniteinput/compactpayload; equalperformatroute totals but unequalBIGwork. Requests are calibrated32Bdomain, not independentlyphysicalDDR. SQ is rawwork notmatrixbusy; crosspassdurations kept separate.','arms':result,'comparisons':{'read_per_issued_WMMA_hist_over_uniform':result['hist']['GCEA']['read_bytes_per_issued_WMMA']/result['uniform']['GCEA']['read_bytes_per_issued_WMMA'],'VALU_per_issued_WMMA_hist_over_uniform':result['hist']['SQ_per_issued_WMMA']['SQ_INSTS_VALU']/result['uniform']['SQ_per_issued_WMMA']['SQ_INSTS_VALU']}}
(p/'analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['comparisons'],indent=2))
