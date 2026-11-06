#!/usr/bin/env python3
import csv,json,pathlib,hashlib,sys
p=pathlib.Path(sys.argv[1]);out={}
for arm in ['native','mapped']:
 d=p/arm
 def rows(kind):
  f=d/f'{arm}_{kind}_trace.csv';return list(csv.DictReader(open(f)))if f.exists()else []
 marker=rows('marker_api')[0];s,e=int(marker['Start_Timestamp']),int(marker['End_Timestamp'])
 def selected(kind):return [r for r in rows(kind)if s<=int(r['Start_Timestamp'])<e]
 api=[r for r in selected('hip_api')if r['Function']=='hipMemcpyAsync'];assert len(api)==6
 kernels=selected('kernel');copy=[r for r in kernels if 'copyBuffer' in r['Kernel_Name']]
 out[arm]={'marker_ms':(e-s)/1e6,'copy_api_ms':[(int(r['End_Timestamp'])-int(r['Start_Timestamp']))/1e6 for r in api],'copy_api_sum_ms':sum(int(r['End_Timestamp'])-int(r['Start_Timestamp'])for r in api)/1e6,'copy_kernel_count':len(copy),'copy_kernel_sum_ms':sum(int(r['End_Timestamp'])-int(r['Start_Timestamp'])for r in copy)/1e6,'kernel_count':len(kernels),'memory_copy_records':len(selected('memory_copy')),'expected_bytes_source_contract':[41943040,41943040,83886080,41943040,125829120,41943040]}
out['hashes']={str(f.relative_to(p)):hashlib.sha256(f.read_bytes()).hexdigest()for f in p.rglob('*')if f.is_file()and f.name!='summary.json'}
print(json.dumps(out,indent=2))
