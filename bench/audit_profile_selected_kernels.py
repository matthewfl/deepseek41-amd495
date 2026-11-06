#!/usr/bin/env python3
"""Finalized-profile selected dispatch census; no physical memory-traffic inference."""
import argparse,collections,csv,json,pathlib
p=argparse.ArgumentParser();p.add_argument('artifact',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
for n in ['launcher-result.json','control-result.json']:assert json.loads((a.artifact/n).read_text())['returncode']==0
window=json.loads((a.artifact/'analysis.json').read_text());counts={};pairs=collections.Counter()
path=next((a.artifact/'sdk').glob('*kernel_trace.csv'))
for r in csv.DictReader(path.open()):
 s=max(window['begin_ns'],int(r['Start_Timestamp']));e=min(window['end_ns'],int(r['End_Timestamp']))
 if s>=e:continue
 name=r['Kernel_Name']
 if not any(x in name for x in ['m32_prefill_kernel','ds41_bulk_native_','convert_unary<float, __hip_bfloat16>','ds4_prefill_two_pass::','ds41_prefill_fused64::']):continue
 v=counts.setdefault(name,{'count':0,'duration_ns':0,'grids':collections.Counter()});v['count']+=1;v['duration_ns']+=e-s
 grid=tuple(int(r['Grid_Size_'+k])//int(r['Workgroup_Size_'+k]) for k in 'XYZ')
 assert all(int(r['Grid_Size_'+k])%int(r['Workgroup_Size_'+k])==0 for k in 'XYZ')
 v['grids'][str(grid)]+=1
 if 'm32_prefill_kernel' in name:
  # Exact launched128-key x32-token rectangles; not valid causal-pair count.
  pairs['cached' if '<true, true, false>' in name else 'uncached']+=grid[0]*128*grid[1]*32*grid[2]
for v in counts.values():v['grids']=dict(v['grids'])
result={'scope':'HTTP-clipped complete selected kernel census; repeated rectangle loads are source proxies, not DDR.',
 'artifact':str(a.artifact),'kernel_csv_stat':{'path':str(path),'bytes':path.stat().st_size,'mtime_ns':path.stat().st_mtime_ns},
 'snapshot':json.loads((a.artifact/'snapshot-receipt.json').read_text()),'kernels':counts,'m32_launched_rectangle_pairs':dict(pairs),
 'm32_F32_source_proxy_bytes':pairs['cached']*140+pairs['uncached']*388,
 'm32_source_proxy_formula':'cached:8Bkey+128Bquery+4Bscore; uncached:256Bkey+128Bquery+4Bscore per launched rectangle pair. Excludes1Bweights, fragment replication, masks, other scorer variants.',
 'limitations':['Native kernel symbol is unchanged: actual packet branch identity requires source/build snapshot and prior ISA/backend qualification, not this name alone.',
 'No HIP APIs were traced: NC kernel presence plus integrated source identifies path but cannot directly count absent hipMemcpy2DAsync API calls.',
 'Grid rectangles can include invalid tail/causal entries; no useful FLOP or physical request inference from launched pairs.']}
a.output.write_text(json.dumps(result,indent=2)+'\n');print(a.output)
