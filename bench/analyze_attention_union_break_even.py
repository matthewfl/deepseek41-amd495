#!/usr/bin/env python3
"""CPU-only finalized selection payload analysis; no model or GPU initialization."""
import argparse,array,hashlib,json,math,pathlib,statistics
p=argparse.ArgumentParser();p.add_argument('directory',type=pathlib.Path);p.add_argument('--frontier',type=int,default=65536);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
out={'scope':'partial64K capture only; adjacent sliding groups within each512query window; raw and compressed identities separate; packing excluded','base_issued_TF_s':7.5970264511175065,'files':[]}
for m in sorted(a.directory.glob(f'*-frontier-{a.frontier}.json')):
 d=json.loads(m.read_text());b=m.with_suffix('.i32').read_bytes();assert len(b)==d['output_bytes']==d['query_rows']*512*4 and d['selected_columns']==512
 v=array.array('i');v.frombytes(b);assert v.itemsize==4
 rows=[set(v[i*512:(i+1)*512]) for i in range(d['query_rows'])];assert all(len(x)==512 and min(x)>=0 for x in rows)
 x={'metadata':d,'path':str(m),'metadata_sha256':hashlib.sha256(m.read_bytes()).hexdigest(),'payload_sha256':hashlib.sha256(b).hexdigest(),'groups':{}}
 for g in [2,4]:
  uc=[len(set.union(*rows[i:i+g])) for i in range(len(rows)-g+1)];u=[z+128+g-1 for z in uc];pad=[math.ceil(z/64)*64 for z in u];amp=[z/640 for z in pad];reuse=[g*640/z for z in u]
  def stats(z):return {'mean':statistics.mean(z),'min':min(z),'max':max(z),'p95':sorted(z)[math.ceil(.95*len(z))-1]}
  x['groups'][str(g)]={'samples':len(u),'compressed_union':stats(uc),'raw_union':128+g-1,'total_union':stats(u),'rounded64_union':stats(pad),'dot_amplification':stats(amp),'ideal_KV_row_fetch_reuse':stats(reuse),'break_even_TF_s_excluding_adapter':stats([z*out['base_issued_TF_s'] for z in amp]),'halve_QKPV_TF_s_excluding_adapter':stats([2*z*out['base_issued_TF_s'] for z in amp]),'optimistic_halve_attention_TF_s_excluding_adapter':stats([2.571122*z*out['base_issued_TF_s'] for z in amp])}
 out['files'].append(x)
assert len(out['files'])==12
out['summary']={}
for g in ['2','4']:
 out['summary'][g]={k:{'file_mean_min':min(x['groups'][g][k]['mean'] for x in out['files']),'file_mean_max':max(x['groups'][g][k]['mean'] for x in out['files']),'mean_of_12_file_means':statistics.mean(x['groups'][g][k]['mean'] for x in out['files'])} for k in ['compressed_union','total_union','rounded64_union','dot_amplification','ideal_KV_row_fetch_reuse','halve_QKPV_TF_s_excluding_adapter','optimistic_halve_attention_TF_s_excluding_adapter']}
a.output.write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out['summary'],indent=2))
