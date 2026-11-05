#!/usr/bin/env python3
"""Prepare finalized disjoint-pair histograms and commands only; never builds/runs."""
import argparse,array,collections,hashlib,json,pathlib,shlex
p=argparse.ArgumentParser();p.add_argument('selections',type=pathlib.Path);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();a.output.mkdir(parents=True,exist_ok=False);root=pathlib.Path(__file__).resolve().parents[1];lines=[];receipts=[]
for m in sorted(a.selections.glob('*-frontier-65536.json')):
 d=json.loads(m.read_text());b=m.with_suffix('.i32').read_bytes();assert len(b)==1048576==d['output_bytes'];v=array.array('i');v.frombytes(b);rows=[set(v[i*512:(i+1)*512]) for i in range(512)];assert all(len(r)==512 and min(r)>=0 for r in rows)
 hist=collections.Counter(((len(rows[i]|rows[i+1])+129+63)//64)*64 for i in range(0,512,2));label=m.stem
 for u,n in sorted(hist.items()):lines.append(f'{label} {u} {n}')
 planned=sum(n*(128*512*2+u*512*2+128*u*2+128*u*4+128*512*4) for u,n in hist.items())+(32<<20);assert planned<2<<30
 receipts.append({'metadata':str(m),'metadata_sha256':hashlib.sha256(m.read_bytes()).hexdigest(),'payload_sha256':hashlib.sha256(b).hexdigest(),'histogram':hist,'pairs':sum(hist.values()),'planned_case_owner_bytes':planned})
assert len(receipts)==12
hist=a.output/'histogram.tsv';hist.write_text('\n'.join(lines)+'\n');src=root/'bench/attention_union_lt_bound.cpp';binary=a.output/'bound'
compile=['/opt/rocm/bin/hipcc','-O2','-std=c++17','--offload-arch=gfx1151',str(src),'-L/opt/rocm/lib','-lhipblaslt','-lamdhip64','-Wl,-rpath,/opt/rocm/lib','-o',str(binary)]
plan={'status':'prepared_only_no_build_or_GPU','precision':'F16AB,F32CD,F32acc; probabilities random resident notsoftmaxoutput','heuristics':'up to8supported/2warm3eventsfastest perbucketop;32MiBworkspace shared sequentially;notALLtuning','scope':'12 actual512query capturehistograms independently;256fixeddisjointpairs/window;randomresidentvalues;no1024pairfiction;noadapter','source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'histogram_sha256':hashlib.sha256(hist.read_bytes()).hexdigest(),'cases':receipts,'compile':compile,'gdb':['gdb','--batch','--return-child-result','-ex','set auto-solib-add off','-ex','run','--args',str(binary),str(hist)]};(a.output/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(a.output/'plan.json')
