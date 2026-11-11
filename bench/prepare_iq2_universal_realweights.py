#!/usr/bin/env python3
"""Reuse frozen LUT kernels/oracles with bounded actual prepared GGUF payloads."""
import argparse,hashlib,json,pathlib,shutil,subprocess
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--audit',type=pathlib.Path,required=True);ap.add_argument('--output',type=pathlib.Path,required=True);a=ap.parse_args();r=pathlib.Path(__file__).resolve().parents[1];p=a.output.resolve();p.mkdir(exist_ok=False);old=pathlib.Path.home()/'.cache/ds41-runs/iq2-universal-magnitude-host-v1';prior=json.loads((old/'plan.json').read_text());audit=json.loads((a.audit/'analysis.json').read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
for f,h in prior['pins'].items():assert sha(pathlib.Path(f))==h
model=pathlib.Path(audit['model']);stat=model.stat();assert stat.st_size==audit['model_stat']['size']and stat.st_mtime_ns==audit['model_stat']['mtime_ns']
ranges={};expert_bytes=2304*20*66
with model.open('rb')as f:
 for role in ['gate','up']:
  record,=[v for v in audit['records']if v['layer']==8 and v['role']==role];offset=record['tensor_data_offset']+48*expert_bytes;n=8*expert_bytes;f.seek(offset);data=f.read(n);assert len(data)==n
  for i,item in enumerate(record['expert_slices']):assert hashlib.sha256(data[i*expert_bytes:(i+1)*expert_bytes]).hexdigest()==item['sha256']
  ranges[role]={'offset':offset,'bytes':n,'sha256':hashlib.sha256(data).hexdigest()}
for name in ['reference.hsaco','production.hsaco','baseline.hsaco','libggml-hip.so.0','libggml-base.so.0']:shutil.copyfile(old/name,p/name)
s=(old/'fixture.cpp').read_text().replace(str(old),str(p));s='#include <fstream>\n#include <set>\n'+s
start=s.index(' std::vector<uint8_t> qg(');end=s.index('\n Allocation g(',start)
load=''' std::vector<uint8_t>qg(qb*E),qu(qb*E);std::mt19937 rng(495);
 auto read_weights=[&](uint64_t offset,std::vector<uint8_t>&data){std::ifstream f(MODEL_PATH,std::ios::binary);if(!f)throw std::runtime_error("prepared weight source open");f.seekg(offset);f.read(reinterpret_cast<char*>(data.data()),data.size());if(size_t(f.gcount())!=data.size())throw std::runtime_error("prepared weight source shortread");};
 read_weights(GATE_OFFSET,qg);read_weights(UP_OFFSET,qu);
 std::set<uint16_t>scales;for(const auto*data:{&qg,&qu})for(size_t i=0;i<data->size();i+=66){uint16_t bits;memcpy(&bits,data->data()+i,2);if((bits&0x7c00)==0x7c00)throw std::runtime_error("nonfinite prepared scale");scales.insert(bits);}
 printf("REAL_WEIGHTS prepared_GGUF_layer8_experts48to55 gate_bytes%zu up_bytes%zu unique_half_patterns%zu unchanged_IQ2_payload1 not_active_version_claim1\\n",qg.size(),qu.size(),scales.size());
'''.replace('MODEL_PATH',json.dumps(str(model))).replace('GATE_OFFSET',str(ranges['gate']['offset'])+'ull').replace('UP_OFFSET',str(ranges['up']['offset'])+'ull')
s=s[:start]+load+s[end:];(p/'fixture.cpp').write_text(s)
cmd=[v.replace(str(old),str(p))for v in prior['command']]
with(p/'compile.log').open('w')as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=45)
pins={str(f):sha(f)for f in [p/'fixture.cpp',p/'reference.hsaco',p/'production.hsaco',p/'baseline.hsaco',p/'libggml-hip.so.0',p/'libggml-base.so.0']}
plan={'command':cmd,'pins':pins,'source_sha256':sha(p/'fixture.cpp'),'scope':'same frozen GU LUT, exact prepared GGUF IQ2 gate/up layer8 experts48..55; randomBF16activations and fixedroutes; not active adaptive versions/fullmodel','dataset':{'path':str(model),'size':stat.st_size,'mtime_ns':stat.st_mtime_ns,'ranges':ranges},'performance_gate':'same >=1.25x eachq and bothroundspositive, no new kernel variant','retained_spill_exception':json.loads((old/'pre-runtime-exception.json').read_text())};(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');(p/'build-result.json').write_text(json.dumps({'exit':0,'binary_sha256':sha(p/'fixture')},indent=2)+'\n')
runner=(old/'run.py').read_text().replace(str(old),str(p))
# Preserve normal pin checks and additionally rehash only the selected ranges,
# never the366GB source file, before/after each GDB process.
needle='def checkpins():\n';addition='''def datasetpins():
 path=pathlib.Path(plan['dataset']['path']);st=path.stat();assert st.st_size==plan['dataset']['size'] and st.st_mtime_ns==plan['dataset']['mtime_ns']
 with path.open('rb')as f:
  for span in plan['dataset']['ranges'].values():f.seek(span['offset']);assert hashlib.sha256(f.read(span['bytes'])).hexdigest()==span['sha256']
''';assert needle in runner;runner=runner.replace(needle,addition+needle+' datasetpins()\n',1);(p/'run.py').write_text(runner);print(p,flush=True)
