#!/usr/bin/env python3
"""Host-only varying-scale oracle repair; NO GPU launch, exact device-section gate."""
import pathlib,json,hashlib,shutil,subprocess,fcntl,os,struct
cache=pathlib.Path.home()/'.cache/ds41-runs';old=cache/'iq2-selector-scale-reuse-compile-v1';out=cache/'iq2-selector-scale-reuse-varying-v2';out.mkdir(exist_ok=False);p=json.loads((old/'plan.json').read_text());sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();assert sha(old/'selector-gu.cu')==p['source_sha256'];assert sha(old/'fixture.inc')==p['fixture_sha256'];h=(old/'fixture.inc').read_text()
a=h.index(' std::vector<uint8_t> qg(');b=h.index('\n Allocation g(',a)
h=h[:a]+''' std::vector<uint8_t> qg(qb*E),qu(qb*E);std::mt19937 rng(495);int role=0;size_t transitions[20]={};size_t min_distinct=20;
 for(auto*p:{&qg,&qu}){for(auto&v:*p)v=uint8_t(rng());for(int e=0;e<E;e++)for(int r=0;r<M;r++){
  uint16_t seen[20]={};size_t distinct=0;
  for(int block=0;block<K/256;block++){
   const float d=.00045f+.000001f*(block+2*(r%13)+3*e+7*role);
   const uint16_t bits=ggml_fp32_to_fp16(d);if((bits&0x7c00)==0x7c00||(bits&0x7fff)==0)throw std::runtime_error("nonfinite/zero base-scale");
   bool found=false;for(size_t j=0;j<distinct;j++)found|=seen[j]==bits;if(!found)seen[distinct++]=bits;
   if(block&&bits==ggml_fp32_to_fp16(.00045f+.000001f*(block-1+2*(r%13)+3*e+7*role)))throw std::runtime_error("unchanged block-scale transition");
   transitions[block]++;size_t offset=(size_t(e)*M+r)*size_t(K/256)*sizeof(block_iq2_xxs)+size_t(block)*sizeof(block_iq2_xxs);std::memcpy(p->data()+offset,&bits,2);
  }
  min_distinct=std::min(min_distinct,distinct);if(distinct!=20)throw std::runtime_error("row does not have20 distinct block scales");
 }role++;}
 if(min_distinct!=20)throw std::runtime_error("scale diversity gate");for(int block=0;block<20;block++){if(transitions[block]!=size_t(2)*E*M)throw std::runtime_error("block transition coverage");printf("SCALE_STATE block%d rows%zu initial_or_changed1 min_distinct20 role_expert_row_block_varying1\\n",block,transitions[block]);}
'''+h[b:];(out/'fixture.inc').write_text(h);shutil.copyfile(old/'selector-codebooks.inc',out/'selector-codebooks.inc');(out/'selector-gu.cu').write_text((old/'selector-gu.cu').read_text().replace(str(old),str(out)))
for f,expected in p['source_plan']['frozen_v2_DSO_pins'].items():assert sha(pathlib.Path(f))==expected;shutil.copyfile(f,out/pathlib.Path(f).name)
cmd=[x.replace(str(old),str(out)) for x in p['compile']];link=[x.replace(str(old),str(out)) for x in p['link']]
with(cache.parent/'ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 with(out/'build.log').open('w') as log:
  subprocess.run(cmd,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300,env=dict(os.environ,MAX_JOBS='32',CMAKE_BUILD_PARALLEL_LEVEL='32'));subprocess.run(link,cwd=out,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
def sections(path):
 b=path.read_bytes();o=struct.unpack_from('<Q',b,40)[0];sz,n,ni=struct.unpack_from('<HHH',b,58);hs=[struct.unpack_from('<IIQQQQIIQQ',b,o+i*sz) for i in range(n)];st=hs[ni];strings=b[st[4]:st[4]+st[5]];return {strings[x[0]:].split(b'\0',1)[0].decode():b[x[4]:x[4]+x[5]] for x in hs if x[1]!=8}
before=sections(old/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out');after=sections(out/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out');proof={}
for sec in ['.text','.note']:assert before[sec]==after[sec];proof[sec]={'equal':True,'sha256':hashlib.sha256(after[sec]).hexdigest(),'bytes':len(after[sec])}
plan={'compile':cmd,'link':link,'source_sha256':sha(out/'selector-gu.cu'),'fixture_sha256':sha(out/'fixture.inc'),'binary_sha256':sha(out/'fixture'),'codebooks_sha256':sha(out/'selector-codebooks.inc'),'DSO_hashes':{str(out/pathlib.Path(f).name):sha(out/pathlib.Path(f).name) for f in p['source_plan']['frozen_v2_DSO_pins']},'device_sections_vs_frozen_v1':proof,'host_repair':'basehalf varies byrole/expert/row/K256block;everyrow20distinct andeachboundary36864changedrowsexpected;alloldoracles/thresholds retained','GPU_executed':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print('HOST repair terminal0 anddevice.text/.note identical; NO GPU',out,flush=True)
