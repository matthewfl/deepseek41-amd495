#!/usr/bin/env python3
import pathlib,json,hashlib,heapq,shutil,re
root=pathlib.Path('/home/llm-server/ds41-hc-fusion');p=pathlib.Path.home()/'.cache/ds41-runs/current-hist-gu-profile-v1';p.mkdir(exist_ok=True)
hist=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-reuse-diagnostic-v1/route-histograms/band126976-layer0.json');h=json.loads(hist.read_text());assert h['tokens']==8192 and h['routes']==6 and h['threshold']==65
q=h['expert_counts'];fmt=h['formats'];assert len(q)==len(fmt)==384 and sum(q)==49152
uniform=[0]*384
for f in [4,16]:
 ids=[i for i,x in enumerate(fmt)if x==f];total=sum(q[i]for i in ids)
 for j,i in enumerate(ids):uniform[i]=total//len(ids)+(j<total%len(ids))
def assign(counts):
 heap=[(-n,i)for i,n in enumerate(counts)if n];heapq.heapify(heap);out=[]
 for t in range(8192):
  batch=[heapq.heappop(heap)for _ in range(6)];assert len({i for _,i in batch})==6
  for n,i in batch:
   out.append(i)
   if n+1:heapq.heappush(heap,(n+1,i))
 assert not heap
 assert [out.count(i)for i in range(384)]==counts
 return out
def census(counts):
 out={}
 for f in [4,16]:
  for big in [True,False]:
   rows=[n for n,form in zip(counts,fmt)if form==f and n>0 and (n>=65)==big];pad=sum(16*((n+15)//16)for n in rows);tiles=sum((n+(128 if big else 64)-1)//(128 if big else 64)for n in rows)
   out[f'{f}-'+('BIG'if big else'SMALL')]={'experts':len(rows),'useful_rows':sum(rows),'issued16_rows':pad,'descriptors':tiles,'GU_useful_FLOPs':4*5120*2304*sum(rows),'GU_issued_FLOPs':4*5120*2304*pad,'GU_WMMA':4*5120*2304*pad//8192}
 return out
assignments=[assign(q),assign(uniform)];native=[i for i,x in enumerate(fmt)if x==4];assert len(native)==8
source=pathlib.Path.home()/'.cache/ds41-runs/native-packed-bf16-compile-v1/qualification/fixture.cpp';s=source.read_text();s=s.replace('#define DS41_PREFILL_MEMBER_ROWS 512','#define DS41_PREFILL_MEMBER_ROWS 2048')
# Keep all owners and unchanged graph; only replay diagnostic metadata on host.
arrays='static const int native_ids[8]={'+','.join(map(str,native))+'};\nstatic const int replay_ids[2][49152]={\n'+',\n'.join('{'+','.join(map(str,a))+'}'for a in assignments)+'};\n'
s=s.replace('int main(int argc, char **argv) {',arrays+'int main(int argc, char **argv) {\n    const int replay_mode=std::getenv("DS41_HIST_UNIFORM")?1:0;\n    printf("CONTROL replay_mode=%d source_global_counts_only=1 tokens=8192\\n",replay_mode);')
s=s.replace('for (int expert=0;expert<Native;++expert) {','for (int ni=0;ni<Native;++ni) { const int expert=native_ids[ni];')
s=s.replace('std::to_string(expert)+"-"+std::to_string(slot)','std::to_string(ni)+"-"+std::to_string(slot)')
s=s.replace('expert<Native?','fmt[expert]==4?')
s=s.replace('int native_routes=0;for(int expert=0;expert<Native;++expert)native_routes+=counts[expert];','int native_routes=0;for(int expert=0;expert<E;++expert)if(fmt[expert]==4)native_routes+=counts[expert];')
s=s.replace('    assert(backend);','    assert(backend);\n    if(const char *path=std::getenv("DS41_NATIVE_MAPS")){std::ifstream maps("/proc/self/maps");std::ofstream output(path);output<<maps.rdbuf();assert(output);}')
s=s.replace('for (int scenario = 0; scenario < 3; ++scenario)', 'for (int scenario = 0; scenario < 1; ++scenario)')
a=s.index('                    if(std::getenv("DS41_NATIVE_HEAVY"))');b=s.index('                    selected[i] = e;',a);s=s[:a]+'                    e=replay_ids[replay_mode][s*T*R+i];\n'+s[b:]
s=re.sub(r'scenario == 0\s+\? "uniform"\s+: scenario == 1 \? "common_hot_skew"\s+: "disjoint_stream96"','"histogram_or_equal_total"',s)
# Independent host count oracle before metadata upload/compute.
anchor='        printf("ROUTING scenario=%d native_routes=%d total_routes=%d\\n",scenario,native_routes,N*R);';assert anchor in s
expected='static const int expected_q[2][384]={'+','.join('{'+','.join(map(str,a))+'}'for a in [q,uniform])+'};'
s=s.replace(anchor,expected+'\n        for(int expert=0;expert<E;++expert)assert(counts[expert]==expected_q[replay_mode][expert]);\n'+anchor)
f=p/'fixture.cpp';f.write_text(s)
frozen=pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-hip-profile-v4/runtime');lib=p/'runtime';lib.mkdir(exist_ok=True)
for x in frozen.glob('*.so*'):
 if x.is_file():shutil.copy2(x,lib/x.name)
old=json.loads((pathlib.Path.home()/'.cache/ds41-runs/native-packed-bf16-compile-v1/qualification/plan.json').read_text());cmd=old['host_commands']['2048'][:];cmd=[str(f)if x.endswith('/qualification/fixture.cpp')else x.replace('-DDS41_PREFILL_NATIVE_EXPERTS=48','-DDS41_PREFILL_NATIVE_EXPERTS=8')for x in cmd];cmd[cmd.index('-o')+1]=str(p/'pipeline')
provider=pathlib.Path.home()/'.cache/ds41-runs/prefill-gu-counters/provider';sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14';baseenv=json.loads(pathlib.Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-selector-hip-profile-v4/baseline-environment.json').read_text())
env={k:v for k,v in baseenv.items()if k.startswith(('GGML_','LUCE_'))};env.update({'LD_LIBRARY_PATH':str(lib)+':/opt/rocm/lib:'+str(provider)+':'+str(sdk/'lib'),'DS41_FFN_NATIVE_DIR':str(pathlib.Path.home()/'.cache/ds41-runs/prefill-native-big-payloads'),'DS41_FFN_EVENT_REPEATS':'3'})
regex='mmb_iq2_selector_routed_glu_kernel<128, 128, 32, 64, 48, true>'
groups={'GCEA':['GCEA_RDRAM_SIZE_REQ_sum','GCEA_WDRAM_SIZE_REQ_sum'],'SQ':['SQ_INSTS_VALU','SQ_INSTS_LDS','SQ_INSTS_FLAT','SQ_INSTS_TEX_LOAD']}
profiles={}
for arm in ['hist','uniform']:
 for name,metrics in groups.items():
  profiles[arm+'-'+name]=['python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--pmc',*metrics,'--kernel-include-regex',regex,'--kernel-iteration-range','5','--kernel-trace','--marker-trace','true','--selected-regions','true','--selected-regions-ref-count','true','--disable-signal-handlers','true','--output-format','csv','json','--output-directory',str(p/(arm+'-'+name)),'--output-file','profile','--',str(p/'pipeline'),'--run','--profile']
pins={str(x):hashlib.sha256(x.read_bytes()).hexdigest()for x in [hist,f,*lib.glob('*.so*')]if x.is_file()}
plan={'compile':cmd,'environment':env,'pins':pins,'profiles':profiles,'histogram':str(hist),'census':{'hist':census(q),'uniform':census(uniform)},'q':{'hist':q,'uniform':uniform},'formats':fmt,'selection':'fifth exact BIG GU within selectedregions expected first packed profile; must verify fullkerneltrace+ROCTX+grid/function, notassume','scope':'historical globalq+formats; fabricated deterministic sixunique/token IDs, synthetic finite inputs/compactweights, authentic8 nativepayloads mapped to leased IDs; notcaptured per-token routes/versions','measurement':'two separate groups ×two arms; no crosspass duration substitution, no utilization/physicalDDR; SQ rawworkcounts includeWMMA, not puredecoder counts','status':'PREPARED; noGPU'};(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(p)
