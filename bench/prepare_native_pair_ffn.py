#!/usr/bin/env python3
"""Prepare/build private current-backend FFN control with exact pair decoder."""
import argparse,hashlib,json,pathlib,shlex,shutil,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--decoder',type=pathlib.Path,required=True);ap.add_argument('--output',type=pathlib.Path,required=True);ap.add_argument('--build',action='store_true');a=ap.parse_args();r=pathlib.Path(__file__).resolve().parents[1];build=r/'build/server';p=a.output.resolve();p.mkdir(exist_ok=False);decoder=a.decoder.resolve();sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert json.loads((decoder/'decode-CPU-analysis.json').read_text())['independent_CPU_bitexact'];assert json.loads((decoder/'compile-analysis.json').read_text())['production_baseline_gate_PASS']
source=r/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';s=source.read_text();candidate=(decoder/'candidate.cu').read_text();anchor='template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DH_F16'
x=s.index('__device__ __forceinline__ uint4 mmb_decode_native_fp4_packet(');y=s.index(anchor,x);u=candidate.index('__device__ __forceinline__ uint4 native_pair_canonical_packet(');v=candidate.index(anchor,u)
full=s[:x]+candidate[u:v]+s[y:]+'''\n#if defined(__gfx1151__) || !defined(__HIP_DEVICE_COMPILE__)
extern "C" int ds41_native_pair_init_for_test(){native_pair_cache_init<<<256,256>>>();return int(hipDeviceSynchronize());}
#endif
''';(p/'candidate.cu').write_text(full)
entry=next(x for x in json.loads((build/'compile_commands.json').read_text())if x['file'].endswith('/mmb.cu'));compile=shlex.split(entry['command']);compile[compile.index(entry['file'])]=str(p/'candidate.cu');compile[compile.index('-o')+1]=str(p/'candidate.o');compile+=['-I'+str(source.parent),'--save-temps=obj']
commands=subprocess.check_output(['ninja','-C',str(build),'-t','commands','runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0'],text=True);lines=[x for x in commands.splitlines()if ' -shared 'in x and '-soname,libggml-hip.so.0'in x];line,=lines;tokens=shlex.split(line);assert tokens[:2]==[':','&&']and tokens[-2:]==['&&',':'];link=tokens[2:-2];link=[x for x in link if not x.startswith('-Wl,--dependency-file=')];objects=[(build/x).resolve()for x in link if x.endswith('.o')];mmb,=[x for x in objects if x.name=='mmb.cu.o']
lib=build/'runtime/deps/llama.cpp/ggml/src'
for arm in ['baseline','candidate']:
 d=p/arm;d.mkdir()
 for f in [lib/'libggml.so.0',lib/'libggml-base.so.0',lib/'ggml-hip/libggml-hip.so.0']:shutil.copyfile(f,d/f.name)
base_link=link.copy();base_link[base_link.index('-o')+1]=str(p/'baseline-relinked.so');cand_link=link.copy();cand_link[cand_link.index('-o')+1]=str(p/'candidate/libggml-hip.so.0');mi=next(i for i,x in enumerate(cand_link)if x.endswith('/mmb.cu.o'));cand_link[mi]=str(p/'candidate.o')
old=pathlib.Path.home()/'.cache/ds41-runs/native-packed-bf16-compile-v1/qualification/fixture.cpp';h=old.read_text();needle='    assert(backend);';assert h.count(needle)==1;h=h.replace(needle,needle+'''\n    auto pair_init=reinterpret_cast<int(*)()>(dlsym(RTLD_DEFAULT,"ds41_native_pair_init_for_test"));
    const bool require_pair=std::getenv("DS41_NATIVE_PAIR_REQUIRE_INIT")!=nullptr;
    assert(bool(pair_init)==require_pair);if(pair_init){assert(pair_init()==0);printf("PAIR_TABLE_READY testOnlyOwner262656 fencedBeforeCapture1\\n");}
''');(p/'fixture.cpp').write_text(h)
hosts={}
for rows in [256,682,2048]:
 hosts[str(rows)]=['c++','-O3','-UNDEBUG','-DGGML_USE_HIP','-D__HIP_PLATFORM_AMD__=1','-DDS41_PREFILL_MEMBER_ROWS='+str(rows),'-DDS41_PREFILL_NATIVE_EXPERTS=48','-std=c++20','-I/opt/rocm/include','-I'+str(r/'runtime/deps/llama.cpp/ggml/src'),'-I'+str(r/'runtime/deps/llama.cpp/ggml/include'),str(p/'fixture.cpp'),'-L'+str(p/'baseline'),'-l:libggml.so.0','-l:libggml-base.so.0','-l:libggml-hip.so.0','-L/opt/rocm/lib','-lamdhip64','-ldl','-Wl,-rpath,'+str(p/'baseline')+':/opt/rocm/lib','-o',str(p/('pipeline-'+str(rows)))]
pins={str(f):sha(f)for f in [source,old,p/'candidate.cu',p/'fixture.cpp',decoder/'decode-CPU-analysis.json',lib/'ggml-hip/libggml-hip.so.0',*objects]};plan={'compile':compile,'link_baseline':base_link,'link_candidate':cand_link,'cwd':str(build),'host_commands':hosts,'pins':pins,'decoder':str(decoder),'scope':'private exact native decoder only; current untouched other233 HIP objects; 48authentic native payloads, synthetic compact weights/activations/routes; no production owner or admission change','gates':['Relinked unmodified backend must hash-identically match current production DSO before candidate build.','All four full-TU candidate native bodies must match prefix candidate after proven relocations; all other body changes require isolation review.','Full hidden/final equality against baseline across heavy q128/q341 and mixed rosters, captured replay, immutable checks and independent existing native FP64 spots.','At least1.25x native operator gain and material completeFFN improvement with positive ABBA direction before integration/model run.'],'GPU_execution':False};(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(p,flush=True)
if a.build:
 result=[]
 for name,cmd,cwd,timeout in [('baseline-relink',base_link,build,45),('candidate-compile',compile,p,120),('candidate-link',cand_link,build,45)]+[(f'host-{k}',v,p,45)for k,v in hosts.items()]:
  for f,hsh in pins.items():assert sha(pathlib.Path(f))==hsh,f
  t=time.monotonic()
  with(p/(name+'.log')).open('w')as log:res=subprocess.run(cmd,cwd=cwd,stdout=log,stderr=subprocess.STDOUT,timeout=timeout)
  result.append({'name':name,'returncode':res.returncode,'seconds':time.monotonic()-t});(p/'build-results.json').write_text(json.dumps(result,indent=2)+'\n');assert res.returncode==0,(name,res.returncode)
  if name=='baseline-relink':assert sha(p/'baseline-relinked.so')==sha(p/'baseline/libggml-hip.so.0'),'baseline relink identity failure'
