from pathlib import Path
import os,json,subprocess,shutil,re,hashlib
out=Path(__file__).parent;main=Path('/home/llm-server/ds41-adaptive-runtime');private=Path('/home/llm-server/ds41-compact-vmm-allocator');build=main/'build/server';g=main/'runtime/deps/llama.cpp/ggml';lib=out/'lib';(lib/'ggml-hip').mkdir(parents=True,exist_ok=True)
def run(cmd,log,**kw):
 with (out/log).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180,**kw)
for srcdir,dst in [(build/'runtime/deps/llama.cpp/ggml/src',lib),(build/'runtime/deps/llama.cpp/ggml/src/ggml-hip',lib/'ggml-hip')]:
 for p in srcdir.glob('libggml*.so*'):
  q=dst/p.name
  if q.exists() or q.is_symlink():q.unlink()
  if p.is_symlink():q.symlink_to(p.readlink())
  else:shutil.copy2(p,q)
results={}
for native in [0,48]:
 binary=out/('benchmark-'+str(native));cmd=['/opt/rocm/bin/hipcc','-O3','-UNDEBUG','-DGGML_USE_HIP','-DDS41_FFN_ALLOCATOR_PROBE','-DDS41_PREFILL_MEMBER_ROWS=1024','-DDS41_PREFILL_NATIVE_EXPERTS='+str(native),'--offload-arch=gfx1151','-std=c++20','-I'+str(g/'include'),'-I'+str(g/'src'),str(private/'bench/prefill_ffn_four_chunks.cpp'),'-L'+str(lib),'-L'+str(lib/'ggml-hip'),'-Wl,-rpath,'+str(lib),'-Wl,-rpath,'+str(lib/'ggml-hip'),'-lggml','-lggml-base','-lggml-hip','-o',str(binary)]
 (out/('compile-'+str(native)+'.json')).write_text(json.dumps(cmd,indent=2));run(cmd,'compile-'+str(native)+'.log')
 for allocator in ['malloc','vmm']:
  label=str(native)+'-'+allocator;env=os.environ.copy();env['LD_LIBRARY_PATH']=str(lib)+':'+str(lib/'ggml-hip')+':/opt/rocm/lib';env['DS41_FFN_NATIVE_DIR']='/home/llm-server/.cache/ds41-runs/prefill-native-big-payloads';env['DS41_FFN_EVENT_REPEATS']='5';env['DS41_FFN_WEIGHT_ALLOCATOR']=allocator;env['DS41_FFN_OUTPUT_DUMP']=str(out/(label+'.bin'))
  run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(binary),'--run'],label+'-gdb.log',env=env)
  text=(out/(label+'-gdb.log')).read_text();assert 'exited normally' in text;rows=[dict(re.findall(r'(\w+)=([^ ]+)',l)) for l in text.splitlines() if l.startswith('RESULT ')];assert len(rows)==3 and all(r['bitexact']=='1' and float(r['replay_NMSE'])==0 for r in rows);results[label]=rows;print(label,rows,flush=True)
 x=out/(str(native)+'-malloc.bin');y=out/(str(native)+'-vmm.bin');assert x.stat().st_size==3*4096*5120*4==y.stat().st_size
 with x.open('rb') as a,y.open('rb') as b:
  while True:
   p=a.read(8<<20);q=b.read(8<<20);assert p==q,'crossallocator byte mismatch'
   if not p:break
 print('FULL_CROSSALLOCATOR_BITEXACT native='+str(native),flush=True)
results['status']='4096allcompact+mixed actualproductionVMM vsMalloc complete';(out/'results.json').write_text(json.dumps(results,indent=2))
