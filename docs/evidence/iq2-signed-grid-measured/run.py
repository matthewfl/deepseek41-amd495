from pathlib import Path
import os,json,subprocess,shutil,hashlib,re
out=Path(__file__).parent;main=Path('/home/llm-server/ds41-adaptive-runtime');private=Path('/home/llm-server/ds41-iq2-signed-grid');build=main/'build/server';g=main/'runtime/deps/llama.cpp/ggml'
p=json.loads((out/'build-plan.json').read_text())
def run(cmd,log,**kw):
 with (out/log).open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=240,**kw)
for label in ['baseline','variant']:
 lib=out/label/'lib';(lib/'ggml-hip').mkdir(parents=True,exist_ok=True)
 for srcdir,dst in [(build/'runtime/deps/llama.cpp/ggml/src',lib),(build/'runtime/deps/llama.cpp/ggml/src/ggml-hip',lib/'ggml-hip')]:
  for src in srcdir.glob('libggml*.so*'):
   dest=dst/src.name
   if dest.exists() or dest.is_symlink():dest.unlink()
   if src.is_symlink():dest.symlink_to(src.readlink())
   else:shutil.copy2(src,dest)
run(p['compile'],'compile.log',cwd=p['cwd']);run(p['link'],'link.log',cwd=p['cwd'])
subprocess.run(['objcopy','--dump-section','.hip_fatbin='+str(out/'fatbin'),str(out/'mmb-signed-grid.o')],check=True)
subprocess.run(['/opt/rocm/lib/llvm/bin/clang-offload-bundler','-unbundle','-type=o','-targets=hipv4-amdgcn-amd-amdhsa--gfx1151','-input='+str(out/'fatbin'),'-output='+str(out/'gfx1151.hsaco')],check=True)
run(['/opt/rocm/lib/llvm/bin/llvm-readobj','--notes',str(out/'gfx1151.hsaco')],'metadata.txt')
text=(out/'metadata.txt').read_text();blocks=text.split('  - .args:');active=next(b for b in blocks if '.name:           _ZN12_GLOBAL__N_121mmb_routed_glu_kernelILi128ELi128ELi32ELi64ELi48ELb1E' in b)
res={k:int(re.search(r'\.'+k+r':\s*(\d+)',active).group(1)) for k in ['vgpr_count','group_segment_fixed_size','private_segment_fixed_size','vgpr_spill_count']};print('ACTIVE_RESOURCE',res,flush=True);assert res['group_segment_fixed_size']==55296 and res['vgpr_count']<=256
symbol=re.search(r'\.name:\s*(\S+)',active).group(1);run(['/opt/rocm/lib/llvm/bin/llvm-objdump','-d','--mcpu=gfx1151','--disassemble-symbols='+symbol,str(out/'gfx1151.hsaco')],'active-isa.txt')
# Exhaustive standalone decoder proof before any pipeline timings.
check_compile=['/opt/rocm/bin/hipcc','-O3','-UNDEBUG','-DGGML_USE_HIP','--offload-arch=gfx1151','-std=c++20','-I'+str(g/'include'),'-I'+str(g/'src'),'-I'+str(private/'runtime/deps/llama.cpp/ggml/src/ggml-cuda'),str(private/'bench/check_iq2_signed_grid.hip'),'-o',str(out/'check-decoder')]
run(check_compile,'decoder-compile.log')
run(['gdb','--return-child-result','-q','-batch','-ex','run','--args',str(out/'check-decoder')],'decoder-gdb.log')
assert 'bitwise_failures=0' in (out/'decoder-gdb.log').read_text()
print('EXHAUSTIVE_DECODE_PASS',flush=True)
compile=['/opt/rocm/bin/hipcc' ,'-O3','-UNDEBUG','-DGGML_USE_HIP','-DDS41_PREFILL_MEMBER_ROWS=2048','-DDS41_PREFILL_NATIVE_EXPERTS=48','--offload-arch=gfx1151','-std=c++20','-I'+str(g/'include'),'-I'+str(g/'src'),str(private/'bench/prefill_ffn_four_chunks.cpp'),'-L'+str(out/'baseline/lib'),'-L'+str(out/'baseline/lib/ggml-hip'),'-Wl,-rpath,'+str(out/'baseline/lib'),'-Wl,-rpath,'+str(out/'baseline/lib/ggml-hip'),'-lggml','-lggml-base','-lggml-hip','-o',str(out/'benchmark')]
run(compile,'fixture-compile.log');results={}
for label in ['baseline','variant']:
 env=os.environ.copy();env['LD_LIBRARY_PATH']=str(out/label/'lib')+':'+str(out/label/'lib/ggml-hip')+':/opt/rocm/lib';env['DS41_FFN_NATIVE_DIR']='/home/llm-server/.cache/ds41-runs/prefill-native-big-payloads';env['DS41_FFN_EVENT_REPEATS']='5';env['DS41_FFN_OUTPUT_DUMP']=str(out/(label+'-output.bin'))
 run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(out/'benchmark'),'--run'],label+'-gdb.log',env=env)
 t=(out/(label+'-gdb.log')).read_text();assert 'exited normally' in t;rows=[dict(re.findall(r'(\w+)=([^ ]+)',l)) for l in t.splitlines() if l.startswith('RESULT ')];assert len(rows)==3 and all(x['bitexact']=='1' for x in rows);results[label]=rows
 print(label,rows,flush=True)
a=out/'baseline-output.bin';b=out/'variant-output.bin';assert a.stat().st_size==3*8192*5120*4==b.stat().st_size
with a.open('rb') as x,b.open('rb') as y:
 while True:
  q=x.read(8<<20);r=y.read(8<<20);assert q==r,'crosslibrary mismatch'
  if not q:break
results['bitwise_cross_library']=True;results['resources']=res;(out/'results.json').write_text(json.dumps(results,indent=2));print('FULL_BITEXACT_PASS',flush=True)
