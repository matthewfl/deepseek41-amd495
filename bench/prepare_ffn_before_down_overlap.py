import pathlib,json,shlex,subprocess,hashlib,shutil
repo=pathlib.Path('/home/llm-server/ds41-ffn-attention-overlap');main=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');build=main/'build/server';out=pathlib.Path('/home/llm-server/.cache/ds41-runs/ffn-before-down-overlap');out.mkdir(exist_ok=True);rt=out/'runtime';rt.mkdir(exist_ok=True)
def sha(p):return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
libs={}
for name in ['libggml.so.0','libggml-base.so.0','libggml-cpu.so.0','libggml-hip.so.0']:
 p=next((build/'runtime/deps/llama.cpp/ggml/src').rglob(name));shutil.copy2(p,rt/name);libs[name]={'path':str(p),'sha256':sha(p)}
entries=json.load(open(build/'compile_commands.json'));e=next(e for e in entries if e['file'].endswith('/mmb.cu'));cmd=shlex.split(e['command']);cmd=[v.replace(str(main/'runtime'),str(repo/'runtime')) for v in cmd];cmd[cmd.index('-o')+1]=str(out/'mmb.o');cmd+=['-DDS41_BENCH_BEFORE_DOWN_EVENT'];
linkline=subprocess.check_output(['ninja','-C',str(build),'-t','commands','runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0.9.11'],text=True).splitlines()[-1];link=shlex.split(linkline);link=link[2:link.index('&&',2)] if link[:2]==[':', '&&'] else link
objects=[]
for i,v in enumerate(link):
 if v.endswith('/mmb.cu.o'):link[i]=str(out/'mmb.o')
 elif v.endswith('.o'):
  p=build/v;objects.append({'path':str(p),'sha256':sha(p)})
 elif 'libggml-base.so' in v:link[i]=str(rt/'libggml-base.so.0')
link[link.index('-o')+1]=str(rt/'libggml-hip.so.0');
old=pathlib.Path('/home/llm-server/.cache/ds41-runs/ffn-current-fused64-overlap');host=old.joinpath('compile.sh').read_text().splitlines();host=[line.replace(str(old),str(out)).replace('/home/llm-server/ds41-benchmarks/prefill1000/four128k-unprofiled-frozen-v1/runtime',str(rt)) for line in host];
# The common archive is current coherent build; all existing headers unchanged vs bfb.
for n in ['libluce_common.a','libds41_quantization.a','libds41_roctx.a','libds41_checkpoint.a','libpthread.a']:
 candidates=list(build.rglob(n));p=candidates[0] if candidates else old/n;shutil.copy2(p,out/n)
(out/'build.sh').write_text('set -eu\ncd '+str(build)+'\n'+shlex.join(cmd)+'\n'+shlex.join(link)+'\n'+'\n'.join(host[2:])+'\n')
run=old.joinpath('run.sh').read_text().replace(str(old),str(out)).replace('/home/llm-server/ds41-benchmarks/prefill1000/four128k-unprofiled-frozen-v1/runtime',str(rt));(out/'run.sh').write_text(run)
receipt={'root_source':subprocess.check_output(['git','-C',str(main),'rev-parse','HEAD'],text=True).strip(),'fixture_source':subprocess.check_output(['git','-C',str(repo),'rev-parse','HEAD'],text=True).strip(),'runtime_baseline':libs,'link_objects':objects,'mmb_compile':cmd,'link':link,'archive_sha256':{n:sha(out/n) for n in ['libluce_common.a','libds41_quantization.a','libds41_roctx.a','libds41_checkpoint.a']},'source_header_diff':subprocess.check_output(['git','-C',str(main),'diff','--stat','bfbfe642','--','runtime/src','runtime/include','runtime/deps/llama.cpp/ggml/include','runtime/deps/llama.cpp/ggml/src/ggml-cuda'],text=True)}
(out/'plan.json').write_text(json.dumps(receipt,indent=2));print(out)
