#!/usr/bin/env python3
"""Build one private attention variant using immutable paired main objects.
Caller must hold the shared GPU lock for compilation and subsequent timing.
"""
import argparse,json,pathlib,shlex,shutil,subprocess,hashlib
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[1];build=a.build.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
entries=json.loads((build/'compile_commands.json').read_text());entry=next(x for x in entries if x['file'].endswith('/fattn.cu'));source=root/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn.cu'
command=shlex.split(entry['command']);command.append('--save-temps=obj');old_obj=command[command.index('-o')+1];obj=out/'fattn-two-pass.o';command[command.index('-o')+1]=str(obj);command[command.index(entry['file'])]=str(source);
base=build/'runtime/deps/llama.cpp/ggml/src'
for label in ('baseline','candidate'):
 lib=out/label/'lib';(lib/'ggml-hip').mkdir(parents=True,exist_ok=True)
 for f in base.glob('libggml*.so*'):
  dst=lib/f.name
  if dst.exists() or dst.is_symlink():dst.unlink()
  if f.is_symlink():dst.symlink_to(f.readlink())
  else:shutil.copy2(f,dst)
 if label=='baseline':
  for f in (base/'ggml-hip').glob('libggml-hip.so*'):
   dst=lib/'ggml-hip'/f.name
   if dst.exists() or dst.is_symlink():dst.unlink()
   if f.is_symlink():dst.symlink_to(f.readlink())
   else:shutil.copy2(f,dst)
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands','runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0.9.11'],text=True).strip().splitlines()[-1]
assert line.startswith(': && ') and line.endswith(' && :');link=shlex.split(line[5:-5]);link[link.index(old_obj)]=str(obj)
hip=out/'candidate/lib/ggml-hip';variant=hip/'libggml-hip.so.0.9.11';link[link.index('-o')+1]=str(variant)
manifest={'source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'compile':command,'link':link,'cwd':str(build),'source_files':{str(f.relative_to(root)):hashlib.sha256(f.read_bytes()).hexdigest() for f in [source,source.with_name('fattn-ds41-fused64.cuh'),source.with_name('fattn-ds41-two-pass.cuh'),source.parent.parent/'ggml-ds41-prefill-two-pass.h']}}
(out/'build.json').write_text(json.dumps(manifest,indent=2)+'\n')
for cmd,file,cwd in [(command,'compile.log',entry['directory']),(link,'link.log',build)]:
 with (out/file).open('w') as f:subprocess.run(cmd,cwd=cwd,stdout=f,stderr=subprocess.STDOUT,check=True)
for name in ('libggml-hip.so','libggml-hip.so.0'):
 dst=hip/name
 if dst.exists() or dst.is_symlink():dst.unlink()
 dst.symlink_to(variant.name)
manifest['baseline_sha256']=hashlib.sha256((out/'baseline/lib/ggml-hip/libggml-hip.so.0.9.11').read_bytes()).hexdigest();manifest['candidate_sha256']=hashlib.sha256(variant.read_bytes()).hexdigest();(out/'build.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Private candidate ready',hip)
