import pathlib,json,hashlib,shutil,subprocess
out=pathlib.Path(__file__).resolve().parent
root=pathlib.Path('/home/llm-server/ds41-adaptive-runtime')
assert not subprocess.check_output(['git','diff','1cd8f8fbf9256d48f6af1b2521fc4de176892176..HEAD','--','runtime'],cwd=root), 'runtime changed since declared combined production build: verify/rebuild paired artifacts before snapshot'
build=root/'build/server';runtime=out/'runtime';runtime.mkdir(exist_ok=False)
files={'ds41-server':build/'ds41-server','libggml.so.0':build/'runtime/deps/llama.cpp/ggml/src/libggml.so.0','libggml-base.so.0':build/'runtime/deps/llama.cpp/ggml/src/libggml-base.so.0','libggml-cpu.so.0':build/'runtime/deps/llama.cpp/ggml/src/libggml-cpu.so.0','libggml-hip.so.0':build/'runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0'}
receipt={'runtime_production_commit':'1cd8f8fbf9256d48f6af1b2521fc4de176892176','verified_build_session':10369,'current_source_commit':subprocess.check_output(['git','rev-parse','HEAD'],cwd=root,text=True).strip(),'files':{}}
for name,source in files.items():
 target=runtime/name;shutil.copy2(source.resolve(),target);receipt['files'][name]=hashlib.sha256(target.read_bytes()).hexdigest();target.chmod(0o555 if name=='ds41-server' else 0o444)
(out/'snapshot-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(out/'snapshot-receipt.json')
