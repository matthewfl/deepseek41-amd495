#!/usr/bin/env python3
import pathlib,subprocess,os,json
root=pathlib.Path(__file__).resolve().parents[1];g=root/'runtime/deps/llama.cpp/ggml';out=pathlib.Path('/home/llm-server/.cache/ds41-runs/raw-ring-tail-spans-qualified-replay');out.mkdir(exist_ok=False)
lib=pathlib.Path('/home/llm-server/ds41-adaptive-runtime/build/server/runtime/deps/llama.cpp/ggml/src');binary=out/'check'
cmd=['/opt/rocm/bin/hipcc','-O2','-UNDEBUG','-std=c++20','-DGGML_USE_HIP','--offload-arch=gfx1151',*[f'-I{x}'for x in[g/'include',g/'src',root/'runtime/src']],str(root/'bench/check_raw_ring_tail.cpp'),f'-L{lib}',f'-L{lib}/ggml-hip',f'-Wl,-rpath,{lib}',f'-Wl,-rpath,{lib}/ggml-hip','-lggml','-lggml-base','-lggml-hip','-o',str(binary)]
(out/'command.json').write_text(json.dumps(cmd,indent=2)+'\n')
with(out/'compile.log').open('w')as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=40)
env=dict(os.environ);env['LD_LIBRARY_PATH']=f'{lib}:{lib}/ggml-hip:/opt/rocm/lib'
with(out/'gdb.log').open('w')as f:subprocess.run(['gdb','--batch','--return-child-result','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','set print thread-events off','-ex','run','-ex','thread apply all bt 8','--args',str(binary)],env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=90)
print(out)
