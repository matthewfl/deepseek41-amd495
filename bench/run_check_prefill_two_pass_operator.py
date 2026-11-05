#!/usr/bin/env python3
"""Model-free actual operator/capture qualification. One private backend TU."""
import argparse,json,os,pathlib,subprocess,sys
root=pathlib.Path(__file__).resolve().parents[1];sys.path.insert(0,str(root/'tools'))
from gpu_lock import exclusive_gpu
p=argparse.ArgumentParser();p.add_argument('--build',required=True);p.add_argument('--output',required=True);p.add_argument('--run',action='store_true');p.add_argument('--reuse-backend',action='store_true');p.add_argument('--inverse-only',action='store_true');p.add_argument('--tokens',type=int,choices=[1024,2048],default=1024);a=p.parse_args()
if not a.run:p.error('explicit --run required')
out=pathlib.Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True);g=root/'runtime/deps/llama.cpp/ggml';lib=out/'candidate/lib'
with exclusive_gpu(inherit=True):
 if not a.reuse_backend:
  with (out/'build-driver.log').open('w') as f:subprocess.run([sys.executable,str(root/'bench/build_prefill_two_pass.py'),'--build',a.build,'--output',str(out)],stdout=f,stderr=subprocess.STDOUT,check=True,timeout=150)
 env=dict(os.environ);env.update(json.loads((root/'docs/evidence/four-stream-prefill/ar-envelope-environment.json').read_text()));env['LD_LIBRARY_PATH']=f'{lib}:{lib}/ggml-hip:/opt/rocm/lib'
 for kind,source,compiler in [('layout','tests/runtime/check_prefill_two_pass_layout.cpp','c++'),('operator','bench/check_prefill_two_pass_operator.cpp','/opt/rocm/bin/hipcc')]:
  binary=out/f'check-{kind}';cmd=[compiler,'-O2','-UNDEBUG','-std=c++20',*[f'-I{x}' for x in [g/'include',g/'src',root/'runtime/src']],str(root/source),f'-L{lib}',f'-L{lib}/ggml-hip',f'-Wl,-rpath,{lib}',f'-Wl,-rpath,{lib}/ggml-hip','-lggml','-lggml-base','-lggml-hip','-o',str(binary)]
  if kind=='operator':cmd[1:1]=['-DGGML_USE_HIP','--offload-arch=gfx1151',f'-DDS41_TWO_PASS_TOKENS={a.tokens}',f'-DDS41_TWO_PASS_FORWARD_ROPE={int(not a.inverse_only)}']
  (out/f'{kind}-command.json').write_text(json.dumps(cmd,indent=2)+'\n')
  with (out/f'{kind}-build.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=45)
  command=[str(binary)] if kind=='layout' else ['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 8','--args',str(binary),'--run']
  with (out/f'{kind}-run.log').open('w') as f:subprocess.run(command,env=env,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=90)
 print('PASS model-free metadata/actual operator; serving admission still requires complete producer/startup receipts')
