#!/usr/bin/env python3
"""Prepare matched canonical compact GU launcher using current paired MMB flags."""
import json,shlex,pathlib,argparse,subprocess,fcntl,os,hashlib
p=argparse.ArgumentParser();p.add_argument("--output",type=pathlib.Path,default=pathlib.Path.home()/".cache/ds41-runs/vendor-f32-gu-matched");p.add_argument("--build",type=pathlib.Path,default=pathlib.Path("/home/llm-server/ds41-adaptive-runtime/build/server"));p.add_argument("--run",action="store_true");args=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[1]
out=args.output.resolve();out.mkdir(parents=True,exist_ok=True)
build=args.build.resolve()
e=next(e for e in json.loads((build/'compile_commands.json').read_text()) if e['file'].endswith('/mmb.cu'))
src=pathlib.Path(e['file']);text=src.read_text()+'''
extern "C" void vendor_control_compact(const uint8_t*g,const uint8_t*u,const uint16_t*x,float*raw,uint16_t*hidden,const int*ids,const int*bounds,const uint32_t*desc,int N,bool raw_output){
 mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<dim3(2304/128,N/128),MMB_NT>>>(g,u,nullptr,nullptr,size_t(2304)*5120/256*66,x,raw,hidden,raw_output,ids,ids,bounds,desc,2304,5120,10.f);
}
'''
p=out/'compact.cu';p.write_text(text);cmd=shlex.split(e['command']);cmd[cmd.index(str(src))]=str(p);cmd[cmd.index('-o')+1]=str(out/'compact.o');cmd+=['-I'+str(src.parent)]
(out/'plan.json').write_text(json.dumps({'compile':cmd,'cwd':e['directory'],'source':str(p),'note':'Only launcher added; original production IQ2 fused GU unchanged.'},indent=2)+'\n')

if args.run:
 with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lease:
  fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  lib=build/'runtime/deps/llama.cpp/ggml/src'
  co=[cmd[0],'-O3','--offload-arch=gfx1151','-std=c++17','-DMATCH_COMPACT','-I'+str(root/'runtime/deps/llama.cpp/ggml/src'),'-I'+str(root/'runtime/deps/llama.cpp/ggml/include'),'-c',str(root/'bench/vendor_f32_gu.cu'),'-o',str(out/'vendor.o')]
  li=[cmd[0],'--offload-arch=gfx1151',str(out/'vendor.o'),str(out/'compact.o'),'-L'+str(lib),'-L'+str(lib/'ggml-hip'),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-lhipblas','-lhipblaslt','-Wl,-rpath,'+str(lib)+':'+str(lib/'ggml-hip')+':/opt/rocm/lib','-o',str(out/'control')]
  (out/'all-commands.json').write_text(json.dumps([cmd,co,li],indent=2))
  with (out/'build.log').open('w') as log:
   for command,timeout in [(cmd,180),(co,90),(li,45)]:subprocess.run(command,cwd=e['directory'],stdout=log,stderr=subprocess.STDOUT,timeout=timeout,check=True)
  with (out/'gdb.log').open('w') as log:subprocess.run(['gdb','--return-child-result','-q','-batch','-ex','set auto-solib-add off','-ex','run','-ex','thread apply all bt 5','--args',str(out/'control')],stdout=log,stderr=subprocess.STDOUT,timeout=120,check=True)
