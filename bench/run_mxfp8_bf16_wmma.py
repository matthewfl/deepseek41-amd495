import argparse,pathlib,subprocess,shlex
parser=argparse.ArgumentParser(description='Build/run the isolated MXFP8 BF16 WMMA screen; caller must hold ds41-gpu.lock.')
parser.add_argument('--backend-build',type=pathlib.Path,required=True)
parser.add_argument('--output',type=pathlib.Path,required=True)
a=parser.parse_args()
work=pathlib.Path(__file__).resolve().parents[1]
root=a.backend_build.resolve()
out=a.output.resolve()
out.mkdir(parents=True,exist_ok=True)
cmd=['/opt/rocm/bin/hipcc','-x','hip','-std=c++17','-O3','-UNDEBUG','--offload-arch=gfx1151','-D__HIP_PLATFORM_AMD__=1','-DGGML_USE_HIP','-DGGML_USE_CUDA']
for p in ['runtime/src','runtime/deps/llama.cpp/ggml/include','runtime/deps/llama.cpp/ggml/src','runtime/include','third_party/nlohmann/include']:cmd+=['-I'+str(work/p)]
cmd+=['-c',str(work/'bench/mxfp8_bf16_wmma.cpp'),'-o',str(out/'probe.o')]
subprocess.run(cmd,check=True)
line=subprocess.check_output(['ninja','-C',str(root),'-t','commands','ds41-bench-mxfp8-partition'],text=True).strip().splitlines()[-1]
args=shlex.split(line)[2:-2]
for i,a in enumerate(args):
 if a.endswith('mxfp8_partition.cpp.o'):args[i]=str(out/'probe.o')
 elif a=='ds41-bench-mxfp8-partition':args[i]=str(out/'probe')
 elif not a.startswith('-') and (a.startswith('runtime/') or a.startswith('libds41_')):args[i]=str(root/a)
subprocess.run(args,check=True,cwd=out)
subprocess.run([str(out/'probe')],check=True,cwd=out)
