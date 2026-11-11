#!/usr/bin/env python3
"""Build model-free module fixture; no GPU execution."""
import argparse,hashlib,json,pathlib,shutil,subprocess
from elftools.elf.elffile import ELFFile
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('device',type=pathlib.Path);ap.add_argument('--output',required=True,type=pathlib.Path);a=ap.parse_args();r=pathlib.Path(__file__).resolve().parents[1];d=a.device.resolve();p=a.output.resolve();p.mkdir(exist_ok=False);sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest();gate=json.loads((d/'resource-gate.json').read_text());assert gate['gate_PASS']
for f,h in gate['pins'].items():assert sha(pathlib.Path(f))==h
capture=pathlib.Path.home()/'.cache/ds41-runs/current-production-fused64-att';expected='_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf';bases=[]
for f in capture.glob('*code_object*.out'):
 with f.open('rb')as stream:
  elf=ELFFile(stream);sym=elf.get_section_by_name('.symtab')
  if sym and any(t.name==expected for t in sym.iter_symbols()):bases.append(f)
base,=bases
with base.open('rb')as stream:
 elf=ELFFile(stream);text_hash=hashlib.sha256(elf.get_section_by_name('.text').data()).hexdigest()
assert text_hash=='25c2e17668b9c3f32ecd18a368b0ee7ae01584c4d4c33860c6737000c4f9a3f1'
# This captured object was authenticated against production in the retained ATT
# receipt; preserve its exact hash, rather than recompiling the baseline here.
for f,name in [(base,'baseline.hsaco'),(d/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.out','candidate.hsaco'),(r/'bench/check_fused64_paired_vstore.cpp','fixture.cpp'),(r/'build/server/runtime/deps/llama.cpp/ggml/src/libggml-base.so.0','libggml-base.so.0')]:shutil.copyfile(f.resolve(),p/name)
cmd=['/usr/bin/c++','-O3','-std=c++17','-D__HIP_PLATFORM_AMD__=1','-I/opt/rocm/include','-I'+str(r/'runtime/deps/llama.cpp/ggml/include'),str(p/'fixture.cpp'),str(p/'libggml-base.so.0'),'-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(p)+':/opt/rocm/lib','-o',str(p/'fixture')]
with(p/'compile.log').open('w')as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=45)
files=[base,p/'baseline.hsaco',p/'candidate.hsaco',p/'fixture.cpp',p/'libggml-base.so.0',p/'fixture']
for f in ['/opt/rocm/lib/libamdhip64.so.7','/opt/rocm/lib/libhsa-runtime64.so.1']:files.append(pathlib.Path(f).resolve())
plan={'compile':cmd,'pins':{str(f):sha(f)for f in files},'baseline_source_capture':str(capture),'baseline_text_sha256':text_hash,'GPU_execution':False,'scope':'raw current fused64 consumer, prepacked head-major F16 Q; Qpack/layout adapter/inverseRoPE/whole-GGML remain separate integration gates','cases':'rows1/3/17,raw128/0,mixed0..512 valid+invalid IDs; rows2048 raw128/0 full512','gate':'full bitexact output, original32FP64spots1e-4NMSE1e-3maxabs, allguards/snapshots; numerical first; >=1.20x eachfullcase, bothABBAroundspositive'};(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(p)
