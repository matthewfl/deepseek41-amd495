#!/usr/bin/env python3
"""Bounded numerical-only decode probe under shared GPU lock and GDB."""
import argparse,fcntl,hashlib,json,os,pathlib,signal,struct,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('artifact',type=pathlib.Path);a=ap.parse_args();p=a.artifact.resolve();r=pathlib.Path(__file__).resolve().parents[1];sha=lambda f:hashlib.sha256(f.read_bytes()).hexdigest()
assert not (p/'decode-execution.json').exists()
gate=json.loads((p/'compile-analysis.json').read_text());assert gate['production_baseline_gate_PASS'] and gate['zero_private_scratch_gate_PASS']
plan=json.loads((p/'plan.json').read_text())
for f,h in plan['source_pins'].items():assert sha(pathlib.Path(f))==h
lease=(pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a');fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
assert subprocess.run(['systemctl','--user','is-active','--quiet','ds41-server']).returncode!=0
cmd=['c++','-O2','-std=c++17','-D__HIP_PLATFORM_AMD__=1','-I/opt/rocm/include',str(r/'bench/check_native_pair_lookup.cpp'),'-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,/opt/rocm/lib','-o',str(p/'decode-probe')]
with(p/'decode-compile.log').open('w')as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
files=[r/'bench/check_native_pair_lookup.cpp',p/'decode-probe',p/'candidate-hip-amdgcn-amd-amdhsa-gfx1151.out',pathlib.Path('/opt/rocm/lib/libamdhip64.so.7.2.53211'),pathlib.Path('/opt/rocm/lib/libhsa-runtime64.so.1.18.0')];pins={str(f):sha(f)for f in files}
pre={'compile':cmd,'pins':pins,'scope':'exhaustive decoder only, not native FFN numerical or performance qualification','gate':'compile body/resource gates passed; complete operators >=1.25x still required; no production modification'};(p/'decode-pre-runtime.json').write_text(json.dumps(pre,indent=2)+'\n')
argv=['gdb','--batch','--return-child-result','-ex','set pagination off','-ex','set print thread-events off','-ex','set auto-solib-add off','-ex','set debuginfod enabled off','-ex','start','-ex','info proc mappings','-ex','continue','-ex','thread apply all bt 12','--args',str(p/'decode-probe'),str(files[2]),str(p/'table.u32')]
env={k:v for k,v in os.environ.items()if not k.startswith(('LUCE_','GGML_','DS41_','ROCP','ATT_'))and k not in ['LD_PRELOAD','LD_AUDIT','HSA_TOOLS_LIB','HSA_TOOLS_LIB64']};env.update(LD_LIBRARY_PATH='/opt/rocm/lib',OMP_NUM_THREADS='16',OPENBLAS_NUM_THREADS='16');t=time.monotonic()
with(p/'decode-gdb.log').open('w')as f:
 child=subprocess.Popen(argv,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
 try:rc=child.wait(timeout=60)
 except subprocess.TimeoutExpired:
  os.killpg(child.pid,signal.SIGTERM)
  try:child.wait(timeout=5)
  except subprocess.TimeoutExpired:os.killpg(child.pid,signal.SIGKILL);child.wait()
  rc=124
for f,h in pins.items():assert sha(pathlib.Path(f))==h
log=(p/'decode-gdb.log').read_text();out={'argv':argv,'returncode':rc,'seconds':time.monotonic()-t,'GPU_decode_pass':rc==0 and 'PASS native_pair_decode'in log and 'exited normally'in log,'pins_unchanged':True,'expected_runtime_mappings_present':all(str(f)in log for f in files[-2:]),'scope':pre['scope']};(p/'decode-execution.json').write_text(json.dumps(out,indent=2)+'\n');assert out['GPU_decode_pass'] and out['expected_runtime_mappings_present'],out
# Independent IEEE F32 multiply and unsigned BF16 RNE, retaining exceptional mismatches.
def f32bits(x):
 try:return struct.unpack('<I',struct.pack('<f',x))[0]
 except OverflowError:return 0xff800000 if x<0 else 0x7f800000
def canonical(c,e):
 u=0x7fc00000 if e==255 else e<<23 if e else 0x00400000;scale=struct.unpack('<f',struct.pack('<I',u))[0];v=(0.,.5,1.,1.5,2.,3.,4.,6.)[c&7];bits=f32bits(scale*(-v if c&8 else v));return ((bits+0x7fff+((bits>>16)&1))&0xffffffff)>>16
actual=struct.unpack('<65536I',(p/'table.u32').read_bytes());bad=[];nan_differences=[]
for i,value in enumerate(actual):
 e=i>>8;b=i&255;expected=canonical(b&15,e)|(canonical(b>>4,e)<<16)
 if value!=expected:
  is_nan=lambda h:(h&0x7f80)==0x7f80 and h&127
  if all((value>>(16*j)&65535)==(expected>>(16*j)&65535)or is_nan(value>>(16*j)&65535)and is_nan(expected>>(16*j)&65535)for j in range(2)):nan_differences.append({'index':i,'actual':value,'expected':expected})
  else:bad.append({'index':i,'actual':value,'expected':expected})
out={'entries':65536,'independent_CPU_bitexact':not bad and not nan_differences,'non_NaN_mismatches':len(bad),'NaN_payload_or_sign_differences':len(nan_differences),'first_mismatches':bad[:16],'first_NaN_differences':nan_differences[:16],'GPU_all_packet_positions_bitexact':True,'scope':'CPU NaN payload/sign differences, if any, remain recorded; original GPU canonical comparison covers exact GPU behavior, not full FFN.'};(p/'decode-CPU-analysis.json').write_text(json.dumps(out,indent=2)+'\n');print(json.dumps(out));assert not bad,'finite/nonNaN mismatch; stop before operator timing'
