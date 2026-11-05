#!/usr/bin/env python3
"""Actual captured roster/input + explicitly baseline-GGUF compact weights."""
import argparse,pathlib,subprocess,json,shlex,fcntl,shutil,hashlib,sys
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--snapshot',type=pathlib.Path,required=True);p.add_argument('--weights',type=pathlib.Path,required=True);p.add_argument('--compile',action='store_true');p.add_argument('--sorted-layout',action='store_true');a=p.parse_args();root=pathlib.Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
sys.path.insert(0,str(root/'bench'));from analyze_prefill_roster import analyze
receipt=analyze(a.snapshot);assert receipt['shape']==dict(tokens=8192,routes=6,experts=384,dim=5120,intermediate=2304);assert receipt['per_format']['4']['all_experts']==0
(out/'snapshot-analysis.json').write_text(json.dumps(receipt,indent=2)+'\n')
subprocess.run(['python',str(root/'bench/run_iq2_wide_gu_control.py'),'--build',str(a.build),'--output',str(out)],check=True)
harness=root/('bench/actual_sorted_ffn.inc' if a.sorted_layout else 'bench/actual_compact_ffn.inc')
s=(out/'wide-gu.cu').read_text();s=s[:s.rindex('#include "')]+f'#include "{harness}"\n';(out/'wide-gu.cu').write_text(s);plan=json.loads((out/'plan.json').read_text());plan['generated_sha256']=hashlib.sha256(s.encode()).hexdigest();plan['harness_sha256']=hashlib.sha256(harness.read_bytes()).hexdigest();plan['scope']='actualsnapshotcounts/input; baselineGGUFcompactweights NOT authenticatedcapturedpayloads; '+('expert-sorted hidden/routed layout, original geometry' if a.sorted_layout else 'hotQ>=256 only');plan['gpu_run']=[str(out/'actual-compact-ffn'),str(a.snapshot.resolve()),str(a.weights.resolve())];(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
if not a.compile:print('SOURCE READY; no compile/GPU');raise SystemExit
def verify_payloads():
 meta=json.loads((a.weights/'payloads.json').read_text());expected={'gate':('IQ2_XXS',[5120,2304,384],1167851520),'up':('IQ2_XXS',[5120,2304,384],1167851520),'down':('Q2_K',[2304,5120,384],1486356480)}
 for part in meta['parts']:
  role=part['role'];codec,shape,size=expected.pop(role)
  if part['codec']!=codec or part['shape']!=shape or part['bytes']!=size:raise ValueError('weightgeometry mismatch')
  path=a.weights/(role+'.bin');digest=hashlib.sha256()
  with path.open('rb') as f:
   while chunk:=f.read(8<<20):digest.update(chunk)
  if path.stat().st_size!=size or digest.hexdigest()!=part['sha256']:raise ValueError('weight hash mismatch')
 if expected:raise ValueError('missing weight')
cmd=plan['compile']+['-UNDEBUG'];link=plan['link'];link[link.index('-o')+1]=str(out/'actual-compact-ffn')
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 verify_payloads()
 lib=a.build/'runtime/deps/llama.cpp/ggml/src'
 for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:shutil.copyfile(src.resolve(),out/src.name)
 with (out/'build.log').open('w') as f:subprocess.run(cmd,cwd=a.build,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=180);subprocess.run(link,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=30)
print('COMPILE ONLY terminal; resource/ISA gate and parent review before GPU')
