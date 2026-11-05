#!/usr/bin/env python3
"""Trace-directed Q2 scale-word control; no runtime source modification."""
import argparse, pathlib, json, hashlib, shutil, subprocess, fcntl
p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--compile',action='store_true');a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[1];base=pathlib.Path.home()/'.cache/ds41-runs/actual-q2-register-dm-scalar';out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
s=(base/'q2-register.cu').read_text(); assert hashlib.sha256(s.encode()).hexdigest()=='3425f320556872f5182ebeadefc2d19c69f9b0a336c9e8a8bc821d8c4c1d6096'
# Both arms use the previously qualified scratch-free helper. Original source's
# mmb helper predates that fix and is not a valid baseline for this experiment.
start=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DH_F16 = false, bool LOW_RESIDUAL = false, typename XRowFn, typename DRowFn>')
end=s.index('\n}',start)+2
cs=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DH_F16 = false, bool LOW_RESIDUAL = false, typename XRowFn, typename DRowFn>',end)
ce=s.index('\n}',cs)+2
corrected=s[cs:ce].replace('ext_vector_type(4)', 'ext_vector_type(Q2_ROWS)').replace('    static_assert(Q2_ROWS <= 4);', ''); assert 'q2_register_tile_gemm(' in corrected
s=s[:start]+corrected.replace('q2_register_tile_gemm(', 'mmb_tile_gemm(',1)+s[end:]
# Re-find candidate helper after replacing the baseline.
cs=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DH_F16 = false, bool LOW_RESIDUAL = false, typename XRowFn, typename DRowFn>',start+len(corrected))
ce=s.index('\n}',cs)+2
candidate=s[cs:ce]
old='next_scales = uint32_t(block->scales[is]) | uint32_t(block->scales[is + 2]) << 8;'
assert candidate.count(old)==1
candidate=candidate.replace(old,'next_scales = *(const uint32_t *)(block->scales + (is & ~3));')
old='const uint8_t scale = q2_scales[i] >> (8 * h);'
assert candidate.count(old)==1
candidate=candidate.replace(old,'const uint8_t scale = q2_scales[i] >> (16 * h + 8 * ((tid & 7) / 4));')
s=s[:cs]+candidate+s[ce:]
# Include a frozen host, so future repository host edits cannot change this receipt.
host=(root/'bench/q2_register_actual_ffn.inc').read_text();(out/'host.inc').write_text(host)
s=s[:s.rindex('#include "')]+f'#include "{out}/host.inc"\n';(out/'scale-packet.cu').write_text(s)
plan=json.loads((base/'plan.json').read_text())
cmd=[x.replace(str(base),str(out)).replace('q2-register.cu','scale-packet.cu').replace('q2-register.o','scale-packet.o') for x in plan['compile']]
link=[x.replace(str(base),str(out)).replace('q2-register.o','scale-packet.o').replace('q2-register-actual-ffn','scale-packet-ffn') for x in plan['link']]
receipt={'compile':cmd,'link':link,'source_sha256':hashlib.sha256(s.encode()).hexdigest(),'host_sha256':hashlib.sha256(host.encode()).hexdigest(),'mechanism':'aligned32bit scale load replaces two byte loads+dependent packing; byte selection after current WMMA','baseline':'qualified scratch-free Q2 SSA helper in both arms','scope':'same actual roster/BF16 arithmetic; no runtime change; packet oracles remain original and full routed equality validates new path'}
(out/'plan.json').write_text(json.dumps(receipt,indent=2)+'\n')
# CPU address/byte-selection proof over every possible scale word and lane is
# decomposed by independent byte positions: all 256 byte values at each position.
for ks in range(36):
 for lane in range(8):
  n=(ks&3)//2;l=lane*4;is_=8*n+l//16+4*(ks&1)
  assert is_ in range(14) and is_%4 in (0,1)
  for pos in range(4):
   for v in range(256):
    arr=[0]*16;arr[(is_&~3)+pos]=v
    raw=sum(arr[(is_&~3)+j]<<(8*j) for j in range(4))
    for h in range(2):assert ((raw>>(16*h+8*(lane//4)))&255)==arr[is_+2*h]
(out/'cpu-oracle.txt').write_text('PASS all36 slices x8 lanes x4 positions x256 byte values; aligned scale access stays within16byte scale field\n')
if not a.compile: print('SOURCE+CPU_ORACLE PASS; no GPU/build');raise SystemExit
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for name in ['libggml-hip.so.0','libggml-base.so.0']:shutil.copyfile(base/name,out/name)
 with (out/'compile.log').open('w') as log:
  subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=240)
  subprocess.run(link,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=60)
print('COMPILE terminal; review ISA/resources before GPU')
