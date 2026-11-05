#!/usr/bin/env python3
"""One private exact Q2 prefetch SSA repair; compile-only under shared lock."""
import argparse,pathlib,json,subprocess,fcntl,hashlib,shutil
p=argparse.ArgumentParser();p.add_argument('--baseline',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--compile',action='store_true');a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=True);base=a.baseline.resolve();source=(base/'wide-gu.cu').read_text()
start=source.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DH_F16 = false, bool LOW_RESIDUAL = false, typename XRowFn, typename DRowFn>')
end=source.index('\n}',start)+2;helper=source[start:end].replace('mmb_tile_gemm(', 'q2_register_tile_gemm(',1)
old='uint32_t q2_q[Q2_ROWS], q2_dm[Q2_ROWS], q2_scales[Q2_ROWS];'
assert helper.count(old)==1
helper=helper.replace(old,'using q2_packet4 = uint32_t __attribute__((ext_vector_type(4)));\n    static_assert(Q2_ROWS <= 4);\n    q2_packet4 q2_q{}, q2_dm{}, q2_scales{};')
lo=helper.index('if constexpr (WTYPE == 32 + GGML_TYPE_Q2_K)');hi=helper.index('\n#endif',lo);packet=helper[lo:hi]
packet=packet.replace('                if (row < BM && row < a_rows) {','                uint32_t next_q=0,next_dm=0,next_scales=0;\n                if (row < BM && row < a_rows) {')
for field in ['q','dm','scales']:packet=packet.replace(f'q2_{field}[i] =',f'next_{field} =')
packet=packet.replace('} else { next_q = next_dm = next_scales = 0; }','}\n                q2_q[i]=next_q; q2_dm[i]=next_dm; q2_scales[i]=next_scales;')
assert 'else { next_q' not in packet
helper=helper[:lo]+packet+helper[hi:]
source=source[:source.rindex('#include "')]+ '\nnamespace {\n'+helper+'\n}\n#include "'+str(root/'bench/q2_register_actual_ffn.inc')+'"\n'
(out/'q2-register.cu').write_text(source)
plan=json.loads((base/'plan.json').read_text());cmd=[x.replace(str(base),str(out)).replace('wide-gu.cu','q2-register.cu').replace('wide-gu.o','q2-register.o') for x in plan['compile']]+['-UNDEBUG'];link=[x.replace(str(base),str(out)).replace('wide-gu.o','q2-register.o') for x in plan['link']];link[link.index('-o')+1]=str(out/'q2-register-actual-ffn')
receipt={'compile':cmd,'link':link,'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'baseline_source_sha256':hashlib.sha256((base/'wide-gu.cu').read_bytes()).hexdigest(),'scope':'Q2 down only, original GU both arms; ext_vector packets + unconditional SSA assignments; no kernel timing until resource review'}
(out/'plan.json').write_text(json.dumps(receipt,indent=2)+'\n')
if not a.compile:print('SOURCE READY; no build/GPU');raise SystemExit
with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 for name in ['libggml-hip.so.0','libggml-base.so.0']:shutil.copyfile(base/name,out/name)
 with (out/'compile.log').open('w') as log:
  subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180)
  subprocess.run(link,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=45)
print('COMPILE ONLY terminal; inspect resources/ISA before GPU')
