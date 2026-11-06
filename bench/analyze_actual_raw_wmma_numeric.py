#!/usr/bin/env python3
"""Offline exact-BF16 mathematical sum, old grouped reference, and sequential F32 fmaf model."""
import pathlib,json,numpy as np,sys,hashlib,fractions
p=pathlib.Path(sys.argv[1]);receipt=json.loads((p/'run-receipt.json').read_text());assert receipt['returncode']==0 and receipt['device_text_equal'];assert hashlib.sha256((p/'actual-fragments.bf16').read_bytes()).hexdigest()==receipt['payload_sha256']
bits=np.fromfile(p/'actual-fragments.bf16','<u2').reshape(4,16,32);floats=(bits.astype(np.uint32)<<16).view(np.float32);a=floats[:,:,:16];b=floats[:,:,16:];products=a[:,:,None,:].astype(np.float64)*b[:,None,:,:].astype(np.float64);assert np.all(products.astype(np.float32).astype(np.float64)==products);assert np.all(np.abs(products)>=np.finfo(np.float32).tiny)
# Exact rational confirmation prevents FP64 being mistaken for a hardware-order oracle.
dots=products.sum(axis=3);exact=np.empty_like(dots);exact_abs=np.empty_like(dots)
for pair in range(4):
 for row in range(16):
  for col in range(16):
   ts=[fractions.Fraction(float(a[pair,row,k]))*fractions.Fraction(float(b[pair,col,k])) for k in range(16)];q=sum(ts);v=float(q);assert fractions.Fraction(v)==q;exact[pair,row,col]=v;qa=sum(abs(t) for t in ts);va=float(qa);assert fractions.Fraction(va)==qa;exact_abs[pair,row,col]=va
assert np.array_equal(dots,exact)
for row in range(16):
 for col in range(16):
  rational=sum(fractions.Fraction(float(v)) for v in exact[:,row,col])*512
  for ac in range(16):assert fractions.Fraction(float(ac+512*dots[:,row,col].sum()))==rational+ac
acc=np.arange(16);math=np.arange(16,dtype=np.float64)[:,None,None]+512*dots.sum(axis=0)[None,:,:];sumabs=np.arange(16,dtype=np.float64)[:,None,None]+512*exact_abs.sum(axis=0)[None,:,:]
old=np.broadcast_to(acc[:,None,None],(16,16,16)).astype(np.float32).copy();seq=old.copy()
for rep in range(512):
 for r in range(4):
  pair=(acc+r)%4;old=np.float32(old+dots[pair].astype(np.float32))
  for k in range(16):seq=np.float32(seq+products[pair,:,:,k].astype(np.float32))
# BF16 products exactly representable F32: RNE F32 add(exactproduct) equals fmaf(product inputs,accumulator).
actual_full=np.fromfile(p/'output.f32','<f4').reshape(640,32,16,8);old_full=np.fromfile(p/'old-reference.f32','<f4').reshape(640,32,16,8);assert np.isfinite(actual_full).all() and np.isfinite(old_full).all();repeat=np.array_equal(actual_full,np.broadcast_to(actual_full[:1],actual_full.shape));assert repeat;assert np.array_equal(old_full,np.broadcast_to(old_full[:1],old_full.shape))
def unpack(values):
 x=np.empty((16,16,16),np.float32)
 for lane in range(32):
  for g in range(8):x[:,2*g+lane//16,lane%16]=values[lane,:,g]
 return x
actual=unpack(actual_full[0]);old_dump=unpack(old_full[0]);assert np.array_equal(old,old_dump)
def metrics(x,y):
 d=x.astype(np.float64)-y.astype(np.float64);den=np.sum(y.astype(np.float64)**2);return {'maxabs':float(np.max(np.abs(d))),'NMSE':float(np.sum(d*d)/den),'unequal_unique_words':int(np.count_nonzero(x!=y)),'reference_absmax':float(np.max(np.abs(y))),'reference_absmin':float(np.min(np.abs(y)))}
u=2.**-24;n=32768;gamma=n*u/(1-n*u);bound=gamma*sumabs;report={'status':'NUMERICAL_ONLY_CAPTURE_COMPLETE','full_output_words':int(actual_full.size),'unique_words_per_wave':4096,'all640waves_identical':repeat,'all_finite':True,'old_CPU_reference_bitmatches_dump':True,'BF16_products_exact_F32_normal':True,'FP64_dots_and_final_mathematical_sum_exact_rational_crosscheck':True,'F32_fmaf_model':'ascending k0..15 for each original ((acc+r)%4) pair, 512repeats/4pairs; products exactly representable F32, so F32 RNE addition equals scalarfmaf; diagnostic model, not documented WMMA reduction order','scope':{},'gamma':{'u':u,'n':n,'gamma_n':gamma,'bound_expression':'gamma_32768*(abs(initialacc)+512*sum_all4pairs_all16terms abs(A*B))','conditional_assumption':'At most32768RNE F32 accumulation roundings from exact BF16products, no overflow/underflow or lower internal precision; NOT a hardware guarantee or proof of its reduction order.','other_hardware_orders':'None asserted; no source establishes a different exact WMMA order here.'},'hashes':{f:hashlib.sha256((p/f).read_bytes()).hexdigest() for f in ['probe','probe.cpp','output.f32','old-reference.f32','mapping.f32','actual-fragments.bf16','gdb.log']}}
for name,sl in [('all',slice(None)),('acc0',slice(0,1))]:
 x=actual[sl];m=math[sl];o=old[sl];s=seq[sl];bb=bound[sl];err=np.abs(x.astype(np.float64)-m);report['scope'][name]={'GPU_vs_FP64_mathematical':metrics(x,m),'GPU_vs_old_grouped_F32':metrics(x,o),'GPU_vs_sequential_F32_fmaf':metrics(x,s),'old_vs_FP64':metrics(o,m),'sequential_F32_fmaf_vs_FP64':metrics(s,m),'gamma_bound_max':float(bb.max()),'gamma_bound_min':float(bb.min()),'max_abs_error_over_gamma_bound':float(np.max(err/bb)),'outside_gamma_envelope_unique_words':int(np.count_nonzero(err>bb)),'sumabs_min':float(sumabs[sl].min()),'sumabs_max':float(sumabs[sl].max())}
np.savez(p/'references.npz',actual=actual,FP64_mathematical=math,old_grouped_F32=old,sequential_F32_fmaf=seq,sumabs=sumabs,gamma_bound=bound);(p/'analysis.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
