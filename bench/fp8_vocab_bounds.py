"""CPU feasibility screen, not a production exact-pruning implementation."""
import argparse
import ctypes
import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np
import ml_dtypes

D=5120
V=129280

def upper_norm(a):
    a=np.asarray(a,dtype=np.float64)
    gamma=(2*D*np.finfo(np.float64).eps)/(1-2*D*np.finfo(np.float64).eps)
    return np.nextafter(np.sqrt(np.einsum('ij,ij->i',a,a)*(1+gamma)),np.inf)

def encode(a):
    groups=a.reshape(len(a),D//32,32)
    mx=np.max(np.abs(groups),axis=2).astype(np.float64)
    fraction,exponent=np.frexp(mx/448.)
    exponent=np.where(mx==0,0,np.where(fraction==.5,exponent-1,exponent))
    scale=np.exp2(exponent).astype(np.float32)
    code=(groups/scale[:,:,None]).astype(ml_dtypes.float8_e4m3fn)
    reconstructed=code.astype(np.float32)*scale[:,:,None]
    return reconstructed.reshape(a.shape)

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--capture',type=Path,default=Path('/home/llm-server/llm-lab/cache/hnsw-vocab/capture-v1'))
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--queries',type=int,default=64)
    args=parser.parse_args()
    if not 1<=args.queries<=128:parser.error('queries must be1..128')
    args.output.mkdir(parents=True,exist_ok=True)
    if (args.output/'summary.json').exists():parser.error('refusing reused output')
    weights=np.memmap(args.capture/'head5120.bf16',dtype=np.uint16,mode='r',shape=(V,D))
    queries=np.memmap(args.capture/'head5120.queries.f32',dtype=np.float32,mode='r').reshape(-1,D)
    selected=np.unique(np.linspace(0,len(queries)-1,args.queries,dtype=int))
    q=np.array(queries[selected],dtype=np.float64);assert np.isfinite(q).all()
    assert not np.any((np.abs(q)>0)&(np.abs(q)<np.finfo(np.float32).tiny))
    normq=upper_norm(q)
    coarse=np.empty((V,len(q)),dtype=np.float64)
    exact=np.empty_like(coarse);norm=np.empty(V);recon_norm=np.empty(V);residual=np.empty(V)
    original_hash=hashlib.sha256();before=time.monotonic()
    lib=ctypes.CDLL('/home/llm-server/ds41-adaptive-runtime/build/server/runtime/deps/llama.cpp/ggml/src/libggml-base.so')
    quant=lib.quantize_row_mxfp8_ref;quant.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int64]
    dequant=lib.dequantize_row_mxfp8;dequant.argtypes=quant.argtypes
    for first in range(0,V,1024):
        raw=np.array(weights[first:first+1024]);original_hash.update(raw.tobytes())
        w=(raw.astype(np.uint32)<<16).view(np.float32)
        assert np.isfinite(w).all()
        assert not np.any((np.abs(w)>0)&(np.abs(w)<np.finfo(np.float32).tiny))
        c=encode(w);assert np.isfinite(c).all()
        if first in (0,128000):
            # Independent existing native GGML encoder/decoder validates the
            # vectorized E4M3 cast, power-of-two scale and physical codec.
            packed=np.empty((len(w),D//256*264),dtype=np.uint8);decoded=np.empty_like(w)
            quant(w.ctypes.data,packed.ctypes.data,w.size);dequant(packed.ctypes.data,decoded.ctypes.data,w.size)
            assert np.array_equal(c,decoded),'native quantization differs'
        wd=w.astype(np.float64);cd=c.astype(np.float64);end=first+len(w)
        norm[first:end]=upper_norm(wd);recon_norm[first:end]=upper_norm(cd)
        residual[first:end]=upper_norm(wd-cd)
        coarse[first:end]=cd@q.T;exact[first:end]=wd@q.T
    # Conservative non-FMA multiply/add/reduction allowance; BF16 weights and
    # F32 activations are exact inputs. Also retain an absolute FTZ allowance.
    operations=2*D+256;u=2.**-24;gamma=operations*u/(1-operations*u)
    u64=2.**-53;gamma64=operations*u64/(1-operations*u64)
    coarse_error=(gamma+gamma64)*recon_norm[:,None]*normq
    target_error=(gamma+gamma64)*norm[:,None]*normq
    absolute_ftz=operations*np.finfo(np.float32).tiny
    residual_error=np.nextafter(residual[:,None]*normq,np.inf)
    # CPU diagnostic dominates any corresponding F32 coarse result's
    # interval endpoint: one gamma for GPU error, one for its interval radius.
    radius=2*coarse_error+target_error+residual_error+absolute_ftz
    upper=np.nextafter(coarse+radius,np.inf)
    lower=np.nextafter(coarse-radius,-np.inf)
    guaranteed_best=np.max(lower,axis=0)
    rows=[]
    recorded=np.memmap(args.capture/'head5120.logits.f32',dtype=np.float32,mode='r').reshape(-1,V)
    for column,sample in enumerate(selected):
        c=int(np.argmax(coarse[:,column]));winner=int(np.argmax(exact[:,column]));gold=int(np.argmax(recorded[sample]))
        threshold=float(np.nextafter(exact[c,column]-target_error[c,column]-absolute_ftz,-np.inf))
        retained=upper[:,column]>=threshold
        all_interval_retained=upper[:,column]>=guaranteed_best[column]
        assert retained[winner] and retained[gold]
        # Mathematical residual bound check independent of pruning counts.
        assert np.all(np.abs(exact[:,column]-coarse[:,column])<=residual_error[:,column]+gamma64*(norm+recon_norm)*normq[column]+absolute_ftz)
        # Any candidate reduction may differ from the maintained full head.
        # Certify only if the selected mathematical winner's entire F32
        # interval dominates every other retained candidate's interval.
        # Equal endpoints deliberately require fallback (stable tie semantics).
        candidate_upper=exact[:,column]+target_error[:,column]+absolute_ftz
        winner_lower=exact[winner,column]-target_error[winner,column]-absolute_ftz
        competitors=retained.copy();competitors[winner]=False
        certified=not np.any(candidate_upper[competitors]>=winner_lower)
        rows.append({'conservative_final_winner_certified':bool(certified),'sample':int(sample),'coarse_top1':c,'f64_top1':winner,'recorded_f32_top1':gold,'coarse_top1_matches_recorded':c==gold,'retained_after_one_bf16_refine':int(retained.sum()),'retained_without_any_refine':int(all_interval_retained.sum()),'bf16_refine_threshold_lower':threshold,'coarse_top1_score':float(coarse[c,column]),'max_residual_radius':float(residual_error[:,column].max())})
    def stats(key):
        x=np.array([r[key]for r in rows]);return {'min':int(x.min()),'median':float(np.median(x)),'p90':float(np.percentile(x,90)),'max':int(x.max())}
    summary={'scope':'CPU candidate-count screen on actual recorded target-head vectors; not a GPU performance or implemented numerical certificate claim','format':'native GGML MXFP8 E4M3/E8M0 per32, 264bytes/256','head_sha256':original_hash.hexdigest(),'vocab':V,'dimension':D,'queries':len(rows),'query_indices':selected.tolist(),'gamma_f32':gamma,'error_operations_bound':operations,'f32_ftz_absolute_allowance':float(absolute_ftz),'final_certified_count':sum(r['conservative_final_winner_certified'] for r in rows),'final_full_head_fallback_count':sum(not r['conservative_final_winner_certified'] for r in rows),'coarse_refine':stats('retained_after_one_bf16_refine'),'coarse_interval_only':stats('retained_without_any_refine'),'native_codec_checked_chunks':2,'wall_s':time.monotonic()-before,'rows':rows}
    (args.output/'summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps({k:v for k,v in summary.items()if k!='rows'},indent=2))

if __name__=='__main__':main()
