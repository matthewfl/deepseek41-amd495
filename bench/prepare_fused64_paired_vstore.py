#!/usr/bin/env python3
"""Compile-only paired V-transpose stores in the current fused64 attention."""
import argparse,collections,hashlib,json,pathlib,subprocess,time
ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--output',required=True,type=pathlib.Path);ap.add_argument('--compile',action='store_true');a=ap.parse_args();r=pathlib.Path(__file__).resolve().parents[1];p=a.output.resolve();p.mkdir(exist_ok=False)
original=r/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn-ds41-fused64.cuh';s=original.read_text();start=s.index('__global__ __launch_bounds__(512,1) void kernel');end=s.index('\n__global__ void inverse_rope',start);kernel=s[start:end]
old='''          s_vt[(vd + 2 * e) * kPV + vkey] = static_cast<uint16_t>(w[e] & 0xffffu);
          s_vt[(vd + 2 * e + 1) * kPV + vkey] = static_cast<uint16_t>(w[e] >> 16);'''
new='''          // Adjacent lanes own adjacent keys and the same dimension pair.
          // Exchange bits through DPP, then each lane writes one key pair.
          const uint32_t peer=uint32_t(xor_shuffle_b32(int(w[e]),1));
          const uint32_t packed=__builtin_amdgcn_perm(peer,w[e],vt_selector);
          *reinterpret_cast<uint32_t*>(s_vt+(vd+2*e+(tid&1))*kPV+(vkey&~1))=packed;''';assert kernel.count(old)==1;kernel=kernel.replace(old,new)
kernel=kernel.replace('  constexpr int kChunks =', '  const uint32_t vt_selector=(tid&1)?0x03020706u:0x05040100u;\n  constexpr int kChunks =',1)
(p/'original.cuh').write_text(s);(p/'candidate.cu').write_text('#include "original.cuh"\nnamespace ds41_prefill_paired_vstore {\nusing namespace ds41_fused64_detail;\n'+kernel+'\n}\n')
# Reconstruct the complete [512 dimensions,16 keys] tile with independently
# tagged 16-bit source words, including the odd/even writer ownership.
seen=collections.Counter()
for ch in range(1024):
 key=ch%16;vd=(ch//16)*8;peerkey=key^1
 for e in range(4):
  def word(k):return ((vd+2*e)*16+k)|(((vd+2*e+1)*16+k)<<16)
  mine,peer=word(key),word(peerkey);selector=0x03020706 if key&1 else 0x05040100
  table=mine.to_bytes(4,'little')+peer.to_bytes(4,'little');packed=int.from_bytes(bytes(table[(selector>>(8*j))&255]for j in range(4)),'little')
  dim=vd+2*e+(key&1);k0=key&~1;assert packed&65535==dim*16+k0 and packed>>16==dim*16+k0+1
  assert ((dim*24+k0)*2)%4==0
  seen[dim,k0]+=1;seen[dim,k0+1]+=1
assert len(seen)==512*16 and set(seen.values())=={1}
proof={'complete_V_tile_halfwords':len(seen),'unique_writers':True,'paired_word_alignment':True,'all_keys_and_dimensions_bit_exact':True,'same_source_fetch_and_validity':True,'same_LDS_layout_and_attention_arithmetic':True,'scope':'integer ownership/byte selection only; GPU DPP lowering, guards and complete output still require qualification'}
(p/'geometry-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
cmd=['/opt/rocm/bin/hipcc','-O3','-std=c++17','--offload-arch=gfx1151','--genco','--save-temps=obj',str(p/'candidate.cu'),'-o',str(p/'kernel.hsaco')]
plan={'compile':cmd,'cwd':str(p),'GPU_execution':False,'source_sha256':hashlib.sha256(original.read_bytes()).hexdigest(),'candidate_sha256':hashlib.sha256((p/'candidate.cu').read_bytes()).hexdigest(),'upstream_lead':'https://github.com/Luce-Org/lucebox/commit/245801f0a226bfca08641bb568c38234b85a1344','adaptation':'current transposed F16 V tile uses pair writes instead of scalar half writes; existing MIT DPP helper, not upstream Q8/F16 quantization changes','gates':['Unchanged57632B LDS, private/spills0, logicalVGPR<=192 and encoded<=current192; same16staticWMMA.','Emitted DPP peer exchange and32-bit stores; no new LDS shuffle/completion path or global owner.','Original full fused64 F32 outputs bitexact across full/partial/invalid/empty key selections, both Q layouts and histories; guards/immutables and FP64 oracle.','After all numerics pass, >=1.20x complete matched consumer or whole-attention gain in both ABBA rounds before integration; no geometry/layout/precision sweep.'],'production_modified':False}
(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(p,flush=True)
if a.compile:
 t=time.monotonic()
 with(p/'compile.log').open('w')as log:res=subprocess.run(cmd,cwd=p,stdout=log,stderr=subprocess.STDOUT,timeout=90)
 (p/'compile-result.json').write_text(json.dumps({'exit':res.returncode,'seconds':time.monotonic()-t,'GPU_execution':False},indent=2)+'\n');raise SystemExit(res.returncode)
