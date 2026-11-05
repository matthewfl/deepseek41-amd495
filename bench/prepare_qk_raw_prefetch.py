#!/usr/bin/env python3
"""Source-only private QK double buffer; no compiler or GPU invocation."""
import argparse,pathlib,hashlib,json
p=argparse.ArgumentParser();p.add_argument('--source-root',type=pathlib.Path,default=pathlib.Path('/home/llm-server/ds41-adaptive-runtime'));p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
s=(a.source_root/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn-ds41-two-pass.cuh').read_text();start=s.index('__global__ void qk_tiled(');end=s.index('__global__ void pv_tiled(',start);old=s[start:end]
lo=old.index(' for(int slice=0;slice<D;slice+=64){');hi=old.index('  __syncthreads();',lo)
prefix=[' // Named raw packets deliberately avoid runtime-indexed private arrays.']
for j in range(4):
 prefix += [f' const int packet{j}=tid+{j*128},row{j}=packet{j}/8,dim{j}=(packet{j}%8)*8;',f' const int selected{j}=selected_row(token,base+row{j},b,ids,counts);',f' uint4 q{j}=*reinterpret_cast<const uint4*>(packed+(size_t(row{j})*tokens+token)*D+dim{j});',f' uint4 k{j}=(selected{j}>=0&&selected{j}<nkv)?*reinterpret_cast<const uint4*>(kv+size_t(selected{j})*D+dim{j}):uint4{{}};']
prefix += [' for(int slice=0;slice<D;slice+=64){']
for j in range(4):prefix += [f'  *reinterpret_cast<uint4*>(query+row{j}*TILE_LD+dim{j})=q{j};',f'  *reinterpret_cast<uint4*>(keys+row{j}*TILE_LD+dim{j})=k{j};']
prefix += ['  __syncthreads();','  // All current LDS stores are complete. Overlap next raw loads with current MMA.','  if(slice+64<D){']
for j in range(4):prefix += [f'   q{j}=*reinterpret_cast<const uint4*>(packed+(size_t(row{j})*tokens+token)*D+slice+64+dim{j});',f'   k{j}=(selected{j}>=0&&selected{j}<nkv)?*reinterpret_cast<const uint4*>(kv+size_t(selected{j})*D+slice+64+dim{j}):uint4{{}};']
prefix += ['  }']
new=old[:lo]+'\n'.join(prefix)+'\n'+old[hi+len('  __syncthreads();\n'):]
assert new.count('mma(acc[i][j],k[j],q[i])')==1
# Existing final barrier remains: no next-slice LDS overwrite before all readers finish.
assert new.count('__syncthreads();')==2
assert 'uint4 q0=' in new and 'uint4 k3=' in new and 'slice+64<D' in new
out=s[:start]+new+s[end:];a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(out)
a.output.with_suffix('.json').write_text(json.dumps({'baseline_sha256':hashlib.sha256(s.encode()).hexdigest(),'candidate_sha256':hashlib.sha256(out.encode()).hexdigest(),'changed_function':'qk_tiled','source_only':True,'slices':8,'packets_per_thread_per_slice':{'query':4,'keys':4},'nominal_raw_packet_vgprs':32,'extra_selected_row_ints':4,'lds_bytes_unchanged':18432},indent=2)+'\n')
print(a.output)
