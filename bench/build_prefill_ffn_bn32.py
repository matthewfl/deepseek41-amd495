#!/usr/bin/env python3
"""Build ONE private bulk-FFN BN32 geometry using current paired backend objects."""
import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import shutil

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--build',type=Path,required=True)
p.add_argument('--baseline-lib',type=Path,required=True)
p.add_argument('--output',type=Path,required=True)
p.add_argument('--prepare-only',action='store_true',help='Write private source only, no compiler/linker or library copies')
p.add_argument('--geometry',choices=['bn32','native-big','native-split','bn256'],default='bn32')
a=p.parse_args();build=a.build.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
commands=json.loads((build/'compile_commands.json').read_text())
entry=next(c for c in commands if c['file'].endswith('/mmb.cu'))
source=Path(entry['file']);cuda=source.parent
header=(cuda/'mmb-ds41-bulk.cuh').read_text()
if a.geometry=='bn32':
 changes=[('w.small_tiles, 128, 64, threshold','w.small_tiles, 128, 32, threshold'),
  ('const dim3 big_dim(', 'const dim3 compact_small_inter((inter + 127) / 128, w.small_tiles);\n    const dim3 big_dim('),
  ('mmb_routed_glu_kernel<64,64,16,32,IQ2,true><<<small_inter','mmb_routed_glu_kernel<128,32,16,32,IQ2,true><<<compact_small_inter'),
  ('mmb_routed_kernel<128,64,32,32,Q2>','mmb_routed_kernel<128,32,16,32,Q2>'),
  ('ds41_bulk_native_project<P,64,16,32>','ds41_bulk_native_project<P,32,16,16>'),
  ('ds41_bulk_native_gate_up<64,16,32>','ds41_bulk_native_gate_up<32,16,16>')]
elif a.geometry=='native-big':
 changes=[('template <int BN, int WTM, int WTN>\n__global__ void __launch_bounds__(MMB_NT, 2) ds41_bulk_native_gate_up(',
           'template <int BM, int BN, int WTM, int WTN>\n__global__ void __launch_bounds__(MMB_NT, 2) ds41_bulk_native_gate_up('),
  ('int M, int K, int experts, float limit) {\n    constexpr int BM = 64;',
   'int M, int K, int experts, float limit) {'),
  ('ds41_bulk_native_gate_up<128,32,32><<<big_inter',
   'const dim3 native_paired_big((inter + 127) / 128, w.big_tiles);\n    ds41_bulk_native_gate_up<128,128,32,64><<<native_paired_big'),
  ('ds41_bulk_native_gate_up<64,16,32><<<small_inter',
   'ds41_bulk_native_gate_up<64,64,16,32><<<small_inter')]
elif a.geometry=='native-split':
 old_start=header.index('    ds41_bulk_native_gate_up<128,32,32><<<big_inter')
 old_end=header.index('    ds41_bulk_native_hidden<<<',old_start)
 original=header[old_start:old_end]
 replacement="""    // Private diagnostic only: additional src5 storage is supplied by the fixture.
    GGML_ASSERT(ggml_nbytes(op->src[5]) >= w.bytes + size_t(2)*rows*inter*sizeof(float));
    auto *gate_tmp = reinterpret_cast<float *>(scratch + w.bytes);
    auto *up_tmp = gate_tmp + size_t(rows)*inter;
    DS41_NATIVE_PROJECT(0,native,gate_tmp,inter,dim,big_inter,small_inter,ids_src);
    DS41_NATIVE_PROJECT(1,native,up_tmp,inter,dim,big_inter,small_inter,ids_src);
    ds41_bulk_native_split_activation<<<(rows*inter+255)/256,256,0,stream>>>(
        gate_tmp,up_tmp,hidden,routing,ids,formats,rows,inter,experts,limit);
"""
 activation="""__global__ void ds41_bulk_native_split_activation(const float *gate_input,
        const float *up_input,uint16_t *hidden,const float *routing,const int32_t *ids,
        const uint8_t *formats,int rows,int inter,int experts,float limit) {
    const size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;
    if(i>=size_t(rows)*inter)return;
    const int row=i/inter,expert=ids[row];
    if(expert<0||expert>=experts||formats[expert]!=4)return;
    const float g=ds41_bulk_bf16(q4x_f2bf(gate_input[i]));
    const float u=ds41_bulk_bf16(q4x_f2bf(up_input[i]));
    const float gate=fminf(g,limit);
    const float up=fminf(fmaxf(u,-limit),limit);
    hidden[i]=q4x_f2bf((gate/(1.f+expf(-gate)))*up*routing[row]);
}

"""
 changes=[(original,replacement),('__global__ void ds41_bulk_native_hidden(',activation+'__global__ void ds41_bulk_native_hidden(')]
else:
 changes=[('w.small_tiles, 128, 64, threshold','w.small_tiles, 256, 64, 129'),
  ('const dim3 paired_big((inter + 127) / 128, w.big_tiles);','const dim3 paired_big((inter + 63) / 64, w.big_tiles);'),
  ('mmb_routed_glu_kernel<128,128,32,64,IQ2,true>','mmb_routed_glu_kernel<64,256,32,64,IQ2,true>'),
  ('mmb_routed_glu_kernel<64,128,32,32,IQ2,true>','mmb_routed_glu_kernel<64,256,32,64,IQ2,true>'),
  ('ds41_bulk_native_project<P,128,32,32>','ds41_bulk_native_project<P,256,32,64>'),
  ('template <int BN, int WTM, int WTN>\n__global__ void __launch_bounds__(MMB_NT, 2) ds41_bulk_native_gate_up(',
   'template <int BM, int BN, int WTM, int WTN>\n__global__ void __launch_bounds__(MMB_NT, 2) ds41_bulk_native_gate_up('),
  ('int M, int K, int experts, float limit) {\n    constexpr int BM = 64;',
   'int M, int K, int experts, float limit) {'),
  ('ds41_bulk_native_gate_up<128,32,32><<<big_inter',
   'const dim3 native_big_inter((inter + 31) / 32,w.big_tiles);\n    ds41_bulk_native_gate_up<32,256,16,64><<<native_big_inter'),
  ('ds41_bulk_native_gate_up<64,16,32><<<small_inter','ds41_bulk_native_gate_up<64,64,16,32><<<small_inter'),
  ('const dim3 compact_big_dim((dim + 127) / 128, w.big_tiles);','const dim3 compact_big_dim((dim + 63) / 64, w.big_tiles);'),
  ('mmb_routed_kernel<128,128,32,64,Q2>','mmb_routed_kernel<64,256,32,64,Q2>')]
for old,new in changes:
 assert header.count(old)==1,(old,header.count(old))
 header=header.replace(old,new)
variant_header=out/('mmb-ds41-bulk-'+a.geometry+'.cuh');variant_header.write_text(header)
variant_source=out/('mmb-'+a.geometry+'.cu');text=source.read_text();assert text.count('#include "mmb-ds41-bulk.cuh"')==1
if a.geometry=='bn256':
 # Preserve existing paired scheduling for the one new equal-accumulator tile.
 assert text.count('DS4 && BM==128')==3
 assert text.count('DS4 && BM == 128')==1
 text=text.replace('DS4 && BM==128','DS4 && (BM==128 || (BM==64 && BN==256))')
 text=text.replace('DS4 && BM == 128','DS4 && (BM == 128 || (BM == 64 && BN == 256))')
variant_source.write_text(text.replace('#include "mmb-ds41-bulk.cuh"','#include "'+str(variant_header)+'"'))
if a.prepare_only:
 print('Private source ready:',variant_source)
 raise SystemExit(0)
compile=shlex.split(entry['command']);
required=['-DDS41_MMB_IQ2_PREFETCH','-DDS41_MMB_PAIRED_BM128','-DDS41_MMB_PAIRED_K16_LOOP','-DDS41_MMB_PAIRED_SHORT_A','-DDS41_MMB_Q2_PREFETCH']
assert all(flag in compile for flag in required), 'Expected all five qualified DS41 flags'
obj=out/('mmb-'+a.geometry+'.o');old_obj=compile[compile.index('-o')+1]
compile[compile.index('-o')+1]=str(obj);compile[compile.index(str(source))]=str(variant_source);compile+=['-I'+str(cuda)]
# Querying Ninja commands does not execute or modify the main build.
target='runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0.9.11'
line=subprocess.check_output(['ninja','-C',str(build),'-t','commands',target],text=True).strip().splitlines()[-1]
assert line.startswith(': && ') and line.endswith(' && :')
link=shlex.split(line[5:-5]);index=link.index(old_obj);link[index]=str(obj)
lib=out/'lib';hiplib=lib/'ggml-hip';hiplib.mkdir(parents=True,exist_ok=True)
for f in a.baseline_lib.resolve().glob('libggml*.so*'):
 dest=lib/f.name
 if dest.exists() or dest.is_symlink():dest.unlink()
 if f.is_symlink():dest.symlink_to(f.readlink())
 else:shutil.copy2(f,dest)
variant=hiplib/'libggml-hip.so.0.9.11';link[link.index('-o')+1]=str(variant)
manifest={'scope':'private single geometry, no main mutation or GPU execution','geometry':a.geometry,
 'baseline_source':str(source),'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
 'header_sha256':hashlib.sha256((cuda/'mmb-ds41-bulk.cuh').read_bytes()).hexdigest(),
 'variant_source_sha256':hashlib.sha256(variant_source.read_bytes()).hexdigest(),
 'variant_header_sha256':hashlib.sha256(variant_header.read_bytes()).hexdigest(),
 'paired_fastpath_extension':a.geometry=='bn256',
 'changes':changes,'compile':compile,'link':link,'cwd':str(build)}
(out/'build.json').write_text(json.dumps(manifest,indent=2)+'\n')
with (out/'compile.log').open('w') as log:subprocess.run(compile,cwd=entry['directory'],stdout=log,stderr=subprocess.STDOUT,check=True)
with (out/'link.log').open('w') as log:subprocess.run(link,cwd=build,stdout=log,stderr=subprocess.STDOUT,check=True)
for name in ['libggml-hip.so','libggml-hip.so.0']:
 dest=hiplib/name
 if dest.exists() or dest.is_symlink():dest.unlink()
 dest.symlink_to(variant.name)
manifest['variant_sha256']=hashlib.sha256(variant.read_bytes()).hexdigest();manifest['object_sha256']=hashlib.sha256(obj.read_bytes()).hexdigest()
(out/'build.json').write_text(json.dumps(manifest,indent=2)+'\n')
print('Private variant ready:',lib)
