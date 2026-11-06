#!/usr/bin/env python3
"""Generate one pinned libstrix-derived DS41 compile/resource probe. No GPU."""
import argparse,pathlib,json,hashlib,subprocess
p=argparse.ArgumentParser();p.add_argument('--external',type=pathlib.Path,default=pathlib.Path('/home/llm-server/.cache/ds41-external/libstrix'));p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--compile',action='store_true');p.add_argument('--pv-schedule-fence',action='store_true');p.add_argument('--qk-schedule-fence',action='store_true');p.add_argument('--packet-key-first',action='store_true');p.add_argument('--single-query',action='store_true');a=p.parse_args();a.pv_schedule_fence|=a.single_query;a.qk_schedule_fence|=a.single_query;a.packet_key_first|=a.single_query;a.output.mkdir(parents=True,exist_ok=False)
assert subprocess.check_output(['git','-C',str(a.external),'rev-parse','HEAD'],text=True).strip()=='ecdd961291f8bc15ff62d239afd409ef3d42713c'
s=(a.external/'csrc/attn/qsa_union_bf16.hip').read_text();start=s.index('template <int D, int G, int BN, int ROWS, typename XT, bool F16 = false>');end=s.index('\n}  // namespace',start);s=s[start:end]
start=s.index('    uint16_t* __restrict__ out');s='extern "C" __global__ __launch_bounds__(512,1) void ds41_fused_union_probe(\n'+s[start:]
s=s.replace('uint16_t* __restrict__ out','float* __restrict__ out',1).replace('int kv_width) {','int kv_width, const float* sinks) {\n  constexpr int D=512,BN=16,ROWS=2;constexpr bool F16=true;using XT=float;')
s=s.replace('constexpr int HG = G / 4;','constexpr int HG = 4;').replace('constexpr int HPB = HG * (ROWS / 4);','constexpr int HPB = 4;')
s=s.replace('const int r = 4 * (pair / HG) + (lo >> 2);','const int r = lo >> 3;').replace('const int h = kvh * G + (pair % HG) * 4 + (lo & 3);','const int h = kvh * 32 + pair * 8 + (lo & 7);')
begin=s.index('      if constexpr (F16) {');finish=s.index('\n    }\n  }\n  f32x8 o_acc',begin);s=s[:begin]+s[finish:]
s=s.replace('float m_run = -INFINITY, l_run = 0.f;','float m_run = sinks[h] * 1.4426950408889634f, l_run = 1.f;')
s=s.replace('uint4 rk[kLoads], rv[kLoads];','uint4 rk[kLoads];')
begin=s.index('        if (vi < n_keys) {');finish=s.index('\n      }\n      rk[i]',begin);s=s[:begin]+s[finish:]
s=s.replace('int64_t(t) * kv_width + kvh * 256 + kd','int64_t(t) * kv_width + kd')
s=s.replace('      rv[i] = xv;','').replace('const int vkey = ch % BN, vd = (ch / BN) * 8;','const int vkey = kkey, vd = kd;').replace('rv[i].x, rv[i].y, rv[i].z, rv[i].w','rk[i].x, rk[i].y, rk[i].z, rk[i].w')
s=s.replace('uint16_t* orow = out','float* orow = out').replace('static_cast<uint16_t>(pack_bf16x2(o_acc[dt][e] * inv, 0.f) & 0xffffu)','o_acc[dt][e] * inv')
# No upstream GQA addressing or BF16 arithmetic survives the compiled path.
s=s.replace('s[j] = F16 ? wmma_f16(kf, qf[kk], s[j]) : wmma_bf16(kf, qf[kk], s[j]);','s[j] = wmma_f16(kf, qf[kk], s[j]);')
s=s.replace('o_acc[dt] = F16 ? wmma_f16(vf, pf, o_acc[dt]) : wmma_bf16(vf, pf, o_acc[dt]);','o_acc[dt] = wmma_f16(vf, pf, o_acc[dt]);')
s=s.replace('// Column lo: row 4 * (pair / HG) + lo / 4 of the group, head lo % 4 of\n  // head group pair % HG.', '// Column lo: query lo/8, head pair*8+lo%8, plus block head-half32.\n  // Both head-half CTAs read exactly the same shared latent KV rows.')
s=s.replace('// fp16 cross-wave', '// F32 cross-wave')
s=s.replace('    const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc,','    const uint16_t* __restrict__ kc, const uint16_t* __restrict__ vc, // vc unused legacy ABI; shared kc populates both LDS views')
if a.pv_schedule_fence:
 needle='o_acc[dt] = wmma_f16(vf, pf, o_acc[dt]);'
 assert needle in s;s=s.replace(needle,needle+'\n        __builtin_amdgcn_sched_barrier(0); // Compiler schedule fence, not a CTA barrier.')
if a.qk_schedule_fence:
 needle='s[j] = wmma_f16(kf, qf[kk], s[j]);'
 assert needle in s;s=s.replace(needle,needle+'\n        __builtin_amdgcn_sched_barrier(0); // Same scoped-fragment scheduling gate for QK.')
if a.packet_key_first:
 old='const int koff = ch / (D / 8), kd = (ch % (D / 8)) * 8;'
 assert old in s;s=s.replace(old,'const int koff = ch % BN, kd = (ch / BN) * 8;')
 old='const int kkey = ch / (D / 8), kd = (ch % (D / 8)) * 8;'
 assert old in s;s=s.replace(old,'const int kkey = ch % BN, kd = (ch / BN) * 8;')
if a.single_query:
 s=s.replace('D=512,BN=16,ROWS=2','D=512,BN=16,ROWS=1')
 s=s.replace('const int r = lo >> 3;','const int r = 0;')
 s=s.replace('const int h = kvh * 32 + pair * 8 + (lo & 7);','const int h = pair * 16 + lo;')
 s=s.replace('const int n_keys = ulen[group];','const int raw_first=bt[group*4],raw_count=max(0,bt[group*4+1]-raw_first+1);\n  const int n_keys = raw_count + ulen[group];')
 s=s.replace('const int t = guni[ki];','const int t = ki<raw_count ? raw_first+ki : guni[ki-raw_count];')
 s=s.replace('  __shared__ uint16_t s_mem[BN];','')
 s=s.replace('          if (kd == 0) xm = gmem[ki];','')
 s=s.replace('        if (kd == 0) s_mem[kkey] = rm[i];','')
 s=s.replace('row_ok && k0 + kloc < n_keys && ((s_mem[kloc] >> r) & 1u)','row_ok && k0 + kloc < n_keys')
 s=s.replace('// Column lo: query lo/8, head pair*8+lo%8, plus block head-half32.','// Single query, column lo is head pair*16+lo; all64 heads in one CTA.')
common=a.external/'csrc/strix_common.h';source=a.output/'probe.cu';source.write_text('// SPDX-License-Identifier: MIT\n// Derived from pinned libstrix; see accompanying LICENSE/plan. DS41 private probe.\n#include "'+str(common)+'"\nusing namespace strix;\n'+s+'\n')
(a.output/'LICENSE').write_text((a.external/'LICENSE').read_text())
cmd=['/opt/rocm/bin/hipcc','-O3','-std=c++17','--offload-arch=gfx1151','-c',str(source),'-o',str(a.output/'probe.o')]
(a.output/'plan.json').write_text(json.dumps({'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'external_sha':'ecdd961291f8bc15ff62d239afd409ef3d42713c','compile':cmd,'contract':'F16packedQ/KV/P,F32partials/scores/max/den/output;singlelatentpacketforKandV;group2xH32;noresourceclamps;512threads','launch':'grid(2,groups),block512;union IDs encodeexactraw/compressedphysicalrowmembership;F32sinks;scale_log2=log2(e)/sqrt512','gate':'VGPRallocation<=192physical,LDS<=65536,private/spills/actualscratch0;noGPUbeforegate','limits':'compileprobe only;inverseRoPE remains outside this rawcontextkernel;packedQ must use existingRoPE/F16boundary'},indent=2)+'\n')
if a.compile:
 with (a.output/'compile.log').open('w') as f:subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=120)
print(a.output/'plan.json')
