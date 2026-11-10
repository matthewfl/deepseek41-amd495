#!/usr/bin/env python3
"""One isolated current-helper cooperative magnitude probe; compile only, never GPU."""
import argparse, collections, hashlib, json, os, pathlib, shlex, shutil, subprocess, time

ap = argparse.ArgumentParser()
ap.add_argument('--compile', action='store_true')
args = ap.parse_args()
repo = pathlib.Path(__file__).resolve().parents[1]
main = pathlib.Path('/home/llm-server/ds41-adaptive-runtime')
cache = pathlib.Path.home()/'.cache/ds41-runs'
out = cache/'iq2-cooperative-magnitudes-v6'
out.mkdir(exist_ok=False)
sha = lambda p: hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
srcdir = main/'runtime/deps/llama.cpp/ggml/src/ggml-cuda'
original = (srcdir/'mmb.cu').read_text()
a = original.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,')
b = original.index('\ntemplate <', a+10)
helper = original[a:b].replace('void mmb_tile_gemm_glu(', 'void cooperative_mag_tile_gemm_glu(', 1)
assert 'MMB_LDS_STRIDE = MMB_BK + 8' in original
publish = '''
    auto publish_magnitudes = [&]() {
        if constexpr (IQ2_SELECTOR) {
            static_assert(MMB_BK==64 && MMB_LDS_STRIDE==72 && BM==128 && IQ2_ROWS==4);
            const int ir=(tid>>1)&3, mr=tid/8+32*ir;
            const uint32_t sel01=(ir&1)?0x07060504u:0x03020100u;
            const uint32_t sel23=(ir&2)?0x07060504u:0x03020100u;
            const uint32_t glo=__builtin_amdgcn_perm(iq2_g[1].y,iq2_g[0].y,sel01);
            const uint32_t ghi=__builtin_amdgcn_perm(iq2_g[3].y,iq2_g[2].y,sel01);
            const uint32_t gh=__builtin_amdgcn_perm(ghi,glo,sel23);
            const uint32_t ulo=__builtin_amdgcn_perm(iq2_u[1].y,iq2_u[0].y,sel01);
            const uint32_t uhi=__builtin_amdgcn_perm(iq2_u[3].y,iq2_u[2].y,sel01);
            const uint32_t uh=__builtin_amdgcn_perm(uhi,ulo,sel23);
            const uint16_t gb=ir==0?__builtin_bit_cast(uint16_t,iq2_gd[0]):ir==1?__builtin_bit_cast(uint16_t,iq2_gd[1]):ir==2?__builtin_bit_cast(uint16_t,iq2_gd[2]):__builtin_bit_cast(uint16_t,iq2_gd[3]);
            const uint16_t ub=ir==0?__builtin_bit_cast(uint16_t,iq2_ud[0]):ir==1?__builtin_bit_cast(uint16_t,iq2_ud[1]):ir==2?__builtin_bit_cast(uint16_t,iq2_ud[2]):__builtin_bit_cast(uint16_t,iq2_ud[3]);
            const half gd=__builtin_bit_cast(half,gb),ud=__builtin_bit_cast(half,ub);
            auto publish=[&](uint32_t h,half s,uint16_t *tile) {
                const float d=float(s)*(0.5f+(h>>28))*0.25f;
                const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16);
                const uint16_t hi=q4x_f2bf(d*43.f);
                uint16_t *p=tile+mr*MMB_LDS_STRIDE+64+4*(tid&1);
                *reinterpret_cast<uint2*>(p)=make_uint2(lo,uint32_t(hi));
            };
            publish(gh,gd,Ag);publish(uh,ud,Au);
        }
    };
'''
needle = '    auto load_regs = [&](const int ks) {\n        weight_ks = ks;'
assert helper.count(needle)==1
helper = helper.replace(needle, publish+needle)
old = '''                    if constexpr (IQ2_SELECTOR) {
                        if ((ks & 3) == 0) { iq2_gd[i]=g->d; iq2_ud[i]=u->d; }
                    } else { iq2_gd[i]=g->d; iq2_ud[i]=u->d; }'''
assert helper.count(old)==1
# Retain the exact original four-slot cached scales and raw packet loads.
old = '''                    if constexpr (IQ2_SELECTOR) {
                        if ((ks & 3) == 0) { iq2_gd[i]=iq2_ud[i]=half(0); }
                    } else { iq2_gd[i]=iq2_ud[i]=half(0); }'''
assert helper.count(old)==1
# Retain the exact original invalid-row cached-scale behavior.
old = '''                            const float d=float(scale)*(0.5f+(q.y>>28))*0.25f;
                            const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16);
                            const uint32_t hi=uint32_t(q4x_f2bf(d*43.f));'''
new = '''                            const uint16_t *mp=dst+row*MMB_LDS_STRIDE+64+4*(tid&1);
                            const uint2 mag=*reinterpret_cast<const uint2*>(mp);
                            const uint32_t lo=mag.x, hi=mag.y;'''
assert helper.count(old)==1
helper = helper.replace(old,new)
# Unused scale argument must not read an uninitialized cached half.
helper = helper.replace('decode(iq2_g[i],iq2_gd[i],Ag);decode(iq2_u[i],iq2_ud[i],Au);',
                        'decode(iq2_g[i],half(0),Ag);decode(iq2_u[i],half(0),Au);')
needle='    load_regs(0); store_lds(); __syncthreads();'
assert helper.count(needle)==1
helper=helper.replace(needle,'    load_regs(0); publish_magnitudes(); if constexpr(IQ2_SELECTOR) __syncthreads(); store_lds(); __syncthreads();')
needle='''        __syncthreads();
        if (ks + 1 < nks) store_lds();'''
assert helper.count(needle)==1
helper=helper.replace(needle,'''        if (ks + 1 < nks) publish_magnitudes();
        __syncthreads();
        if (ks + 1 < nks) store_lds();''')
# Exact current production wrapper/guards, with only helper/name substitution.
a=original.index('template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DS4 = false>\n__global__', original.index('// Keep canonical wrapper'))
b=original.index('// F32 x F32 -> F32 GEMM',a)
wrapper=original[a:b].replace('mmb_iq2_selector_routed_glu_kernel','cooperative_mag_gu').replace('mmb_tile_gemm_glu<','cooperative_mag_tile_gemm_glu<')
access='''
const void *ds41_selector_codebook_function(){return (const void*)cooperative_mag_gu<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true>;}
hipError_t ds41_selector_codebook_launch(const uint8_t*g,const uint8_t*u,size_t eb,const uint16_t*x,float*out,uint16_t*hidden,bool sf,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,int descriptors,float limit){
 cooperative_mag_gu<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<dim3((M+127)/128,descriptors),256>>>(g,u,nullptr,nullptr,eb,x,out,hidden,sf,src,dst,bounds,desc,M,K,limit);return hipGetLastError();
}
'''
# Retain the independently CPU-decoded BF16 reference from the qualified fixture.
base=original[:original.index('// F32 x F32 -> F32 GEMM')]+'\n} // namespace\n#endif\n'
needle='        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {'
assert base.count(needle)==1
base=base.replace(needle,'''        } else if constexpr(WTYPE==2){
            for(int i=threadIdx.x;i<BM*8;i+=blockDim.x){
                const int row=i/8,col=(i%8)*8;const size_t off=size_t(row)*K+size_t(weight_ks)*64+col;
                *(uint4*)(Ag+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wg+off*2):make_uint4(0,0,0,0);
                *(uint4*)(Au+row*MMB_LDS_STRIDE+col)=row<a_rows?*(const uint4*)(Wu+off*2):make_uint4(0,0,0,0);
            }
        } else if constexpr (WTYPE != 0 && WTYPE != 32 + GGML_TYPE_Q4_K) {''')
fixture_origin=cache/'iq2-selector-codebook-gu-v2/fixture.inc'
varying_origin=cache/'iq2-selector-scale-reuse-varying-v2/fixture.inc'
h=fixture_origin.read_text();varying=varying_origin.read_text()
start=' std::vector<uint8_t> qg(qb*E)';end=' Allocation g(qb*E)'
h=h[:h.index(start)]+varying[varying.index(start):varying.index(end)]+h[h.index(end):]
h=h.replace('mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true>',
            'mmb_iq2_selector_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true>')
(out/'fixture.inc').write_text(h)
(out/'probe.cu').write_text(base+'\n'+helper+'\n'+wrapper+access+'\n#include "'+str(out/'fixture.inc')+'"\n')
# Exhaustive geometry ownership proof, including aligned32+16-bit slots and epoch order.
owners=collections.Counter((t//8+32*((t>>1)&3),t%2) for t in range(256));assert len(owners)==256 and set(owners.values())=={1}
padding=set()
for row,ib in owners:
    loc=row*72+64+4*ib
    assert (loc*2)%8==0
    for j in range(4):
        assert (loc+j)%72>=64 and loc+j not in padding; padding.add(loc+j)
for row in range(128):
    for kk in range(0,64,16):
        for j in range(16): assert row*72+kk+j not in padding
proof={'groups_per_matrix':256,'matrices':2,'padding_half_slots_used_per_matrix':len(padding),
       'padding_half_slots_available_per_matrix':128*8,'unique_writer':True,'WMMA_overlap':False,
       'aligned_64bit_uint2_lo_hi_zeroextended':True,'consumer_four_lanes_per_group':True,
       'epochs':'original seed rawload; select existing slots/publish; EXTRA barrier; decode; existing barrier; original next rawload; currentWMMA; select existing slots/publish next magnitudes; existing postmath barrier; decode next; existing barrier',
       'source_rounds_per_wave_K64':{'baseline':24,'candidate':6},
       'new_traffic_per_CTA_K64':'ZERO additional global/header/scaleloads; original rawpayload and8cachedhalfscales retained; padding writes4096B and reads16384B via uint2; source bytes, not DDR',
       'dependency_tradeoff':'NO extra producerraw/header/scalecaches; three registerpermutes perrole consume all four existing iq2_g/u[0..3].y headers; halfscales use scalarbitpattern selects. Created after currentWMMA; no dynamicarrayindex; select/formation/publication before existingpostMMAbarrier. Inspect optimizedIR and actualISA for arraymaterialization/spills/waits.',
       'GPU_executed':False}
(out/'source-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
entry=next(x for x in json.loads((main/'build/server/compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'))
cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(out/'probe.o');cmd[cmd.index(entry['file'])]=str(out/'probe.cu');cmd+=['-I'+str(srcdir),'-save-temps=obj']
libdir=cache/'umc-children-v1/lib'
if not libdir.exists(): libdir=cache/'adjacent-hist-ffn-v1/lib'
pins={}
for name in ['libggml-base.so.0','libggml-hip.so.0']:
    p=libdir/name;assert p.exists();shutil.copyfile(p.resolve(),out/name);pins[str(out/name)]=sha(out/name)
assert pins[str(out/'libggml-hip.so.0')]=='02bcab3fbd4aaf120c1c37671a86a0238f11869e8fd08514f091f8cc09ed438c'
link=[cmd[0],'--offload-arch=gfx1151',str(out/'probe.o'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'fixture')]
plan={'compile':cmd,'link':link,'cwd':entry['directory'],'sources':{str(srcdir/'mmb.cu'):sha(srcdir/'mmb.cu'),str(srcdir/'mmb-iq2-selector-tables.cuh'):sha(srcdir/'mmb-iq2-selector-tables.cuh')},
      'fixture_origin':{str(fixture_origin):sha(fixture_origin),str(varying_origin):sha(varying_origin)},
      'generated_hashes':{n:sha(out/n) for n in ['probe.cu','fixture.inc','source-proof.json']},'DSO_pins':pins,'GPU_executed':False,'build_executed':False}
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
print(out,flush=True)
if args.compile:
    results=[]
    with (out/'build.log').open('w') as log:
        for name,command in [('compile',cmd),('link',link)]:
            t=time.monotonic();r=subprocess.run(command,cwd=entry['directory'],stdout=log,stderr=subprocess.STDOUT,timeout=180,env=dict(os.environ,MAX_JOBS='2',CMAKE_BUILD_PARALLEL_LEVEL='2'))
            results.append({'command':name,'terminal':r.returncode,'wall_seconds':time.monotonic()-t})
            (out/'build-result.json').write_text(json.dumps(results,indent=2)+'\n')
            if r.returncode: raise SystemExit(r.returncode)
    plan.update(build_executed=True,binary_sha256=sha(out/'fixture'))
    (out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    print('COMPILE/LINK terminal0; NO GPU',flush=True)
