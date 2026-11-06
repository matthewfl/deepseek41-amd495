#!/usr/bin/env python3
"""Generate one native raw packet/exponent prefetch discriminator; no build/GPU."""
import argparse,hashlib,json,pathlib,shlex
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();o=a.output.resolve();o.mkdir(parents=True,exist_ok=True)
e=next(x for x in json.loads((a.build/'compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'));f=pathlib.Path(e['file']);s=f.read_text();v=s
anchor='template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4, typename XRowFn, typename DRowFn>'
helper='''// Diagnostic: exact packet decoder, payload fetched in prior load_regs phase.
__device__ __forceinline__ uint4 native_prefetched_decode(uint2 raw) {
    constexpr float levels[8] = {0, .5f, 1, 1.5f, 2, 3, 4, 6};
    const uint32_t packet=raw.x; const unsigned exponent=raw.y;
    const float scale=__uint_as_float(exponent==255?0x7fc00000u:exponent?exponent<<23:0x00400000u);
    uint32_t pairs[4];
#pragma unroll
    for(int j=0;j<4;++j) {
        const unsigned a=(packet>>(8*j))&15,b=(packet>>(8*j+4))&15;
        const float x=scale*((a&8)?-levels[a&7]:levels[a&7]);
        const float y=scale*((b&8)?-levels[b&7]:levels[b&7]);
        pairs[j]=uint32_t(q4x_f2bf(x))|(uint32_t(q4x_f2bf(y))<<16);
    }
    return make_uint4(pairs[0],pairs[1],pairs[2],pairs[3]);
}

'''
assert v.count(anchor)==1;v=v.replace(anchor,helper+anchor)
start=v.index(anchor);left=v[:start];body=v[start:]
a0='    int weight_ks = 0;'
assert body.count(a0)==1
body=body.replace(a0,'''    // Only the already-qualified BM64 native packet path changes scheduling.
    const bool native_raw_prefetch = WTYPE == -4 && BM == 64 && BN == 128 &&
        (K==5120 || K==2304) && a_rows>=BM &&
        (reinterpret_cast<uintptr_t>(Wg)&3u)==0 && (reinterpret_cast<uintptr_t>(Wu)&3u)==0 &&
        (reinterpret_cast<uintptr_t>(Ag)&15u)==0 && (reinterpret_cast<uintptr_t>(Au)&15u)==0 && MMB_LDS_STRIDE%8==0;
    uint2 npg0,npg1,npu0,npu1;
'''+a0)
a1='''        weight_ks = ks;
'''
assert body.count(a1)==1
body=body.replace(a1,a1+'''        if constexpr(WTYPE==-4 && BM==64 && BN==128) {
            if(native_raw_prefetch) {
                const int row=tid/8,col=(tid&7)*8,k=ks*MMB_BK+col;
                auto raw=[&](const uint8_t *w,const uint8_t *sc,int r) {
                    return make_uint2(*reinterpret_cast<const uint32_t*>(w+size_t(r)*(K/2)+k/2),
                                      unsigned(sc[size_t(r)*(K/32)+k/32]));
                };
                npg0=raw(Wg,gate_scales,row);npu0=raw(Wu,up_scales,row);
                npg1=raw(Wg,gate_scales,row+MMB_NT/8);npu1=raw(Wu,up_scales,row+MMB_NT/8);
            }
        }
''')
a2='''            mmb_load_native_fp4_tile<BM>(Wg, gate_scales, a_rows, weight_ks, K, Ag);
            mmb_load_native_fp4_tile<BM>(Wu, up_scales, a_rows, weight_ks, K, Au);'''
assert body.count(a2)==1
body=body.replace(a2,'''            if constexpr(BM==64) {
                if(native_raw_prefetch) {
                    const int row=tid/8,col=(tid&7)*8;
                    *reinterpret_cast<uint4*>(Ag+row*MMB_LDS_STRIDE+col)=native_prefetched_decode(npg0);
                    *reinterpret_cast<uint4*>(Au+row*MMB_LDS_STRIDE+col)=native_prefetched_decode(npu0);
                    *reinterpret_cast<uint4*>(Ag+(row+MMB_NT/8)*MMB_LDS_STRIDE+col)=native_prefetched_decode(npg1);
                    *reinterpret_cast<uint4*>(Au+(row+MMB_NT/8)*MMB_LDS_STRIDE+col)=native_prefetched_decode(npu1);
                } else {
'''+a2+'''
                }
            } else {
'''+a2+'''
            }''')
v=left+body;out=o/'mmb-native-raw-prefetch.cu';out.write_text(v);cmd=shlex.split(e['command']);cmd[cmd.index(str(f))]=str(out);cmd[cmd.index('-o')+1]=str(o/'mmb-native-raw-prefetch.o');cmd+=['-I'+str(f.parent)]
(o/'source-plan.json').write_text(json.dumps({'compile':cmd,'cwd':e['directory'],'baseline_source':str(f),'baseline_sha256':hashlib.sha256(s.encode()).hexdigest(),'candidate_sha256':hashlib.sha256(v.encode()).hexdigest(),'scope':'BM64 native raw packet/exponent load placement only; canonical levels/multiply/sign/BF16 rounding, fallback, geometry and LDS unchanged','nominal_raw_payload_words':8},indent=2)+'\n');print(o/'source-plan.json')
