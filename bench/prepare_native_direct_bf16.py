#!/usr/bin/env python3
"""Prepare one current-source private decoder candidate; never executes it."""
import pathlib,json,hashlib,shlex,difflib
root=pathlib.Path('/home/llm-server/ds41-adaptive-runtime');out=pathlib.Path.home()/'.cache/ds41-runs/native-direct-bf16-compile-v1';out.mkdir(exist_ok=True,parents=True)
src=root/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu';s=src.read_text()
anchor='__device__ __forceinline__ uint4 mmb_decode_native_fp4_packet(uint32_t packet, unsigned exponent) {'
scalar='''__device__ __forceinline__ uint32_t native_direct_bf16_normal(unsigned code, unsigned exponent) {
    const unsigned m=code&7;
    const unsigned e=m==1?exponent-1:exponent+(m>>1)-1;
    const unsigned magnitude=m==0?0:(e<<7)|((m>=2?(m&1):0)<<6);
    return magnitude|((code&8)<<12);
}
'''
fast='''
    if (exponent>=2 && exponent<=252) {
        uint32_t pairs[4];
#pragma unroll
        for(int j=0;j<4;++j) {
            const unsigned a=(packet>>(8*j))&15,b=(packet>>(8*j+4))&15;
            pairs[j]=native_direct_bf16_normal(a,exponent)|(native_direct_bf16_normal(b,exponent)<<16);
        }
        return make_uint4(pairs[0],pairs[1],pairs[2],pairs[3]);
    }
'''
v=s.replace(anchor,scalar+anchor+fast);assert v!=s
start=v.index('                const float scale = __uint_as_float',v.index('template <int BM>\n__device__ __forceinline__ void mmb_load_native_fp4_tile'))
end=v.index('                result = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);',start)+len('                result = make_uint4(pairs[0], pairs[1], pairs[2], pairs[3]);')
v=v[:start]+'                result = mmb_decode_native_fp4_packet(packet, exponent);'+v[end:]
f=out/'mmb-native-direct-bf16.cu';f.write_text(v);(out/'baseline.cu').write_text(s);(out/'source.diff').write_text(''.join(difflib.unified_diff(s.splitlines(True),v.splitlines(True))))
e=next(x for x in json.load(open(root/'build/server/compile_commands.json')) if x['file'].endswith('/mmb.cu'));cmd=shlex.split(e['command']);cmd[cmd.index(e['file'])]=str(f);cmd[cmd.index('-o')+1]=str(out/'candidate.o');cmd+=['-I'+str(src.parent)]
plan={'compile':cmd,'cwd':e['directory'],'source':str(src),'source_sha256':hashlib.sha256(s.encode()).hexdigest(),'candidate_sha256':hashlib.sha256(v.encode()).hexdigest(),'scope':'private packet normal exponent arm and guarded direct packet decoder reuse only; existing canonical fallback and raw prefetch retained','production_modified':False};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out)
