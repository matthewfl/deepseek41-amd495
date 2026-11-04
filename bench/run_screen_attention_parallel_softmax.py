#!/usr/bin/env python3
"""Focused bench-only extraction: fuse group barriers, parallelize key softmax."""
import argparse,json,pathlib,shlex,subprocess
p=argparse.ArgumentParser();p.add_argument('--build',required=True);p.add_argument('--output',required=True);p.add_argument('--run',action='store_true');p.add_argument('--generate-only',action='store_true');p.add_argument('--score-stride',type=int,choices=(16,17),default=16);a=p.parse_args()
root=pathlib.Path(__file__).resolve().parents[1];build=pathlib.Path(a.build).resolve();out=pathlib.Path(a.output).resolve();out.mkdir(parents=True,exist_ok=True)
s=(root/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/fattn.cu').read_text()
def declaration(marker):
 start=s.index(marker);brace=s.index('{',start);depth=1;i=brace+1
 while depth:depth+=(s[i]=='{')-(s[i]=='}');i+=1
 return s[start:i]
struct=declaration('struct ds4_inverse_rope_params')+';';rope=declaration('__device__ static __forceinline__ void ds4_apply_inverse_rope_pair(')
kernel=declaration('template <int HEAD_GROUPS = 1, bool MASKLESS_CAUSAL = false,')
candidate=kernel.replace('ds4_flash_attn_d512_streaming_wmma_kernel','ds4_flash_attn_d512_parallel_softmax_kernel').replace('partial_scores[NWAVES * KEYS * HEADS]','partial_scores[HEAD_GROUPS * NWAVES * HEADS * KEYS]').replace('softmax_weights[HEADS * KEYS]','softmax_weights[HEAD_GROUPS * HEADS * KEYS]')
# Immutable visibility/index maps let every KV loader resolve its row directly.
# The KV-load barrier also publishes selected_masks; no row-ID handoff needed.
candidate=candidate.replace('''        __syncthreads();

        for (int index = tid; index < KEYS * D; index += N_THREADS) {''','''        for (int index = tid; index < KEYS * D; index += N_THREADS) {''',1)
candidate=candidate.replace('''            const int row = selected_row_ids[key];''','''            const int selected = row_base + key;
            const int row = selected < raw_count ? raw_first + selected :
                (selected < total_rows ? (INDEXED_ROWS ? token_rows[selected-raw_count] : comp_first+selected-raw_count) : -1);''',1)
start=candidate.index('        for (int head_group = 0;',candidate.index('// Split only'))
qkend=candidate.index('            __syncthreads();\n\n            if (tid < KEYS * HEADS)',start)
pvstart=candidate.index('            input_tile weight_tile;',qkend)
end=candidate.index('\n    if (sinks && tid < TOTAL_HEADS',pvstart)
qk=candidate[start:qkend].replace('(wave * KEYS + key) * HEADS + local_head','((head_group * NWAVES + wave) * HEADS + local_head) * KEYS + key')+'        }\n        __syncthreads();\n'
pv=candidate[pvstart:end]
# End originally contains the per-group barrier, headgroup close, row-loop close.
assert pv.endswith('            __syncthreads();\n        }\n    }\n')
pv=pv[:-len('            __syncthreads();\n        }\n    }\n')]
pv=pv.replace('reinterpret_cast<const half2 *>(softmax_weights),','reinterpret_cast<const half2 *>(softmax_weights + head_group * HEADS * KEYS),')
parallel='''        static_assert(HEAD_GROUPS == 2 && NWAVES == 16 && N_SPLITS == 1);
        // Each half-wave owns all16keys for one head. No inter-wave softmax.
        const int state = tid / KEYS;
        const int key = tid % KEYS;
        const int group = state / HEADS;
        const int local_head = state % HEADS;
        float score = 0.0f;
#pragma unroll
        for (int source_wave=0; source_wave<NWAVES; ++source_wave)
            score += partial_scores[((group*NWAVES+source_wave)*HEADS+local_head)*KEYS+key];
        score = score * scale + selected_masks[key];
        float next_max = fmaxf(row_max[state], score);
#pragma unroll
        for (int offset=8; offset; offset>>=1)
            next_max = fmaxf(next_max, __shfl_xor_sync(0xffffffffu,next_max,offset,16));
        float rescale = 0.0f;
        if (key == 0) rescale = row_sum[state] == 0.0f ? 0.0f : __expf(row_max[state]-next_max);
        rescale = __shfl_sync(0xffffffffu,rescale,0,16);
        const float weight = score <= -1.0e20f ? 0.0f : __expf(score-next_max);
        softmax_weights[state*KEYS+key] = __float2half(weight);
        float sum = weight;
#pragma unroll
        for (int offset=8; offset; offset>>=1)
            sum += __shfl_xor_sync(0xffffffffu,sum,offset,16);
        if (key == 0) {
            row_sum[state] = row_sum[state]*rescale+sum;
            row_max[state] = next_max;
            old_scale[state] = rescale;
        }
        __syncthreads();
        for (int head_group=0;head_group<HEAD_GROUPS;++head_group) {
'''
candidate=candidate[:start]+qk+parallel+pv+'        }\n        __syncthreads();\n    }\n'+candidate[end:]
if a.score_stride == 17:
 candidate=candidate.replace('partial_scores[HEAD_GROUPS * NWAVES * HEADS * KEYS]', 'partial_scores[HEAD_GROUPS * NWAVES * HEADS * (KEYS+1)]')
 candidate=candidate.replace('((head_group * NWAVES + wave) * HEADS + local_head) * KEYS + key]', '((head_group * NWAVES + wave) * HEADS + local_head) * (KEYS+1) + key]')
 candidate=candidate.replace('((group*NWAVES+source_wave)*HEADS+local_head)*KEYS+key]', '((group*NWAVES+source_wave)*HEADS+local_head)*(KEYS+1)+key]')
generated=out/'screen.hip.cpp';generated.write_text('#include "ggml-cuda/common.cuh"\n#include "ggml-cuda/mma.cuh"\nusing namespace ggml_cuda_mma;\n'+struct+'\n'+rope+'\n'+kernel+'\n'+candidate+'\n'+(root/'bench/screen_attention_parallel_softmax.cpp').read_text())
if a.generate_only:raise SystemExit(0)
commands=json.loads((build/'compile_commands.json').read_text());c=next(x for x in commands if x['file'].endswith('/fattn.cu'));cmd=shlex.split(c['command']);cmd[cmd.index('-o')+1]=str(out/'screen.o');cmd[-1]=str(generated)
subprocess.run(cmd,cwd=build,check=True);subprocess.run([cmd[0],'--offload-arch=gfx1151',str(out/'screen.o'),'-o',str(out/'screen'),'-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,/opt/rocm/lib'],check=True)
if a.run:subprocess.run([str(out/'screen')],check=True)
