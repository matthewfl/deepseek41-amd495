#!/usr/bin/env python3
"""Prepare one isolated full mixed-FFN selector GU control. Never builds or runs."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--output', type=Path, default=Path.home()/'.cache/ds41-runs/selector-codebook-ffn-v1')
args = parser.parse_args()
repo = Path(__file__).resolve().parents[1]
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
rt = out/'runtime'
rt.mkdir(exist_ok=True)
prior = Path.home()/'.cache/ds41-runs/ffn-expert-parity-v1'
plan = json.loads((prior/'plan.json').read_text())
base = Path(plan['frozen_runtime_source'])
sha = lambda path: hashlib.sha256(Path(path).read_bytes()).hexdigest()
assert subprocess.check_output(['git', '-C', str(base), 'rev-parse', 'HEAD'], text=True).strip() == plan['frozen_source_commit']
assert not subprocess.check_output(['git', '-C', str(base), 'diff', '--', 'runtime'], text=True)
for item in plan['link_objects']:
    assert sha(item['path']) == item['sha256'], item['path']
frozen = Path('/home/llm-server/ds41-benchmarks/prefill1000/four128k-unprofiled-frozen-v1/runtime')
for name, expected in plan['frozen_runtime_hashes'].items():
    assert sha(frozen/name) == expected, name
for name in ['libggml.so.0', 'libggml-base.so.0', 'libggml-cpu.so.0']:
    shutil.copyfile(frozen/name, rt/name)
qualified = Path.home()/'.cache/ds41-runs/iq2-selector-codebook-gu-v1'
qualified_plan = json.loads((qualified/'plan.json').read_text())
assert sha(qualified/'selector-codebooks.inc') == qualified_plan['codebooks_sha256']
assert sha(qualified/'selector-gu.cu') == qualified_plan['source_sha256']
qualified_source = (qualified/'selector-gu.cu').read_text()
# Slice the already-qualified helper, not its standalone contiguous/default-stream wrapper.
helper_name = qualified_source.index('void selector_codebook_tile_gemm_glu(')
start = qualified_source.rfind('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,', 0, helper_name)
assert 'void selector_codebook_tile_gemm_glu(' in qualified_source[start:start+300]
end = qualified_source.index('__global__ void __launch_bounds__(256,1) selector_codebook_gu(', start)
helper = qualified_source[start:end]
assert helper.count('__builtin_amdgcn_perm') == 4
shutil.copyfile(qualified/'selector-codebooks.inc', out/'selector-codebooks.inc')
original = base/'runtime/deps/llama.cpp/ggml/src/ggml-cuda/mmb.cu'
text = original.read_text()
anchor = 'template <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DS4 = false>'
b = text.index(anchor)
e = text.index('\ntemplate <', b+len(anchor))
wrapper = text[b:e]
assert wrapper.count('mmb_tile_gemm_glu<') == 1
wrapper = wrapper.replace('mmb_routed_glu_kernel', 'mmb_selector_routed_glu_kernel', 1)
wrapper = wrapper.replace('mmb_tile_gemm_glu<', 'selector_codebook_tile_gemm_glu<', 1)
# Original pointer/format/missing-weight/tail/scatter wrapper semantics are unchanged.
assert 'formats[e] != 16' in wrapper and 'mmb_invalid_expert_tile' in wrapper
control = '''
static thread_local int selector_codebook_mode = 0;
extern "C" bool ds41_selector_ffn_configure(int mode) {
    if (mode != 0 && mode != 1) return false;
    selector_codebook_mode = mode;
    return true;
}
extern "C" void ds41_selector_ffn_resources() {
    hipFuncAttributes a{};
    auto report = [&](const void *fn, const char *name) {
        CUDA_CHECK(hipFuncGetAttributes(&a, fn));
        printf("RESOURCE %s VGPR%d LDS%zu private%zu\\n", name, a.numRegs, a.sharedSizeBytes, a.localSizeBytes);
    };
    report((const void*)mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true>, "canonical_BIG");
    report((const void*)mmb_selector_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true>, "selector_BIG");
}
'''
bulk = (original.parent/'mmb-ds41-bulk.cuh').read_text()
b = bulk.index('    mmb_routed_glu_kernel<128,128,32,64,IQ2,true><<<')
e = bulk.index(';', b)+1
original_launch = bulk[b:e]
assert 'paired_big,MMB_NT,0,stream' in original_launch
candidate_launch = original_launch.replace('mmb_routed_glu_kernel', 'mmb_selector_routed_glu_kernel', 1)
bulk = bulk[:b] + '    if (selector_codebook_mode) {\n' + candidate_launch + '\n    } else {\n' + original_launch + '\n    }' + bulk[e:]
(out/'mmb-selector-bulk.cuh').write_text(bulk)
injected = '\n#include "'+str(out/'selector-codebooks.inc')+'"\n'+helper+'\n'+wrapper+'\n'+control+'\n#include "'+str(out/'mmb-selector-bulk.cuh')+'"'
assert text.count('#include "mmb-ds41-bulk.cuh"') == 1
(out/'mmb-selector.cu').write_text(text.replace('#include "mmb-ds41-bulk.cuh"', injected))
# Reuse complete maintained graph/weights/outputs/journal/refund fixture, no attention.
host = (repo/'bench/check_ffn_fused64_overlap.cpp').read_text()
host = host[:host.index('struct Attn {')]
host = host.replace('#include "deepseek4/deepseek4_graph.cpp"', '#include "'+str(base/'runtime/src/deepseek4/deepseek4_graph.cpp')+'"')
main = (repo/'bench/ffn_expert_parity_main.inc').read_text()
b = main.index('struct ParityDriver {')
e = main.index('int main(', b)
driver = '''struct SelectorDriver {
    using Configure = bool(*)(int);
    Configure configure = nullptr;
    hipEvent_t start = nullptr, stop = nullptr;
    SelectorDriver() {
        configure = (Configure)dlsym(RTLD_DEFAULT, "ds41_selector_ffn_configure");
        need(configure, "isolated selector DSO");
        HC(hipEventCreateWithFlags(&start, hipEventBlockingSync));
        HC(hipEventCreateWithFlags(&stop, hipEventBlockingSync));
    }
    void mode(int value) { need(configure(value), "selector mode"); }
    ~SelectorDriver() {
        if (configure) configure(0);
        if (start) hipEventDestroy(start);
        if (stop) hipEventDestroy(stop);
    }
};
'''
main = main[:b]+driver+main[e:]
main = main.replace('ParityDriver driver', 'SelectorDriver driver')
main = main.replace('ds41_parity_resources', 'ds41_selector_ffn_resources')
main = main.replace('printf("SCOPE FFNonly1 rows8192 members4 memberrows2048 attention0 generic_capture0 owned_replay0 child_stream%p\\n",(void*)driver.child);', 'puts("SCOPE FFNonly1 rows8192 members4 memberrows2048 attention0 generic_capture0 owned_replay0 selector_BIG_only1");')
main = main.replace('for(int mode:{1,2,0})', 'for(int mode:{1,0})')
main = main.replace('for(int mode:{0,1,2})', 'for(int mode:{0,1})')
main = main.replace('for(int mode:{0,1,2,2,1,0})', 'for(int mode:{0,1,1,0})')
main = main.replace('gpu<1000', 'gpu<2000')
main = main.replace('  validate();\n  for(int s=0;', '  execute(1,true);validate();puts("POST_TIMING candidate_poisoned_exact1");\n  for(int s=0;')
main = main.replace('HC(hipStreamSynchronize(driver.child));', '')
main = main.replace('PASS full_FFN_expert_parity_modes012_outputs_journals_immutable_refund', 'PASS full_FFN_selector_BIG_modes01_outputs_hidden_routed_journals_immutable_refund')
assert 'driver.child' not in main and 'ParityDriver' not in main
(out/'fixture.cpp').write_text(host+main)

def remap(command):
    return [value.replace(str(prior/'mmb.o'), str(out/'mmb.o'))
            .replace(str(prior/'mmb-parity.cu'), str(out/'mmb-selector.cu'))
            .replace(str(prior/'fixture.cpp'), str(out/'fixture.cpp'))
            .replace(str(prior/'fixture.o'), str(out/'fixture.o'))
            .replace(str(prior/'runtime'), str(rt))
            .replace(str(prior/'check-parity'), str(out/'check-selector-ffn'))
            .replace(str(prior/'link.map'), str(out/'link.map'))
            for value in command]
commands = {name: remap(plan[name]) for name in ['compile', 'link', 'host_compile', 'host_link']}
bulk_include = '-I'+str(base/'runtime/deps/llama.cpp/ggml/src')
if bulk_include not in commands['host_compile']:
    commands['host_compile'].append(bulk_include)
archive_by_name = {Path(name).name: expected for name, expected in plan['archive_hashes'].items()}
for value in commands['host_link']:
    if value.endswith('.a') and Path(value).name in archive_by_name:
        assert sha(value) == archive_by_name[Path(value).name], value
environment = dict(plan['environment'])
environment['LD_LIBRARY_PATH'] = str(rt)+':/opt/rocm/lib'
result = {'scope': 'SOURCE ONLY: complete mixed8192 FFN canonical/selector BIG; SMALL/native/down/shared/router unchanged',
          'frozen_source_commit': plan['frozen_source_commit'], 'frozen_source': str(base),
          'qualified_selector_plan': str(qualified/'plan.json'),
          'qualified_selector_source_sha256': sha(qualified/'selector-gu.cu'),
          'selector_helper_sha256': hashlib.sha256(helper.encode()).hexdigest(),
          'original_mmb_sha256': sha(original),
          'candidate_wrapper_sha256': hashlib.sha256(wrapper.encode()).hexdigest(),
          'generated_hashes': {name: sha(out/name) for name in ['mmb-selector.cu', 'mmb-selector-bulk.cuh', 'selector-codebooks.inc', 'fixture.cpp']},
          'frozen_runtime_hashes': plan['frozen_runtime_hashes'], 'link_objects': plan['link_objects'],
          'archive_hashes': plan['archive_hashes'], 'commands': commands, 'cwd': plan['cwd'],
          'environment': environment, 'output': str(out),
          'run_after_resource_review': ['gdb', '--batch', '--return-child-result', '-ex', 'set auto-solib-add off', '-ex', 'run', '--args', str(out/'check-selector-ffn'), '--run', str(Path.home()/'.cache/ds41-runs/prefill-native-big-payloads')],
          'timing': 'whole FFN device and wall; ABBA, each >=2000ms GPU and >=3calls; setup/CPU validation excluded',
          'capture': 'disabled in inherited fixture; NOT claimed qualified; later maintained stager required before production',
          'new_payload_owner': 0, 'immutable_codebooks_bytes': 6144, 'GPU_executed': False, 'build_executed': False}
(out/'plan.json').write_text(json.dumps(result, indent=2)+'\n')
print('SOURCE ONLY', out)
