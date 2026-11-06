#!/usr/bin/env python3
"""Prepare isolated cache-domain source/SDK plans. Never compiles or executes GPU."""
import argparse,hashlib,json,pathlib,shutil
p=argparse.ArgumentParser();p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args();o=a.output.resolve();o.mkdir(parents=True,exist_ok=False);src=pathlib.Path(__file__).with_name('cache_request_domain_probe.cu');shutil.copyfile(src,o/'probe.cu');cache=pathlib.Path.home()/'.cache/ds41-runs';sdk=pathlib.Path.home()/'.cache/ds41-sdk-attach-7.14';binary=o/'probe'
compile=['/opt/rocm/bin/hipcc','-O3','-std=c++17','--offload-arch=gfx1151','--save-temps',str(o/'probe.cu'),'-o',str(binary)]
env={'LD_LIBRARY_PATH':':'.join(map(str,[cache/'prefill-gu-counters/provider',cache/'iq2-gu-att/provider',sdk/'lib',pathlib.Path('/opt/rocm/lib')]))};plans=[]
# Primary within-dispatch ladder: constant~8GiB logical demand, varying unique footprint.
cases=[(f'within-{m}MiB',m<<20,8192//m) for m in [1,4,16,64,2048]]
# Minimal cross-dispatch controls and no-input request/noise floor.
cases += [('dispatch-1MiB',1<<20,1),('dispatch-16MiB',16<<20,1),('empty',0,1)]
for name,n,reps in cases:
 run=[str(binary),'--run','--bytes',str(n),'--repeat',str(reps),'--warmup','6'];cmd=['python3',str(sdk/'bin/rocprofv3'),'--rocm-root',str(sdk),'--pmc','GCEA_RDRAM_SIZE_REQ_sum','GCEA_WDRAM_SIZE_REQ_sum','--kernel-include-regex','^cache_request_read$','--kernel-iteration-range','7','--kernel-trace','--disable-signal-handlers','true','--output-format','csv','--output-directory',str(o/name),'--output-file','cache','--',*run];words=n//4;expected=(words*(words-1)//2*reps)&((1<<64)-1);plans.append({'case':name,'optional_cross_dispatch_control':name.startswith('dispatch-'),'unique_bytes':n,'logical_bytes':n*reps,'repeat':reps,'CPU_expected_checksum_mod64':expected,'warmup_calls':6,'selected_matching_ordinal':7,'environment':env,'argv':cmd})
(o/'plan.json').write_text(json.dumps({'status':'SOURCE ONLY; no build/GPU; await explicit coordinated release','source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'compile':compile,'cases':plans,'gates':['Inspect optimized ISA actual repeated global_load_b128, no invariant load elision or altered cache bypass hints versus existing stream_read.','Resource and full checksum qualification before accepting counters; same selected dispatch bytes/time.','Exclusive sharedflock over compile/run; max32threads; no otherworkloads.','Cache ladder narrows event scope; cannot alone prove physical DDR/UMC or identify CPU/GPU sharedcache.']},indent=2)+'\n');print(o/'plan.json')
