#!/usr/bin/env python3
"""Source-only corrected-Q2 ATT preparation. Never invokes compiler/profiler/GPU."""
import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--raw', type=Path, required=True)
p.add_argument('--qualified-att', type=Path, required=True)
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
raw, att, out = (x.resolve() for x in (a.raw, a.qualified_att, a.output))
sha = lambda b: hashlib.sha256(b).hexdigest()
s = (raw / 'raw-packets.cu').read_bytes()
h = (att / 'att-host.inc').read_bytes()
assert sha(s) == '676252f98b9d1fc2e3ab03c6a5026659ee43ae7b136677a680a6563eae207abb'
assert sha(h) == 'df19f1dcf68d86cbbb64b5afa816835262abb5256b81d92317ebe365e9c0d459'
host = h.decode()
start = host.index(' // Host-only diagnostic branch:')
end = host.index(' // Every candidate invocation pays', start)
branch = r'''
 // All preceding representation, inverse and full-output oracles remain intact.
 if (std::getenv("DS41_Q2_ATT")) {
  std::vector<uint32_t> filtered(big.size(), UINT32_MAX); int count = 0;
  for (size_t i=0;i<big.size();++i) if ((big[i]&65535)==29) {filtered[i]=big[i];++count;}
  const int queries=bounds[30]-bounds[29];
  if(big.size()!=427 || count!=22 || queries!=2778) throw std::runtime_error("Q2 expert29 snapshot signature mismatch");
  Allocation selected(filtered.size()*4); upload(selected,filtered);
  printf("ATT_Q2 expert29 Q%d capacity%zu valid%d Mtiles40 real_CTAs880 full_grid_CTAs17080 all_oracles_passed1 hidden_from_correctness1\n",queries,filtered.size(),count);
  printf("ATT_EXPECTED exact_kernel_q2_register_down_128_64 full_calls_before2 warm_ordinal3 selected_ordinal4 verify_trace1\n");
  auto target=[&]{q2_register_down<128,64><<<dim3(D/128,filtered.size()),MMB_NT>>>((uint8_t*)down.p,db,(uint16_t*)hidden.p,(float*)routed.p,(int*)ad.p,(int*)ab.p,(uint32_t*)selected.p,D,I);CK(hipGetLastError());};
  printf("ATT_PHASE warm\n"); target(); CK(hipDeviceSynchronize());
  printf("ATT_PHASE selected\n"); target(); CK(hipDeviceSynchronize());
  printf("ATT_HOOK_DONE no_timing1\n"); return 0;
 }
'''
host = host[:start] + branch + host[end:]
# Device kernel declarations in the host include are exactly unchanged.
assert host[:start] == h.decode()[:start]
i = s.rindex(b'\n#include "'); prefix = s[:i]
out.mkdir(parents=True, exist_ok=True)
(out/'att-host.inc').write_text(host)
generated = prefix + ('\n#include "'+str(out/'att-host.inc')+'"\n').encode()
assert generated[:i] == prefix
(out/'att-actual.cu').write_bytes(generated)
replace = {str(raw/'raw-packets.cu'):str(out/'att-actual.cu'),str(raw/'raw-packets.o'):str(out/'att-actual.o'),str(raw/'raw-packets'):str(out/'att-actual')}
for name in ('compile','link'):
 cmd=json.loads((raw/(name+'-plan.json')).read_text())
 cmd=[replace.get(x,x) for x in cmd]
 (out/(name+'-plan.json')).write_text(json.dumps(cmd,indent=2)+'\n')
trace=json.loads((att/'trace-plan.json').read_text())['original']
for option,value in {'--kernel-include-regex':'q2_register_down<128, 64>','--kernel-iteration-range':'4','--output-directory':str(out/'corrected'),'--output-file':'corrected'}.items():
 trace[trace.index(option)+1]=value
trace=[str(out/'att-actual') if x==str(att/'att-actual') else x for x in trace]
(out/'trace-plan.json').write_text(json.dumps(trace,indent=2)+'\n')
receipt={'scope':'SOURCE ONLY; no build or GPU execution','raw_source_sha256':sha(s),'qualified_host_sha256':sha(h),'device_prefix_sha256':sha(prefix),'generated_sha256':sha(generated),'host_sha256':sha(host.encode()),'device_prefix_identical':True,'device_host_declarations_identical':True,'environment':{'DS41_Q2_ATT':'1'},'baseline_codeobject':str(raw/'gfx1151.hsaco'),'selection':{'kernel':'q2_register_down<128,64>','prior_matching_full_calls':2,'warm_iteration':3,'selected_iteration':4,'expert':29,'queries':2778,'descriptor_capacity':427,'valid_descriptors':22,'Mtiles':40,'valid_CTAs':880,'grid_CTAs':17080},'required_gates':['Compare COMPLETE device .text bytes against raw baseline codeobject; abort on any mismatch.','Compare all device metadata; Q2 BIG169VGPR/36864LDS/private0/scratch0; preserve independent scale conversions.','Do not infer identity from source prefix alone: host include contains device declarations, retained unchanged.','Verify exact kernel and ordinal4 in trace, not merely global dispatch number.','Preserve private ATT/AQL provider environment from qualified ATT; retain all correctness checks before hook.','ATT wave instruction latency/stall totals are diagnostic, not additive wall-time fractions.']}
(out/'source-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
print(json.dumps(receipt,indent=2))
