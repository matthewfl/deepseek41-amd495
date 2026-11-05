#!/usr/bin/env python3
"""Prepare host-only ATT hook; never builds or executes a GPU/tool process."""
import argparse,hashlib,json,pathlib
p=argparse.ArgumentParser();p.add_argument('--raw',type=pathlib.Path,required=True);p.add_argument('--qualified-att',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
raw=a.raw.resolve();att=a.qualified_att.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
sha=lambda x:hashlib.sha256(x).hexdigest()
s=(raw/'raw-packets.cu').read_text();host=(att/'att-host.inc').read_text()
assert sha(s.encode())=='676252f98b9d1fc2e3ab03c6a5026659ee43ae7b136677a680a6563eae207abb'
assert sha(host.encode())=='df19f1dcf68d86cbbb64b5afa816835262abb5256b81d92317ebe365e9c0d459'
# Exactly the already-qualified host is reused, including original/aosoa arm
# names and full-output oracles. In THIS binary aosoa means raw-packet consumer.
i=s.rindex('\n#include "');prefix=s[:i];old_include=s[i:]
assert old_include.count('#include')==1
(out/'att-host.inc').write_text(host)
generated=prefix+'\n#include "'+str(out/'att-host.inc')+'"\n'
assert generated[:generated.rindex('\n#include "')]==prefix
(out/'att-actual.cu').write_text(generated)
compile=json.loads((raw/'compile-plan.json').read_text());link=json.loads((raw/'link-plan.json').read_text())
replace={str(raw/'raw-packets.cu'):str(out/'att-actual.cu'),str(raw/'raw-packets.o'):str(out/'att-actual.o'),str(raw/'raw-packets'):str(out/'att-actual')}
compile=[replace.get(x,x)for x in compile];link=[replace.get(x,x)for x in link]
(out/'compile-plan.json').write_text(json.dumps(compile,indent=2)+'\n');(out/'link-plan.json').write_text(json.dumps(link,indent=2)+'\n')
trace=json.loads((att/'trace-plan.json').read_text())
for arm,cmd in trace.items():
 trace[arm]=[x.replace(str(att/'att-actual'),str(out/'att-actual')).replace(str(att/arm),str(out/arm))for x in cmd]
(out/'trace-plan.json').write_text(json.dumps(trace,indent=2)+'\n')
receipt={'raw_source_sha256':sha(s.encode()),'qualified_host_sha256':sha(host.encode()),'generated_source_sha256':sha(generated.encode()),'device_source_prefix_sha256':sha(prefix.encode()),'device_prefix_byte_identical':True,'baseline_codeobject':str(raw/'gfx1151.hsaco'),'scope':'SOURCE ONLY; hostinclude substitution only; same qualified expert29 hook; no build/GPU','environment':{'DS41_IQ2_ATT_ARM':'aosoa','DS41_IQ2_ATT_EXPERT':'29'},'selection':{'candidate_kernel':'nibble_gu','candidate_iteration':3,'original_kernel':'mmb_routed_glu_kernel<128,128,32,64,48,true>','original_iteration':4,'expected_selected_dispatch_historical':189,'expert':29,'queries':2778,'real_descriptors':22,'real_CTAs':396,'full_grid_CTAs':7686},'mandatory_postcompile_gate':['Extract .hip_fatbin then gfx1151 codeobject. Compare COMPLETE device .text byte-for-byte against baseline_codeobject.','Compare nibble_gu metadata256VGPR/38SGPR/55296LDS/0private/0spills and absence scratch instructions.','Abort tracing if code/resource identity fails. Host source identity alone is insufficient.','Before trace, preserve all existing host oracles; verify actual kernel trace iteration/dispatch rather than assume historical189.']}
(out/'source-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n');print(json.dumps(receipt,indent=2))
