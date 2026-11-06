#!/usr/bin/env python3
"""Reuse frozen qualified host; six GCEA-only captures, no build or GPU."""
import pathlib,json,hashlib,copy,subprocess
old=pathlib.Path.home()/'.cache/ds41-runs/current-hist-gu-profile-v1';p=pathlib.Path.home()/'.cache/ds41-runs/current-hist-ffn-remaining-v1';p.mkdir(exist_ok=True);base=json.loads((old/'plan.json').read_text());plan=copy.deepcopy(base)
plan['profiles']={};plan['targets']={}
stages={'compactDOWN':{'regex':'mmb_routed_kernel<128, 128, 32, 64, 42, false>','symbol':'_ZN12_GLOBAL__N_117mmb_routed_kernelILi128ELi128ELi32ELi64ELi42ELb0EEEvPKhPKPKvmPKtPfPtbPKiSC_SC_PKjiiS2_','Mtiles':40,'LDS':36864,'format':'16-BIG','FLOP_factor':2},'nativeGU':{'regex':'ds41_bulk_native_gate_up<128, 32, 32>','symbol':'_ZN12_GLOBAL__N_124ds41_bulk_native_gate_upILi128ELi32ELi32EEEvPKmPKhPKtPtPKfPKiSB_SB_PKjiiif','Mtiles':36,'LDS':36864,'format':'4-BIG','FLOP_factor':4},'nativeDOWN':{'regex':'ds41_bulk_native_project<2, 128, 32, 32>','symbol':'_ZN12_GLOBAL__N_124ds41_bulk_native_projectILi2ELi128ELi32ELi32EEEvPKmPKhPKtPfPKiS9_S9_PKjiii','Mtiles':80,'LDS':27648,'format':'4-BIG','FLOP_factor':2}}
module=pathlib.Path.home()/'.cache/ds41-runs/iq2-selector-production-integration-v1/mmb-hip-amdgcn-amd-amdhsa-gfx1151.out';syms=subprocess.check_output(['/opt/rocm/lib/llvm/bin/llvm-nm',str(module)],text=True)
for stage,t in stages.items():
 assert t['symbol'] in syms,t
 for arm in ['hist','uniform']:
  name=arm+'-'+stage;cmd=base['profiles'][arm+'-GCEA'][:];cmd[cmd.index('--kernel-include-regex')+1]=t['regex'];cmd[cmd.index('--output-directory')+1]=str(p/name)
  plan['profiles'][name]=cmd;target=copy.deepcopy(t);c=base['census'][arm][t['format']];target.update({'useful_rows':c['useful_rows'],'issued16_rows':c['issued16_rows'],'descriptors':c['descriptors'],'useful_FLOPs':t['FLOP_factor']*5120*2304*c['useful_rows'],'issued_FLOPs':t['FLOP_factor']*5120*2304*c['issued16_rows'],'issued_WMMA':t['FLOP_factor']*5120*2304*c['issued16_rows']//8192});plan['targets'][name]=target
plan['source_host_plan']=str(old/'plan.json');plan['pins'][str(old/'plan.json')]=hashlib.sha256((old/'plan.json').read_bytes()).hexdigest();plan['selection']='Each role-specific BIG function in targets: fifth selected-regions match must join exact kernel/grid/LDS/block and packed8192 ROCTX; ordinal not assumed';plan['measurement']='Exactly six separate GCEA read/write-only captures; same-dispatch rates, no SQ or physicalDDR/busy claims';plan['status']='six GCEA-only captures prepared; no build/GPU';(p/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(p)
