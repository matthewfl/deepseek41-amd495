#!/usr/bin/env python3
"""Host-only expert29 ATT hook; preserve complete frozen device .text."""
import argparse,pathlib,json,hashlib
p=argparse.ArgumentParser();p.add_argument('--baseline',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);a=p.parse_args()
base=a.baseline.resolve();out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
source=(base/'nibble-actual.cu').read_text();host=(base/'bf16table-actual.inc').read_text()
assert source.count(str(base/'bf16table-actual.inc'))==1
marker=' // Every candidate invocation pays classification+descriptor writes+entire pack.'
assert host.count(marker)==1
hook=r'''
 // Host-only diagnostic branch: all canonical/full-output checks above still run.
 // The full427-slot grid is preserved; only22 descriptors contain expert29.
 if(const char*arm=std::getenv("DS41_IQ2_ATT_ARM")){
  const std::string selected_arm(arm);if(selected_arm!="original"&&selected_arm!="aosoa")throw std::runtime_error("DS41_IQ2_ATT_ARM must be original or aosoa");
  const char*expert_env=std::getenv("DS41_IQ2_ATT_EXPERT");if(expert_env&&std::string(expert_env)!="29")throw std::runtime_error("diagnostic supports expert29 only");
  constexpr int expert=29;std::vector<uint32_t>filtered(big.size(),UINT32_MAX);int count=0;
  for(size_t i=0;i<big.size();i++)if((big[i]&65535)==expert){filtered[i]=big[i];++count;}
  const int queries=bounds[expert+1]-bounds[expert];if(big.size()!=427||count!=22||queries!=2778)throw std::runtime_error("expert29 snapshot signature mismatch");
  Allocation selected(filtered.size()*4);upload(selected,filtered);
  printf("ATT_HOOK arm%s expert%d queries%d descriptor_capacity%zu real_descriptors%d Mtiles%d real_CTAs%d full_grid_CTAs%zu all_oracles_passed1 same_allocations1 timing_disabled1\n",arm,expert,queries,filtered.size(),count,I/128,count*(I/128),filtered.size()*(I/128));
  printf("ATT_EXPECTED matching_original_full_calls_before2 matching_aosoa_calls_before1 selected_original_ordinal4 selected_aosoa_ordinal3 verify_kernel_trace1\n");
  auto target=[&]{
   if(selected_arm=="original")mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<dim3(I/128,filtered.size()),MMB_NT>>>((uint8_t*)g.p,(uint8_t*)u.p,nullptr,nullptr,gb,(uint16_t*)x.p,nullptr,(uint16_t*)hidden.p,false,(int*)as.p,(int*)ad.p,(int*)ab.p,(uint32_t*)selected.p,I,D,10.f);
   else nibble_gu<<<dim3(I/128,filtered.size()),MMB_NT>>>((NibbleBlock*)packed.p,(uint16_t*)x.p,(uint16_t*)hidden.p,(int*)as.p,(int*)ad.p,(int*)ab.p,(uint32_t*)selected.p,(int*)map.p);
   CK(hipGetLastError());
  };
  printf("ATT_PHASE warm\n");target();CK(hipDeviceSynchronize());
  printf("ATT_PHASE selected\n");target();CK(hipDeviceSynchronize());
  printf("ATT_HOOK_DONE no_timing1\n");return 0;
 }
'''
host=host.replace('#include <algorithm>','#include <algorithm>\n#include <cstdlib>')
host=host.replace(marker,hook+marker)
(out/'att-host.inc').write_text(host);source=source.replace(str(base/'bf16table-actual.inc'),str(out/'att-host.inc'));(out/'att-actual.cu').write_text(source)
plan=json.loads((base/'plan.json').read_text());cmd=[x.replace(str(base),str(out)).replace('nibble-actual.cu','att-actual.cu').replace('nibble-actual.o','att-actual.o') for x in plan['compile']];link=[x.replace(str(base),str(out)).replace('nibble-actual.o','att-actual.o').replace('/nibble-actual','/att-actual') for x in plan['link']]
plan={'compile':cmd,'link':link,'source_sha256':hashlib.sha256(source.encode()).hexdigest(),'host_sha256':hashlib.sha256(host.encode()).hexdigest(),'frozen_source_sha256':hashlib.sha256((base/'nibble-actual.cu').read_bytes()).hexdigest(),'frozen_host_sha256':hashlib.sha256((base/'bf16table-actual.inc').read_bytes()).hexdigest(),'baseline_codeobject':str(base/'kernels.hsaco'),'scope':'SOURCE ONLY; host diagnostic after all existing oracles; exact existing kernel instantiations; complete device .text identity required after compile'}
(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out/'plan.json')
