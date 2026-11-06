#!/usr/bin/env python3
"""Offline resource/ISA gate for the single saved-temp control; no GPU."""
import hashlib,json,pathlib,re,subprocess,sys
out=pathlib.Path(sys.argv[1]);symbol='_ZN20ds41_prefill_fused646kernelEPfPKtS2_PKiS4_S4_iifPKf'
asm=out/'fattn-hip-amdgcn-amd-amdhsa-gfx1151.s';s=asm.read_text();start=s.index(symbol+':');end=s.index('; -- End function',start);k=s[start:end]
resource={key:int(re.search(pat,k).group(1))for key,pat in {'logical_VGPR':r'\.amdhsa_next_free_vgpr (\d+)','LDS_bytes':r'\.amdhsa_group_segment_fixed_size (\d+)','private_bytes':r'\.amdhsa_private_segment_fixed_size (\d+)'}.items()}
obj=out/'fattn-hip-amdgcn-amd-amdhsa-gfx1151.out';dso=out/'candidate/lib/ggml-hip/libggml-hip.so.0.9.11';device=obj.read_bytes();embed=dso.read_bytes().find(device);assert embed>=0
text=subprocess.check_output(['/opt/rocm/llvm/bin/llvm-objdump','-d','--disassemble-symbols='+symbol,str(obj)],text=True);(out/'kernel-disassembly.txt').write_text(text)
assert text.count('v_wmma_f32_16x16x16_f16')==16
# The assembler retains 7 lgkmcnt(2) waits per eight-WMMA phase,
# then lgkmcnt(0) for the final fragment. Loads alternate two register banks.
wait2=len(re.findall(r's_waitcnt lgkmcnt\(2\)',text));assert wait2==14
result={'scope':'compile/ISA only, no backend initialization or GPU','resource':resource,'required_VGPR_max':192,'resource_gate_pass':resource['logical_VGPR']<=192 and resource['LDS_bytes']==57632 and resource['private_bytes']==0,'static_WMMA':16,'lookahead_lgkmcnt2_waits':wait2,'LDS_lookahead_emitted':True,'device_ELF_embedded_in_candidate_DSO_offset':embed,'GPU_executed':False,'decision':'STOP at resource gate; no numerical/timing/capture claim; no variants','pins':{str(p):hashlib.sha256(p.read_bytes()).hexdigest()for p in [asm,obj,out/'fattn-two-pass.o',dso,out/'kernel-disassembly.txt',out/'build.json']}}
(out/'compile-gate.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))
