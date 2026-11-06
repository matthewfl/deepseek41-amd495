#!/usr/bin/env python3
"""Offline exact-CFG gate: full128weightrows only, no GPU or dynamic claim."""
import pathlib,re,json,collections,subprocess,sys,hashlib
p=pathlib.Path(sys.argv[1]);llvm=pathlib.Path('/opt/rocm/lib/llvm/bin');elf=p/'selector-gu-hip-amdgcn-amd-amdhsa-gfx1151.out';notes=subprocess.check_output([str(llvm/'llvm-readobj'),'--notes',str(elf)],text=True);isa=subprocess.check_output([str(llvm/'llvm-objdump'),'--disassemble','--no-show-raw-insn',str(elf)],text=True);(p/'notes.txt').write_text(notes);(p/'isa.txt').write_text(isa);parts=re.split(r'^([0-9a-f]+) <([^>]+)>:\n',isa,flags=re.M);arms={};raw={}
for i in range(1,len(parts),3):
 name=parts[i+1]
 if not name.startswith(('_Z20selector_codebook_gu','_Z23selector_scale_reuse_gu')):continue
 key='cachedscale' if name.startswith('_Z23') else 'global';inst=[(int(re.search(r'// ([0-9A-F]+):',x)[1],16),x.split('//')[0].strip(),x) for x in parts[i+2].splitlines() if re.search(r'// ([0-9A-F]+):',x)];raw[key]=inst;block=notes[notes.index('    .name:           '+name):];block=block[:block.index('  - .args:')] if '  - .args:' in block else block;resource={k:int(re.search(r'\.'+k+r':\s*(\d+)',block)[1]) for k in ['vgpr_count','sgpr_count','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','wavefront_size','workgroup_processor_mode']};before=notes[:notes.index('    .name:           '+name)];resource['LDS']=int(re.findall(r'\.group_segment_fixed_size:\s*(\d+)',before)[-1]);assert resource['vgpr_count']==253 and resource['private_segment_fixed_size']==resource['vgpr_spill_count']==resource['sgpr_spill_count']==0 and resource['LDS']==55296;wm=[x[1] for x in inst if 'v_wmma' in x[1]];assert len(wm)==16;arms[key]={'resource':resource,'WMMA':wm};(p/(key+'.isa')).write_text('\n'.join(x[2] for x in inst)+'\n')
assert arms['global']['WMMA']==arms['cachedscale']['WMMA']
# Exact emitted PC receipt: every selected branch justified by full-valid weight row and uniformrefresh=false.
i=raw['cachedscale'];ops={pc:op for pc,op,line in i};order=[pc for pc,op,line in i];idx={pc:j for j,pc in enumerate(order)}
assert ops[0x14b10]=='s_and_b32 s27, s37, 3';assert ops[0x14b18]=='s_cmp_eq_u32 s27, 0';assert ops[0x14b50]=='v_cndmask_b32_e64 v133, 0, 1, s24'
# Nonrefresh: v133=0, therefore cmp_ne(1,v133) truealllanes. Fullweightrows imply invalidrowblockexec=0.
decisions={0x14b6c:False,0x14bc4:False,0x14bd8:True,0x14c0c:False,0x14c64:False,0x14ca0:False,0x14cf8:False,0x14d0c:True,0x14d40:False,0x14d98:True}
path=[];pc=0x14b10
while pc<0x14db0:
 op=ops[pc];path.append({'PC':hex(pc),'op':op})
 if op.startswith('s_cbranch'):
  assert pc in decisions,hex(pc)
  if decisions[pc]:pc=pc+4+4*int(op.split()[1]);continue
 pc=order[idx[pc]+1]
assert not any('global_load_d16' in x['op'] or 'vmcnt(' in x['op'] or 'v_mov_b16' in x['op'] for x in path)
# Invalidweight-row path waits remain deliberately documented, not erased by assertion.
assert ops[0x14be8]=='s_waitcnt vmcnt(0)' and ops[0x14d1c]=='s_waitcnt vmcnt(0)'
post=[(pc,op) for pc,op,line in i if 0x14db0<=pc<0x14f70];assert not any('vmcnt(' in op or 'global_load_d16' in op for pc,op in post)
report={'gate':'PASS for actualM2304/BM128 fullweightrows; no GPU qualification','scope':'20refresh/60reuse K80; q128/q341 querytail doesnotchangeweightrowvalidity; genericpartialweightrow pathNOTqualified','arms':arms,'exactWMMA_register_operands_order':True,'reuse_path_to_endrawprefetch':path,'branch_decisions_taken':{hex(k):v for k,v in decisions.items()},'reuse_half_loads':0,'reuse_prematrix_vmcnt':0,'retained_invalidrow_waits':['0x14be8','0x14d1c'],'no_new_buffers':True,'deviceobject_sha256':hashlib.sha256(elf.read_bytes()).hexdigest(),'ISA_sha256':hashlib.sha256(isa.encode()).hexdigest()};(p/'compile-gate.json').write_text(json.dumps(report,indent=2)+'\n');print(report['gate']);print(json.dumps({k:v['resource'] for k,v in arms.items()},indent=2))
