#!/usr/bin/env python3
"""Offline resources/ISA only. Count the entire K64 loop SCC, not just decode."""
import collections, hashlib, json, pathlib, re, subprocess, sys

p=pathlib.Path(sys.argv[1]);llvm=pathlib.Path('/opt/rocm/lib/llvm/bin')
elf=p/'probe-hip-amdgcn-amd-amdhsa-gfx1151.out'
notes=subprocess.check_output([str(llvm/'llvm-readobj'),'--notes',str(elf)],text=True)
isa=subprocess.check_output([str(llvm/'llvm-objdump'),'--disassemble','--no-show-raw-insn',str(elf)],text=True)
(p/'notes.txt').write_text(notes);(p/'isa.txt').write_text(isa)
parts=re.split(r'^([0-9a-f]+) <([^>]+)>:\n',isa,flags=re.M);arms={}
def reach(start, edges):
    seen=set();stack=[start]
    while stack:
        x=stack.pop()
        if x in seen:continue
        seen.add(x);stack.extend(edges.get(x,[]))
    return seen
for i in range(1,len(parts),3):
    name=parts[i+1]
    if 'cooperative_mag_gu' in name:arm='candidate'
    elif 'mmb_iq2_selector_routed_glu_kernel' in name:arm='baseline'
    else:continue
    inst=[]
    for line in parts[i+2].splitlines():
        m=re.search(r'// ([0-9A-F]+):',line)
        if m:inst.append((int(m[1],16),line.split('//')[0].strip()))
    before=notes[:notes.index('    .name:           '+name)]
    block=notes[notes.index('    .name:           '+name):]
    block=block[:block.index('  - .args:')] if '  - .args:' in block else block
    res={k:int(re.search(r'\.'+k+r':\s*(\d+)',block)[1]) for k in ['vgpr_count','sgpr_count','private_segment_fixed_size','vgpr_spill_count','sgpr_spill_count','wavefront_size','workgroup_processor_mode']}
    res['LDS']=int(re.findall(r'\.group_segment_fixed_size:\s*(\d+)',before)[-1])
    edges={};reverse=collections.defaultdict(list)
    for j,(pc,op) in enumerate(inst):
        succ=[]
        if re.match(r's_(?:cbranch_\w+|branch)\s',op):
            v=int(op.split()[1],0);v=v-65536 if v>=32768 else v
            succ.append(pc+4+4*v)
        if not op.startswith(('s_branch ','s_endpgm')) and j+1<len(inst):succ.append(inst[j+1][0])
        edges[pc]=succ
        for target in succ:reverse[target].append(pc)
    w=[pc for pc,op in inst if 'v_wmma' in op];assert len(w)==16
    scc=reach(w[0],edges)&reach(w[0],reverse)
    assert all(pc in scc for pc in w)
    loop=[(pc,op) for pc,op in inst if pc in scc]
    counts=collections.Counter(op.split()[0] for pc,op in loop)
    inner=[]
    for pc,op in loop:
        if not re.match(r's_(?:cbranch_\w+|branch)\s',op):continue
        v=int(op.split()[1],0);v=v-65536 if v>=32768 else v;target=pc+4+4*v
        if target<=min(w) and pc>=max(w):inner.append((pc-target,target,pc))
    _,start,end=min(inner)
    matrix=[(pc,op) for pc,op in loop if start<=pc<=end]
    assert sum('v_wmma' in op for pc,op in matrix)==16
    matrix_counts=collections.Counter(op.split()[0] for pc,op in matrix)
    weighted=counts+collections.Counter({k:3*v for k,v in matrix_counts.items()})
    # q4x software BF16 RNE has a 0x7fff add3, distinct from epilogue work.
    rne=[(hex(pc),op) for pc,op in loop if 'v_add3_u32' in op and '0x7fff' in op]
    scratch=[(hex(pc),op) for pc,op in inst if op.startswith('scratch_')]
    arms[arm]={'symbol':name,'resources':res,'WMMA_ops':[op for pc,op in inst if 'v_wmma' in op],
               'whole_K64_loop_CFG_SCC_PC_bounds':[hex(min(scc)),hex(max(scc))],
               'whole_K64_loop_static_instructions':len(loop),
               'whole_K64_loop_static_VALU_encodings':sum(v for k,v in counts.items() if k.startswith('v_')),
               'whole_K64_loop_static_op_counts':dict(counts),'loop_RNE_add3':rne,
               'K16_loop_PC_bounds':[hex(start),hex(end)],
               'K16_loop_static_op_counts':dict(matrix_counts),
               'four_K16_weighted_static_op_counts':dict(weighted),
               'four_K16_weighted_static_VALU_encodings':sum(v for k,v in weighted.items() if k.startswith('v_')),
               'actual_scratch_instructions':scratch,
               'whole_K64_loop_instruction_listing':[(hex(pc),op) for pc,op in loop]}
    (p/(arm+'.isa')).write_text('\n'.join(hex(pc)+' '+op for pc,op in inst)+'\n')
assert arms['baseline']['resources']['vgpr_count']==253
assert arms['baseline']['resources']['private_segment_fixed_size']==0
assert len(arms['baseline']['loop_RNE_add3'])==24
assert len(arms['candidate']['loop_RNE_add3'])==6
assert arms['baseline']['resources']['LDS']==55296
res=arms['candidate']['resources']
report={'scope':'COMPILE/ISA ONLY; no GPU execution or numerical qualification',
        'gate':'FAIL private/spills/LDS; no GPU',
        'resource_gate_pass':res['private_segment_fixed_size']==res['vgpr_spill_count']==res['sgpr_spill_count']==0 and res['vgpr_count']<=253 and res['LDS']==55296 and not arms['candidate']['actual_scratch_instructions'],
        'net_dynamic_issued_instruction_reduction_established':False,
        'count_scope':'All static nodes in the strongly connected CFG component containing all16WMMA encodings. Includes rawprefetch, producers, consumers, allrefresh/invalid/tail branches and their addressing/LDS/scratch. Not a selected dynamicpath or cycle model; VOPD isoneencoding.',
        'arms':arms,'deviceobject_sha256':hashlib.sha256(elf.read_bytes()).hexdigest()}
if report['resource_gate_pass']:report['gate']='Resources PASS only; materiality/numerical gates not passed; no GPU authorization'
(p/'compile-gate.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({'gate':report['gate'],'arms':{a:{'resources':v['resources'],'loop_static_VALU':v['whole_K64_loop_static_VALU_encodings'],'RNE_add3':len(v['loop_RNE_add3']),'scratch_instructions':len(v['actual_scratch_instructions'])} for a,v in arms.items()}},indent=2))
