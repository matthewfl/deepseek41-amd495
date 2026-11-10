#!/usr/bin/env python3
"""CPU-only paired late-ID raster generator. Never initializes HIP or runs GPU."""
import hashlib,json,pathlib,subprocess
root=pathlib.Path.home()/'.cache/ds41-runs';p=root/'iree-qb-late-raster-reproduce-v1';p.mkdir(exist_ok=False)
source=next((root/'iree-qb-compile-v2/dump').glob('*.optimized.ll'))
assert hashlib.sha256(source.read_bytes()).hexdigest()=='048946049d36d6aeee140a80b36ea3efc681761861321755c7bbee38ae72eec8'
s=source.read_text();assert s.count('nocreateundeforpoison ')==4;s=s.replace('nocreateundeforpoison ','')
s=s.replace('make.buffer.rsrc.p7.p1.i32','make.buffer.rsrc.p7.p1.i64')
for extent in [5242880,83886080,134217728]:
 old=f'i16 0, i32 {extent}, i32 822243328';assert s.count(old)==1;s=s.replace(old,f'i16 0, i64 {extent}, i32 822243328')
old='(ptr addrspace(1) readnone, i16, i32, i32) #3';assert s.count(old)==1;s=s.replace(old,'(ptr addrspace(1) readnone, i16, i64, i32) #3')
a='  %14 = tail call range(i32 0, 4096) i32 @llvm.amdgcn.workgroup.id.x()'
b='''  %raster.raw = tail call range(i32 0, 4096) i32 @llvm.amdgcn.workgroup.id.x()
  %raster.low = and i32 %raster.raw, 15
  %raster.weights = shl i32 %raster.low, 8
  %raster.tokens = lshr i32 %raster.raw, 4
  %14 = or i32 %raster.weights, %raster.tokens'''
assert s.count(a)==1
commands=[]
for arm,ir in [('baseline',s),('mapped',s.replace(a,b))]:
 (p/(arm+'.ll')).write_text(ir)
 for cmd in [['/usr/bin/llc','-march=amdgcn','-mcpu=gfx1151','-filetype=obj',str(p/(arm+'.ll')),'-o',str(p/(arm+'.o'))],['/opt/rocm/llvm/bin/ld.lld','-shared',str(p/(arm+'.o')),'-o',str(p/(arm+'.hsaco'))]]:
  commands.append(cmd);subprocess.run(cmd,check=True)
cmd=['/opt/rocm/bin/hipcc','-O3','-UNDEBUG','-std=c++17','--offload-arch=gfx1151',str(pathlib.Path(__file__).with_name('check_iree_qb_late_raster.cpp')),'-L/opt/rocm/lib','-Wl,-rpath,/opt/rocm/lib','-lhipblas','-lopenblas','-o',str(p/'host')]
commands.append(cmd);subprocess.run(cmd,check=True)
(p/'commands.json').write_text(json.dumps(commands,indent=2)+'\n')
print(p)
