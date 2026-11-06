#!/usr/bin/env python3
"""Build matched rawGU control; never launches GPU kernels. Coordinate flock externally."""
import argparse,json,pathlib,shlex,hashlib,subprocess,shutil,fcntl
p=argparse.ArgumentParser();p.add_argument('--build',type=pathlib.Path,required=True);p.add_argument('--output',type=pathlib.Path,required=True);p.add_argument('--build-now',action='store_true');a=p.parse_args();root=pathlib.Path(__file__).resolve().parents[1];out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
e=next(x for x in json.loads((a.build/'compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'));original=pathlib.Path(e['file']);text=original.read_text();start=text.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4,');end=text.index('\ntemplate <',start+10);ref=text[start:end].replace('void mmb_tile_gemm_glu(', 'void reference_tile_gemm_glu(',1);ep=ref.index('    float * stg =');ref=ref[:ep]+'''    // Identical raw F32 gate/up observable boundary in both arms.
#pragma unroll
    for(int i=0;i<TM;++i)
#pragma unroll
     for(int j=0;j<TN;++j)
#pragma unroll
      for(int e=0;e<8;++e){const int row=wm*WTM+i*16+(lane&15),col=wn*WTN+j*16+2*e+(lane>>4);
       if(row<a_rows&&col<n_cols){D[size_t(col)*M+row]=accg[i][j][e];reinterpret_cast<float*>(Dh)[size_t(col)*M+row]=accu[i][j][e];}}
}\n'''
probe='\n'.join(x for x in (root/'bench/compact_gu_async_weight_ring_probe.cu').read_text().splitlines() if not x.startswith('#include'))
host=(root/'bench/compact_gu_wave_specialized_host.inc').read_text().replace('ProbeBuffer g(qbytes)', 'ProbeBuffer protocol(E*4),g(qbytes)')
host=host.replace('compact_gu_wave_specialized_probe<<<E,384>>>','compact_gu_async_weight_ring_probe<<<E,384>>>').replace('(float*)cu.p,N,M);','(float*)cu.p,N,M,(unsigned*)protocol.p);')
host=host.replace(' base();next();PCHECK(hipDeviceSynchronize());',''' auto check_status=[&]{std::vector<unsigned> s(E);PCHECK(hipMemcpy(s.data(),protocol.p,E*4,hipMemcpyDeviceToHost));for(auto x:s)if(x)throw std::runtime_error("async protocol abort: output invalid, no timing permitted");};
 base();next();PCHECK(hipDeviceSynchronize());check_status();''')
host=host.replace('(const void*)compact_gu_wave_specialized_probe','(const void*)compact_gu_async_weight_ring_probe')
host=host.replace('times[arm].push_back(ms);','check_status();times[arm].push_back(ms);')
host=host.replace('for(int tail: {128,97,64})', 'for(int tail: {97,64,128})').replace(' for(void*p:{bg.p,bu.p,cg.p,cu.p})', ' PCHECK(hipMemset(protocol.p,0,E*4));\n for(void*p:{bg.p,bu.p,cg.p,cu.p})')
host=host.replace('qbytes*2+hx.size()*2+ids.size()*4+words*16','qbytes*2+hx.size()*2+ids.size()*4+words*16+E*4')
(out/'host.inc').write_text(host);source=out/'control.cu';source.write_text(text+'\n'+ref+'\n'+probe+'\n#include "'+str(out/'host.inc')+'"\n')
cmd=shlex.split(e['command']);cmd[cmd.index('-o')+1]=str(out/'control.o');cmd[cmd.index('-c')+1]=str(source);cmd+=['-I'+str(original.parent)];lib=a.build/'runtime/deps/llama.cpp/ggml/src';link=[cmd[0],'--offload-arch=gfx1151',str(out/'control.o'),'-L'+str(out),'-l:libggml-hip.so.0','-l:libggml-base.so.0','-L/opt/rocm/lib','-lamdhip64','-Wl,-rpath,'+str(out)+':/opt/rocm/lib','-o',str(out/'control')]
plan={'compile':cmd,'link':link,'cwd':e['directory'],'source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),'original_mmb_sha256':hashlib.sha256(text.encode()).hexdigest(),'harness_sha256':hashlib.sha256(host.encode()).hexdigest(),'scope':'rawF32G/U exact256independentweighttiles,sharedcached128-rowX;N128/97/64;allprotocolentryinitincluded;notfullFFN'};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n')
if a.build_now:
 with (pathlib.Path.home()/'.cache/ds41-gpu.lock').open('a') as lease:
  fcntl.flock(lease,fcntl.LOCK_EX|fcntl.LOCK_NB)
  hashes={}
  for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:
   dest=out/src.name;shutil.copyfile(src.resolve(),dest);hashes[dest.name]=hashlib.sha256(dest.read_bytes()).hexdigest()
  (out/'libraries.json').write_text(json.dumps(hashes,indent=2)+'\n')
  with (out/'compile.log').open('w') as log:subprocess.run(cmd,cwd=e['directory'],stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180);subprocess.run(link,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=45)
print(out/'plan.json')
