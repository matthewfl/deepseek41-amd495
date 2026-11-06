#!/usr/bin/env python3
"""Build W32 canonical full-output reference + already-qualified W64 object; no GPU."""
import argparse,fcntl,json,shlex,shutil,subprocess,hashlib
from pathlib import Path
p=argparse.ArgumentParser();p.add_argument('--build',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args();root=Path(__file__).resolve().parents[1];out=a.output.resolve()
subprocess.run(['python3',str(root/'bench/prepare_iq2_gu_ablation.py'),'--build',str(a.build),'--output',str(out/'w32-prep')],check=True)
s=(out/'w32-prep/gu-ablation.cu').read_text();s=s[:s.rindex('#include "')]
h=(root/'bench/iq2_gu_ablation.inc').read_text();h=h[:h.index(' auto resources=')]
h=h.replace('int main()try{','int main(int argc,char **argv)try{\n const int queries=argc>1?std::atoi(argv[1]):128;if(queries!=128&&queries!=341)throw std::runtime_error("q128 or q341 only");')
h=h.replace(' std::vector<int>bounds{0}', ' for(int e=0;e<E;e++){selected[e].clear();for(int n=0;n<queries;n++)selected[e].push_back((e*997+n*17)%N);}\n std::vector<int>bounds{0}')
h=h.replace('if(selected[e].size()!=128)throw std::runtime_error("requires uniform128 expert routes");','')
h=h.replace('desc.push_back(e);','for(int jt=0;jt<(queries+127)/128;jt++)desc.push_back(e|(jt<<16));')
extra=r'''
 const dim3 grid(M/128,desc.size());const size_t count=src.size()*M;
 Allocation base(count*4),cand(count*4),bh(count*2),ch(count*2),reference(count*4),referenceh(count*2);
 bool hidden_only=false;
 auto launch=[&](int arm,bool bf=false){
  if(arm==0){if(bf)mmb_routed_glu_kernel<128,128,32,64,2,true><<<grid,256>>>((uint8_t*)bg.p,(uint8_t*)bu.p,nullptr,nullptr,size_t(M)*K*2,(uint16_t*)x.p,(float*)reference.p,(uint16_t*)referenceh.p,true,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,10.f);
   else mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true><<<grid,256>>>((uint8_t*)g.p,(uint8_t*)u.p,nullptr,nullptr,qb,(uint16_t*)x.p,(float*)base.p,(uint16_t*)bh.p,!hidden_only,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,10.f);CK(hipGetLastError());}
  else CK(ds41_compact_gu64_launch((uint8_t*)g.p,(uint8_t*)u.p,qb,(uint16_t*)x.p,(float*)cand.p,(uint16_t*)ch.p,!hidden_only,(int*)ds.p,(int*)dd.p,(int*)db.p,(uint32_t*)de.p,M,K,desc.size(),10.f));
 };
 for(int arm=0;arm<2;arm++){hipFuncAttributes at{};const void*fn=arm?ds41_compact_gu64_function():(const void*)mmb_routed_glu_kernel<128,128,32,64,32+GGML_TYPE_IQ2_XXS,true>;CK(hipFuncGetAttributes(&at,fn));printf("RESOURCE arm%d threads%d registers%d LDS%zu private%zu\n",arm,arm?512:256,at.numRegs,at.sharedSizeBytes,at.localSizeBytes);}
 auto full_equal=[&](void*l,void*r,size_t bytes,const char*label){std::vector<uint8_t>a(bytes),b(bytes);CK(hipMemcpy(a.data(),l,bytes,hipMemcpyDeviceToHost));CK(hipMemcpy(b.data(),r,bytes,hipMemcpyDeviceToHost));if(a!=b)throw std::runtime_error(label);printf("CHECK %s bytes%zu bitexact1\n",label,bytes);};
 launch(0);launch(1);launch(0,true);CK(hipDeviceSynchronize());full_equal(base.p,cand.p,count*4,"w32_vs_w64_F32");full_equal(bh.p,ch.p,count*2,"w32_vs_w64_BF16_hidden");full_equal(base.p,reference.p,count*4,"w32_vs_CPUdecoded_BF16_GEMM");full_equal(bh.p,referenceh.p,count*2,"hidden_vs_CPUdecoded_BF16_GEMM");
 std::vector<float>actual(count);CK(hipMemcpy(actual.data(),cand.p,count*4,hipMemcpyDeviceToHost));double norm=0,error=0;bool nonzero=false;for(float v:actual){if(!std::isfinite(v))throw std::runtime_error("nonfinite output");nonzero|=v!=0;}
 if(!nonzero)throw std::runtime_error("zero output");
 std::vector<float>rg(K),ru(K);
 for(int spot=0;spot<32;spot++){const int e=spot%E,qr=(spot*37)%queries,m=(spot*71)%M,token=selected[e][qr];dequantize_row_iq2_xxs((block_iq2_xxs*)(qg.data()+(size_t(e)*M+m)*qb/M),rg.data(),K);dequantize_row_iq2_xxs((block_iq2_xxs*)(qu.data()+(size_t(e)*M+m)*qb/M),ru.data(),K);double vg=0,vu=0;for(int k=0;k<K;k++){double xv=float(hx[size_t(token)*K+k]);vg+=double(ggml_bf16_to_fp32(ggml_fp32_to_bf16(rg[k])))*xv;vu+=double(ggml_bf16_to_fp32(ggml_fp32_to_bf16(ru[k])))*xv;}vg=std::min(vg,10.0);vu=std::clamp(vu,-10.0,10.0);double expected=vg/(1+std::exp(-vg))*vu;double diff=actual[(size_t(e)*queries+qr)*M+m]-expected;error+=diff*diff;norm+=expected*expected;}
 if(error/std::max(norm,1e-30)>1e-9)throw std::runtime_error("FP64 GU spot reference");printf("CHECK FP64spots32 NMSE%.12g CPUdecoded_words%zu queries%d\n",error/std::max(norm,1e-30),checked,queries);
 auto immutable=[&](void*ptr,const void*src,size_t bytes){std::vector<uint8_t>got(bytes);CK(hipMemcpy(got.data(),ptr,bytes,hipMemcpyDeviceToHost));if(memcmp(got.data(),src,bytes))throw std::runtime_error("input mutated");};
 immutable(g.p,qg.data(),qg.size());immutable(u.p,qu.data(),qu.size());immutable(x.p,hx.data(),hx.size()*2);immutable(ds.p,src.data(),src.size()*4);immutable(dd.p,dst.data(),dst.size()*4);immutable(db.p,bounds.data(),bounds.size()*4);immutable(de.p,desc.data(),desc.size()*4);
 hidden_only=true;
 for(int arm=0;arm<2;arm++)for(int w=0;w<3;w++)launch(arm);CK(hipDeviceSynchronize());
 for(int arm:{0,1,1,0}){double calibration=event_ms([&]{launch(arm);},3);int repeat=int(std::ceil(330/calibration));hipEvent_t begin,end;CK(hipEventCreate(&begin));CK(hipEventCreate(&end));float elapsed=0;do{CK(hipEventRecord(begin));for(int n=0;n<repeat;n++)launch(arm);CK(hipEventRecord(end));CK(hipEventSynchronize(end));CK(hipEventElapsedTime(&elapsed,begin,end));if(elapsed<300)repeat=int(std::ceil(repeat*330.0/elapsed));}while(elapsed<300);printf("ABBA hidden_only1 arm%d queries%d launches%d elapsed_ms%.6f mean_ms%.9g\n",arm,queries,repeat,elapsed,elapsed/repeat);CK(hipEventDestroy(begin));CK(hipEventDestroy(end));}
 immutable(g.p,qg.data(),qg.size());immutable(u.p,qu.data(),qu.size());immutable(x.p,hx.data(),hx.size()*2);immutable(ds.p,src.data(),src.size()*4);immutable(dd.p,dst.data(),dst.size()*4);immutable(db.p,bounds.data(),bounds.size()*4);immutable(de.p,desc.data(),desc.size()*4);printf("PASS canonical IQ2 GU same BM128 BN128 WTM32 WTN64 q%d hiddenBF16 nonzero immutable1\n",queries);return 0;
}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
'''
abi='extern "C" const void *ds41_compact_gu64_function();\nextern "C" hipError_t ds41_compact_gu64_launch(const uint8_t*,const uint8_t*,size_t,const uint16_t*,float*,uint16_t*,bool,const int32_t*,const int32_t*,const int32_t*,const uint32_t*,int,int,int,float);\n'
inc=out/'fixture.inc';inc.write_text(abi+h+extra);src=out/'fixture-w32.cu';src.write_text(s+'#include "'+str(inc)+'"\n')
plan=json.loads((out/'w32-prep/plan.json').read_text());cmd=plan['compile'];cmd[cmd.index(str(out/'w32-prep/gu-ablation.cu'))]=str(src);cmd[cmd.index('-o')+1]=str(out/'fixture-w32.o')
link=plan['link'];link[link.index(str(out/'w32-prep/gu-ablation.o')):link.index(str(out/'w32-prep/gu-ablation.o'))+1]=[str(out/'fixture-w32.o'),str(out/'compact-gu-wave64.o')];link[link.index('-o')+1]=str(out/'fixture');link=[v.replace(str(out/'w32-prep'),str(out)) for v in link]
(out/'fixture-plan.json').write_text(json.dumps({'compile':cmd,'link':link,'source_sha256':hashlib.sha256(src.read_bytes()).hexdigest(),'inc_sha256':hashlib.sha256(inc.read_bytes()).hexdigest(),'GPU_executed':False},indent=2)+'\n')
with (Path.home()/'.cache/ds41-gpu.lock').open('a') as lock:
 fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
 lib=a.build/'runtime/deps/llama.cpp/ggml/src'
 for src in [lib/'ggml-hip/libggml-hip.so.0',lib/'libggml-base.so.0']:shutil.copyfile(src.resolve(),out/src.name)
 with (out/'fixture-build.log').open('w') as log:
  subprocess.run(cmd,cwd=a.build,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=180);subprocess.run(link,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=30)
print('FIXTURE BUILD COMPLETE; no GPU executed')
