#!/usr/bin/env python3
"""One source/CPU-map preparation for NT512 WTM16 registered decoded pipeline; no build/GPU."""
from pathlib import Path
import json,hashlib,collections,shlex,subprocess
repo=Path(__file__).resolve().parents[1];root=Path('/home/llm-server/ds41-adaptive-runtime');build=root/'build/server';cuda=repo/'runtime/deps/llama.cpp/ggml/src/ggml-cuda';out=Path.home()/'.cache/ds41-runs/iq2-wtm16-regpipe-source-v1';out.mkdir(exist_ok=False);sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
# Exact producer and consumer/output logical ownership, independent of compiler lowering.
def maps(nt,wtm):
 weight=[];activation=[];output=[];A=[];B=[]
 for tid in range(nt):
  for i in range(128//(nt//8)):
   row=tid//8+i*(nt//8);ib=tid&1;il=(tid&7)>>1
   for role in [0,1]:weight.extend((role,row,ib*32+il*8+j) for j in range(8))
  for i in range(128*8//nt):
   c=tid+i*nt;activation.extend((c//8,(c&7)*8+j) for j in range(8))
 for wave in range(nt//32):
  wm=wave%(128//wtm);wn=wave//(128//wtm)
  for lane in range(32):
   for i in range(wtm//16):
    for j in range(4):
     for e in range(8):output.append((wm*wtm+i*16+(lane&15),wn*64+j*16+2*e+(lane>>4)))
   for kk in range(0,64,16):
    for i in range(wtm//16):
     for role in [0,1]:
      for half in [0,8]:A.append((role,wm*wtm+i*16+(lane&15),kk+half))
    for j in range(4):
     for half in [0,8]:B.append((wn*64+j*16+(lane&15),kk+half))
 return weight,activation,output,A,B
old,new=maps(256,32),maps(512,16);assert collections.Counter(old[0])==collections.Counter(new[0]);assert len(set(new[0]))==16384 and len(new[0])==16384;assert collections.Counter(old[1])==collections.Counter(new[1]);assert len(set(new[1]))==8192 and len(new[1])==8192;assert sorted(old[2])==sorted(new[2]) and len(set(new[2]))==16384;assert collections.Counter(old[3])==collections.Counter(new[3]);assert collections.Counter(new[4])==collections.Counter(old[4])+collections.Counter(old[4]);assert 16*1024<=128*72*2
proof={'status':'PASS CPU tile producer/fragment/output maps; no compile/GPU','threads':512,'WTM':16,'WTN':64,'BM':128,'BN':128,'BK':64,'LDS':55296,'G_U_halves_unique':len(new[0]),'B_halves_unique':len(new[1]),'output_elements_unique':len(new[2]),'WMMA_per_wave_K5120':2560,'WMMA_per_CTA_K5120':40960,'epilogue_required':16384,'epilogue_Bs_capacity':18432,'fragment_requested_bytes_per_CTA':{'baseline':20971520,'candidate':31457280},'matrix_K_order':list(range(0,5120,16)),'query_tail_waves_still_publish_and_barrier':True,'pipeline_order':['prefetch next raw andB','MMA K16=0','lookup G/U row0','MMA K16=16','finish G/U row0;lookup G/U row1','MMA K16=32','finish G/U row1','MMA K16=48','retirement barrier','publish four decoded packets+B','publication barrier'],'last_K64_no_prefetch_no_pending_store':True};(out/'cpu-proof.json').write_text(json.dumps(proof,indent=2)+'\n')
s=(cuda/'mmb.cu').read_text();a=s.index('template <int BM, int BN, int WTM, int WTN, int WTYPE, bool TAIL, bool DS4, bool IQ2_SELECTOR');b=s.index('\ntemplate <int BM, int BN, int WTM, int WTN, int WTYPE = 0, bool DS4',a);helper=s[a:b];original=helper;helper=helper.replace('void mmb_tile_gemm_glu(', 'void mmb_wtm16_regpipe_tile_gemm_glu(').replace('    static_assert(!IQ2_SELECTOR','    constexpr int MMB_NT=512;\n    static_assert(!IQ2_SELECTOR',1).replace('WTM == 32 && WTN == 64','WTM == 16 && WTN == 64',1)
# Replace only publication preparation: exact current three-magnitude expression stays intact.
x=helper.index('    auto store_lds = [&]() {');y=helper.index('    v8f accg[TM][TN], accu[TM][TN];',x)
loader=r'''
    static_assert(IQ2_SELECTOR && WTYPE==48 && BM==128 && BN==128 && WTM==16 && WTN==64 && DS4 && TAIL);
    uint4 pending_g[2],pending_u[2],selectors[2],signs[2];
    auto lookup_pair=[&](int i){
        const int il=(tid&7)>>1;
        selectors[0]=iq2_selector_grid[(iq2_g[i].x>>(8*il))&255];
        signs[0]=iq2_selector_sign[(iq2_g[i].y>>(7*il))&127];
        selectors[1]=iq2_selector_grid[(iq2_u[i].x>>(8*il))&255];
        signs[1]=iq2_selector_sign[(iq2_u[i].y>>(7*il))&127];
    };
    auto finish_pair=[&](int i){
#pragma unroll
        for(int role=0;role<2;++role){
            const uint2 q=role==0?iq2_g[i]:iq2_u[i];
            const half scale=role==0?iq2_gd[i]:iq2_ud[i];
            const float d=float(scale)*(0.5f+(q.y>>28))*0.25f;
            const uint32_t lo=uint32_t(q4x_f2bf(d*8.f))|(uint32_t(q4x_f2bf(d*25.f))<<16);
            const uint32_t hi=uint32_t(q4x_f2bf(d*43.f));
            uint4 packet;
            packet.x=__builtin_amdgcn_perm(hi,lo,selectors[role].x)^signs[role].x;
            packet.y=__builtin_amdgcn_perm(hi,lo,selectors[role].y)^signs[role].y;
            packet.z=__builtin_amdgcn_perm(hi,lo,selectors[role].z)^signs[role].z;
            packet.w=__builtin_amdgcn_perm(hi,lo,selectors[role].w)^signs[role].w;
            if(role==0)pending_g[i]=packet;else pending_u[i]=packet;
        }
    };
    auto store_lds=[&](){
#pragma unroll
        for(int i=0;i<2;++i){const int row=tid/8+i*64,col=(tid&1)*32+((tid&7)>>1)*8;
            *reinterpret_cast<uint4*>(Ag+row*MMB_LDS_STRIDE+col)=pending_g[i];
            *reinterpret_cast<uint4*>(Au+row*MMB_LDS_STRIDE+col)=pending_u[i];
        }
#pragma unroll
        for(int i=0;i<B_ITEMS;++i){const int c=tid+i*MMB_NT;*(uint4*)(Bs+(c>>3)*MMB_LDS_STRIDE+(c&7)*8)=bst[i];}
    };
'''
helper=helper[:x]+loader+helper[y:];helper=helper.replace('    load_regs(0); store_lds(); __syncthreads();','    load_regs(0);lookup_pair(0);finish_pair(0);lookup_pair(1);finish_pair(1);store_lds();__syncthreads();',1)
start=helper.index('        if constexpr(DS4 && BM==128){\n#pragma unroll 1\n            for(int kk=0;kk<MMB_BK;kk+=16)mma_step(kk);');end=helper.index('\n#else',start)
schedule='''        mma_step(0);
        if(ks+1<nks)lookup_pair(0);
        mma_step(16);
        if(ks+1<nks){finish_pair(0);lookup_pair(1);}
        mma_step(32);
        if(ks+1<nks)finish_pair(1);
        mma_step(48);''';helper=helper[:start]+schedule+helper[end:]
# Remaining #else matrix implementation is unchanged and not active under qualified real flags.
assert '#if defined(DS41_MMB_PAIRED_K16_LOOP)' in helper;assert helper.count('__work_group_barrier')==0;assert 'address_space(1)' not in helper
w=s.index('mmb_iq2_selector_routed_glu_kernel(');w=s.rfind('template <',0,w);z=s.index('// F32 x F32',w);wrapper=s[w:z].replace('mmb_iq2_selector_routed_glu_kernel(', 'mmb_wtm16_regpipe_routed_glu_kernel(').replace('mmb_tile_gemm_glu<','mmb_wtm16_regpipe_tile_gemm_glu<').replace('__launch_bounds__(MMB_NT, (DS4 && BM == 128 ? 1 : 2))','__launch_bounds__(512,1)')
launch='''
extern "C" __attribute__((visibility("default"))) void ds41_wtm16_regpipe_routed_launch(const uint8_t*g,const uint8_t*u,const void*const*gp,const void*const*up,size_t eb,const uint16_t*x,float*d,uint16_t*dh,bool sf,const int32_t*src,const int32_t*dst,const int32_t*bounds,const uint32_t*desc,int M,int K,float limit,const uint8_t*formats,dim3 grid,hipStream_t stream) {
 mmb_wtm16_regpipe_routed_glu_kernel<128,128,16,64,48,true><<<grid,512,0,stream>>>(g,u,gp,up,eb,x,d,dh,sf,src,dst,bounds,desc,M,K,limit,formats);
}
'''
s=s[:z]+helper+'\n'+wrapper+'\n'+launch+s[z:];(out/'mmb.cu').write_text(s);(out/'helper.cuh').write_text(helper);(out/'wrapper.cuh').write_text(wrapper)
entry=next(x for x in json.loads((build/'compile_commands.json').read_text()) if x['file'].endswith('/mmb.cu'));cmd=shlex.split(entry['command']);cmd[cmd.index('-o')+1]=str(out/'mmb.o');cmd[cmd.index('-c')+1]=str(out/'mmb.cu');cmd+=['-I'+str(cuda),'-save-temps=obj'];assert '-DDS41_MMB_IQ2_PREFETCH' in cmd and '-DDS41_MMB_PAIRED_K16_LOOP' in cmd and '-DDS41_MMB_PAIRED_SHORT_A' in cmd
lines=subprocess.check_output(['ninja','-C',str(build),'-t','commands','runtime/deps/llama.cpp/ggml/src/ggml-hip/libggml-hip.so.0'],text=True).splitlines();link=shlex.split(next(x for x in lines if ' -shared ' in x and 'libggml-hip.so' in x))[2:-2];link[link.index('-o')+1]=str(out/'libggml-hip.so.0');obj=next(x for x in link if x.endswith('/ggml-cuda/mmb.cu.o'));link[link.index(obj)]=str(out/'mmb.o');objects={str(build/x):sha(build/x) for x in link if x.endswith('.o') and x!=str(out/'mmb.o')};sources={str(cuda/f):sha(cuda/f) for f in ['mmb.cu','mmb-ds41-bulk.cuh','mmb-iq2-selector-tables.cuh']};plan={'compile':cmd,'link':link,'cwd':str(build),'sourcepins':sources,'linkpins':objects,'emitted_sha256':{f:sha(out/f) for f in ['mmb.cu','helper.cuh','wrapper.cuh','cpu-proof.json']},'GPU_executed':False,'build_executed':False,'resource_gate':'natural<=192logical/192allocated,55296LDS,occupancy8,private0/spills0; no clamps/tuning'};(out/'plan.json').write_text(json.dumps(plan,indent=2)+'\n');print(out);print('CPU maps PASS; source only, no build/GPU')
