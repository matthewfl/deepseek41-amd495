// Independent integer protocol LOCAL-FENCE control; baseline remains unchanged. No GEMM/quantizer.
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdint>
#include <stdexcept>
#include <vector>
#define H(x) do{auto hip_status=(x);if(hip_status!=hipSuccess)throw std::runtime_error(hipGetErrorString(hip_status));}while(0)
constexpr int NT=384,STAGES=2,ROWS=128,PITCH=40,KPACKETS=160,BLOCKS=256;
struct Status{uint64_t checksum;uint32_t completed,terminated;};
__device__ __forceinline__ unsigned acquire(unsigned*p){return __hip_atomic_load(p,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);}
__device__ __forceinline__ void drain(){asm volatile("s_waitcnt lgkmcnt(0)":::"memory");}
__device__ __forceinline__ void local_release(){
 __builtin_amdgcn_fence(__ATOMIC_RELEASE,"workgroup","local");
 __builtin_amdgcn_wave_barrier();
}
__device__ __forceinline__ void abort_ring(unsigned*abort,unsigned*errors,unsigned bit){__hip_atomic_fetch_or(abort,bit,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);atomicOr(errors+blockIdx.x,bit);}
__device__ __forceinline__ bool wait_at_least(unsigned*counter,unsigned target,unsigned*abort,unsigned*errors){
 unsigned failed=0;if((threadIdx.x&31)==0){unsigned spin=0;while(acquire(counter)<target){if(acquire(abort)){failed=1;break;}if(++spin==(1u<<20)){abort_ring(abort,errors,2);failed=1;break;}asm volatile("s_sleep 0");}if(acquire(abort))failed=1;}
 unsigned broadcast=__shfl(failed,0,32);
 // ALL lanes fence after leader polling/broadcast, including initial success.
 __builtin_amdgcn_wave_barrier();
 __builtin_amdgcn_fence(__ATOMIC_ACQUIRE,"workgroup","local");
 return broadcast==0;
}
__device__ __forceinline__ uint16_t value(int block,int packet,int role,int row,int col,int seed){return uint16_t(1+block*17+packet*31+role*5003+row*97+col*13+seed*23);}
__global__ __launch_bounds__(NT,1) void iq2_integer_consumer_b_ring(Status*out,unsigned*final,unsigned*errors,int ncols,int delays,int seed,bool inject_abort){
 __shared__ __align__(16) uint16_t weights[STAGES*2*ROWS*PITCH];
 __shared__ unsigned arrived[STAGES],ready[STAGES],retired[STAGES],abort;
 __shared__ __align__(16) uint16_t bt[2*ROWS*PITCH];
 __shared__ unsigned ba[2],br[2];
 int tid=threadIdx.x,lane=tid&31;for(int i=tid;i<2*ROWS*PITCH;i+=NT)bt[i]=0xBAD;for(int i=tid;i<STAGES*2*ROWS*PITCH;i+=NT)weights[i]=0xBAD;
 if(tid==0){for(int s=0;s<STAGES;s++)arrived[s]=ready[s]=retired[s]=ba[s]=br[s]=0;abort=0;}
 __syncthreads(); // The only common CTA barrier in this protocol.
 uint64_t checksum=0;unsigned complete=0;
 if(tid<128){int pw=tid/32;
  for(int k=0;k<KPACKETS;k++){int s=k%2;unsigned g=k/2+1;
   if(!wait_at_least(retired+s,8*(g-1),&abort,errors))break;
   int delay=(delays&&pw==((delays==1)?0:3)&&k%17==0)?32:0;for(int j=0;j<delay;j++)asm volatile("s_sleep 0");
#pragma unroll
   for(int ri=0;ri<4;ri++){int row=tid/4+ri*32,il=tid&3;
#pragma unroll
    for(int role=0;role<2;role++)
#pragma unroll
     for(int j=0;j<8;j++){int col=il*8+j;weights[((s*2+role)*ROWS+row)*PITCH+col]=value(blockIdx.x,k,role,row,col,seed);}}
   drain();local_release();if(lane==0)__hip_atomic_fetch_add(arrived+s,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);
   if(pw==0){if(!wait_at_least(arrived+s,4*g,&abort,errors))break;local_release();if(lane==0)__hip_atomic_store(ready+s,g,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);}
   ++complete;
  }
 }else{int cw=(tid-128)/32;bool active=(cw/4)*64<ncols;int row=(cw%4)*32+lane;
  for(int k=0;k<KPACKETS;k++){int s=k%2;unsigned g=k/2+1;
   if(inject_abort&&k==9&&cw==7&&lane==0)abort_ring(&abort,errors,1);
   // Consumer-only unique B ownership; no producer touches B.
   if(!wait_at_least(br+s,8*(g-1),&abort,errors))break;
   int c=tid-128,brow=c/2,bcol=(c%2)*16;
#pragma unroll
   for(int j=0;j<16;j++)bt[(s*ROWS+brow)*PITCH+bcol+j]=value(blockIdx.x,k,2,brow,bcol+j,seed);
   drain();local_release();if(lane==0)__hip_atomic_fetch_add(ba+s,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);
   if(!wait_at_least(ba+s,8*g,&abort,errors))break;
   if(!wait_at_least(ready+s,g,&abort,errors))break;
   int delay=(delays&&cw==((delays==1)?5:0)&&k%13==0)?32:0;for(int j=0;j<delay;j++)asm volatile("s_sleep 0");
   unsigned bad=0;if(active){
#pragma unroll
    for(int role=0;role<2;role++)
#pragma unroll
     for(int col=0;col<PITCH;col++){uint16_t actual=weights[((s*2+role)*ROWS+row)*PITCH+col];uint16_t expected=col<32?value(blockIdx.x,k,role,row,col,seed):uint16_t(0xBAD);checksum+=actual;bad|=actual!=expected;}}
   if(active){
#pragma unroll
    for(int col=0;col<PITCH;col++){uint16_t actual=bt[(s*ROWS+row)*PITCH+col];uint16_t expected=col<32?value(blockIdx.x,k,2,row,col,seed):uint16_t(0xBAD);checksum+=actual;bad|=actual!=expected;}}
   drain();local_release();if(lane==0)__hip_atomic_fetch_add(br+s,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);
   drain();if(__any(bad)){if(lane==0)abort_ring(&abort,errors,4);break;}
   local_release();if(lane==0){unsigned old=__hip_atomic_fetch_add(retired+s,1u,__ATOMIC_RELAXED,__HIP_MEMORY_SCOPE_WORKGROUP);if(k==KPACKETS-1&&old+1==8*g){for(int j=0;j<2;j++){final[blockIdx.x*16+j]=acquire(arrived+j);final[blockIdx.x*16+3+j]=acquire(ready+j);final[blockIdx.x*16+6+j]=acquire(retired+j);}for(int j=0;j<2;j++){final[blockIdx.x*16+10+j]=acquire(ba+j);final[blockIdx.x*16+12+j]=acquire(br+j);}final[blockIdx.x*16+9]=1;}}
   ++complete;
  }
 }
 out[blockIdx.x*NT+tid]={checksum,complete,1};
}
static uint64_t expected_sum(int block,int row,int seed){
 // Independent closed-form sum of every payload word and untouched padding.
 uint64_t base=1+block*17+row*97+seed*23;
 uint64_t stages=uint64_t(KPACKETS)*base+31ull*(KPACKETS-1)*KPACKETS/2;
 return 3*32*stages+uint64_t(KPACKETS)*(32*15009ull+3*13ull*31*32/2)+uint64_t(KPACKETS)*3*8*0xBAD;
}
int main()try{setbuf(stdout,nullptr);Status*status;unsigned*final,*errors;H(hipMalloc(&status,BLOCKS*NT*sizeof(Status)));H(hipMalloc(&final,BLOCKS*16*4));H(hipMalloc(&errors,BLOCKS*4));
 hipFuncAttributes attr{};H(hipFuncGetAttributes(&attr,(const void*)iq2_integer_consumer_b_ring));printf("RESOURCE threads=%d static_LDS=%zu local=%zu VGPR_reported=%d no_GEMM=1\n",NT,attr.sharedSizeBytes,attr.localSizeBytes,attr.numRegs);if(attr.sharedSizeBytes>65536||attr.localSizeBytes)throw std::runtime_error("protocol resource gate");
 hipStream_t stream;H(hipStreamCreate(&stream));
 int cases[][2]={{1,0},{17,1},{64,2},{97,2},{127,1},{128,2}};
 for(auto&c:cases){int ncols=c[0],delay=c[1];hipGraph_t graph;hipGraphExec_t exec;H(hipStreamBeginCapture(stream,hipStreamCaptureModeGlobal));iq2_integer_consumer_b_ring<<<BLOCKS,NT,0,stream>>>(status,final,errors,ncols,delay,3,false);H(hipStreamEndCapture(stream,&graph));H(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));
  // Replays are submitted consecutively on one stream. Error flags persist
  // across all three, while every successful kernel rewrites all status words.
  H(hipMemset(status,0,BLOCKS*NT*sizeof(Status)));H(hipMemset(final,0,BLOCKS*16*4));H(hipMemset(errors,0,BLOCKS*4));for(int replay=0;replay<3;replay++)H(hipGraphLaunch(exec,stream));H(hipDeviceSynchronize());
  std::vector<Status>host(BLOCKS*NT);std::vector<unsigned>hf(BLOCKS*16),he(BLOCKS);H(hipMemcpy(host.data(),status,host.size()*sizeof(Status),hipMemcpyDeviceToHost));H(hipMemcpy(hf.data(),final,hf.size()*4,hipMemcpyDeviceToHost));H(hipMemcpy(he.data(),errors,he.size()*4,hipMemcpyDeviceToHost));uint64_t sum=0;for(int b=0;b<BLOCKS;b++){if(he[b])throw std::runtime_error("protocol abort/error in normal case");for(int t=0;t<NT;t++){auto&s=host[b*NT+t];bool active=t>=128&&(((t-128)/32)/4)*64<ncols;uint64_t expected=active?expected_sum(b,(((t-128)/32)%4)*32+(t&31),3):0;if(s.terminated!=1||s.completed!=KPACKETS||s.checksum!=expected)throw std::runtime_error("CPU exact payload/completion check");sum+=s.checksum;}for(int stage=0;stage<2;stage++){unsigned g=(KPACKETS-1-stage)/2+1;if(hf[b*16+stage]!=4*g||hf[b*16+3+stage]!=g||hf[b*16+6+stage]!=8*g||hf[b*16+10+stage]!=8*g||hf[b*16+12+stage]!=8*g)throw std::runtime_error("generation counter mismatch");}if(hf[b*16+9]!=1)throw std::runtime_error("missing last retirement");}
  printf("PASS ncols=%d delays=%d CTAs=%d stages=%d banks=2 graph_replays=3 CPU_all_payloads_exact=1 final_counts_exact=1 checksum=%llu\n",ncols,delay,BLOCKS,KPACKETS,(unsigned long long)sum);H(hipGraphExecDestroy(exec));H(hipGraphDestroy(graph));}
 H(hipMemset(status,0,BLOCKS*NT*sizeof(Status)));H(hipMemset(errors,0,BLOCKS*4));iq2_integer_consumer_b_ring<<<BLOCKS,NT,0,stream>>>(status,final,errors,128,2,3,true);H(hipDeviceSynchronize());std::vector<Status>h(BLOCKS*NT);std::vector<unsigned>e(BLOCKS);H(hipMemcpy(h.data(),status,h.size()*sizeof(Status),hipMemcpyDeviceToHost));H(hipMemcpy(e.data(),errors,e.size()*4,hipMemcpyDeviceToHost));for(int b=0;b<BLOCKS;b++){if(e[b]!=1)throw std::runtime_error("abort cause/timeout mismatch");for(int t=0;t<NT;t++)if(h[b*NT+t].terminated!=1||h[b*NT+t].completed>=KPACKETS)throw std::runtime_error("cooperative abort did not terminate all roles");}printf("PASS cooperative_abort=1 CTAs=256 all_threads_terminated=1 timeout_bit=0\n");H(hipStreamDestroy(stream));H(hipFree(status));H(hipFree(final));H(hipFree(errors));return 0;}catch(const std::exception&e){fprintf(stderr,"ERROR %s\n",e.what());return 1;}
