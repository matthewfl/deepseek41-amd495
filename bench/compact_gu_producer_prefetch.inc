// ONE private producer-only repair: retain raw integer packets for all four
// rows before dependent sign/grid/scale conversion. No half payload packing.
namespace {
__device__ __forceinline__ void fill_bank_prefetched(const uint8_t *g,const uint8_t *u,
 const uint16_t *x,const int *ids,int K,int ncols,int arows,int ks,int ptid,
 uint16_t *ag,uint16_t *au,uint16_t *b) {
 if(arows<=0){fill_bank(g,u,x,ids,K,ncols,arows,ks,ptid,ag,au,b);return;}
 uint2 g0{},g1{},g2{},g3{},u0{},u1{},u2{},u3{};
 uint32_t gd0=0,gd1=0,gd2=0,gd3=0,ud0=0,ud1=0,ud2=0,ud3=0;
 const int il=ptid&3;
#define LOAD_ROW(I) \
 {const int row=ptid/4+(I)*32,load_row=row<arows?row:0; \
   const auto*pg=reinterpret_cast<const block_iq2_xxs*>(g+size_t(load_row)*(K/256)*sizeof(block_iq2_xxs))+ks/8; \
   const auto*pu=reinterpret_cast<const block_iq2_xxs*>(u+size_t(load_row)*(K/256)*sizeof(block_iq2_xxs))+ks/8; \
   __builtin_memcpy(&g##I,pg->qs+4*(ks&7),8); \
   __builtin_memcpy(&u##I,pu->qs+4*(ks&7),8); \
   __builtin_memcpy(&gd##I,pg,4); \
   __builtin_memcpy(&ud##I,pu,4); \
  }
 LOAD_ROW(0) LOAD_ROW(1) LOAD_ROW(2) LOAD_ROW(3)
#undef LOAD_ROW
 // Scheduling fence does not consume pending payloads; emitted ISA must prove
 // that return-tuple copies/phis did not already drain earlier row loads.
 __builtin_amdgcn_sched_barrier(0);
 auto decode=[&](uint2 q,uint32_t scale_bits,uint16_t*dst,int row){
  const auto*grid=reinterpret_cast<const uint8_t*>(iq2xxs_grid+((q.x>>(8*il))&255));
  const uint8_t signs=ksigns_iq2xs[(q.y>>(7*il))&127];
  const float d=float(__builtin_bit_cast(_Float16,uint16_t(scale_bits)))*(0.5f+(q.y>>28))*0.25f;
  uint16_t values[8];
#pragma unroll
  for(int j=0;j<8;++j)values[j]=q4x_f2bf(d*grid[j]*(signs&kmask_iq2xs[j]?-1.f:1.f));
  *reinterpret_cast<uint4*>(dst+row*LS+il*8)=__builtin_bit_cast(uint4,values);
 };
#define DECODE_ROW(I) \
 {const int row=ptid/4+(I)*32;const uint32_t mask=-(uint32_t)(row<arows); \
 decode(make_uint2(g##I.x&mask,g##I.y&mask),gd##I&mask,ag,row); \
 decode(make_uint2(u##I.x&mask,u##I.y&mask),ud##I&mask,au,row);}
 DECODE_ROW(0) DECODE_ROW(1) DECODE_ROW(2) DECODE_ROW(3)
#undef DECODE_ROW
#pragma unroll
 for(int i=0;i<4;++i){
  const int packet=ptid+i*PNT,row=packet/4,src=row<ncols?ids[row]:-1;
  const uint4 v=src>=0?*reinterpret_cast<const uint4*>(x+size_t(src)*K+ks*32+(packet&3)*8):make_uint4(0,0,0,0);
  *reinterpret_cast<uint4*>(b+row*LS+(packet&3)*8)=v;
 }
}
}
