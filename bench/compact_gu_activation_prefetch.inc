 // Weight payload/decode temporaries are dead here. Four persistent sourceIDs
 // were gathered once before the Kloop. Safe row0 is valid for qualified N>0.
 // ISA firstattempt hoisted Bloads before finalweightstore; end that lifetime.
 __builtin_amdgcn_sched_barrier(0);
 const int off=(ptid&3)*8;
 const uint16_t *xp0=x+size_t(br0>=0?br0:0)*K+ks*32+off;
 const uint16_t *xp1=x+size_t(br1>=0?br1:0)*K+ks*32+off;
 const uint16_t *xp2=x+size_t(br2>=0?br2:0)*K+ks*32+off;
 const uint16_t *xp3=x+size_t(br3>=0?br3:0)*K+ks*32+off;
 uint4 bx0=*reinterpret_cast<const uint4*>(xp0);
 uint4 bx1=*reinterpret_cast<const uint4*>(xp1);
 uint4 bx2=*reinterpret_cast<const uint4*>(xp2);
 uint4 bx3=*reinterpret_cast<const uint4*>(xp3);
 __builtin_amdgcn_sched_barrier(0);
#define STORE_B(I) \
 {const uint32_t mask=-(uint32_t)(br##I>=0); \
  bx##I.x&=mask;bx##I.y&=mask;bx##I.z&=mask;bx##I.w&=mask; \
  *reinterpret_cast<uint4*>(b+(ptid/4+(I)*32)*LS+off)=bx##I;}
 STORE_B(0) STORE_B(1) STORE_B(2) STORE_B(3)
#undef STORE_B
