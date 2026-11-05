 // Qualified host contract: 0<=src<8192,K5120,N>0, liveXowner.
 // br0..3 hold u32 sourcebyteoffsets or UINT32_MAX invalidsentinels.
 __builtin_amdgcn_sched_barrier(0); // end weightpacket register lifetime
 const uint32_t step=uint32_t(ks)*64u+uint32_t(ptid&3)*16u;
 const uint32_t xo0=(br0!=UINT32_MAX?br0:0u)+step;
 const uint32_t xo1=(br1!=UINT32_MAX?br1:0u)+step;
 const uint32_t xo2=(br2!=UINT32_MAX?br2:0u)+step;
 const uint32_t xo3=(br3!=UINT32_MAX?br3:0u)+step;
 const auto*xb=reinterpret_cast<const uint8_t*>(x);
 uint4 bx0=*reinterpret_cast<const uint4*>(xb+xo0);
 uint4 bx1=*reinterpret_cast<const uint4*>(xb+xo1);
 uint4 bx2=*reinterpret_cast<const uint4*>(xb+xo2);
 uint4 bx3=*reinterpret_cast<const uint4*>(xb+xo3);
 __builtin_amdgcn_sched_barrier(0);
#define STORE_B(I) \
 {const uint32_t mask=-(uint32_t)(br##I!=UINT32_MAX); \
  bx##I.x&=mask;bx##I.y&=mask;bx##I.z&=mask;bx##I.w&=mask; \
  *reinterpret_cast<uint4*>(b+(ptid/4+(I)*32)*LS+(ptid&3)*8)=bx##I;}
 STORE_B(0) STORE_B(1) STORE_B(2) STORE_B(3)
#undef STORE_B
