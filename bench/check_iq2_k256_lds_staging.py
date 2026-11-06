#!/usr/bin/env python3
"""CPU-only byte/address proof for a proposed compressed K256 LDS staging plan.
No HIP kernel, compiler, GPU call, or performance prediction.
"""
import json,struct,collections
ROWS=256;BLOCKS=20;RB=66;CODE=16384;RAW=16896;DECODED=30720;TOTAL=64512
assert 2*RAW+DECODED==TOTAL and TOTAL<=65536 and 2*TOTAL<=131072
source=bytearray(ROWS*BLOCKS*RB)
for row in range(ROWS):
 previous=0
 for block in range(BLOCKS):
  base=(row*BLOCKS+block)*RB
  for j in range(RB):source[base+j]=(row*73+block*29+j*17+(j*j))&255
  scale=struct.pack('<e',.00045+.000001*(block+2*(row%13)+3*(row//128)+7*(row//128)))
  bits=int.from_bytes(scale,'little');assert bits>previous;previous=bits;source[base:base+2]=scale
aligned16=0;copies=0;decode_packets=0;bank_tests=0
for block in range(BLOCKS):
 bank=block&1;start=DECODED+bank*RAW;shared=bytearray([0xa5])*TOTAL;written=set()
 for slot in range(4):
  for tid in range(256):
   row=tid//4+slot*64;chunk=tid&3;src=(row*BLOCKS+block)*RB;dst=start+row*64+(chunk^((row>>1)&3))*16
   assert dst%16==0 and start<=dst<dst+16<=start+CODE
   # SAFE source contract: two original four-u16 -> uint2 packet reads, not uint4*.
   for q in range(2):
    a=src+2+16*chunk+8*q;assert a%2==0 and src+2<=a and a+8<=src+RB
    aligned16+=a%16==0;copies+=1
    for j in range(8):
     d=dst+8*q+j;assert d not in written;written.add(d);shared[d]=source[a+j]
   if chunk==0:
    d=start+CODE+row*2;assert d%2==0 and d+2<=start+RAW
    for j in range(2):assert d+j not in written;written.add(d+j);shared[d+j]=source[src+j]
 assert len(written)==RAW and written==set(range(start,start+RAW))
 assert shared[:DECODED]==bytearray([0xa5])*DECODED
 for row in range(ROWS):
  src=(row*BLOCKS+block)*RB;assert shared[start+CODE+row*2:start+CODE+row*2+2]==source[src:src+2]
  for ib in range(8):
   dst=start+row*64+((ib//2)^((row>>1)&3))*16+(ib&1)*8
   assert dst%8==0;assert shared[dst:dst+8]==source[src+2+ib*8:src+2+(ib+1)*8];decode_packets+=1
for bank in range(2):
 start=DECODED+bank*RAW
 for row0 in range(0,ROWS,8):
  for ib in range(8):
   addresses=[start+row*64+((ib//2)^((row>>1)&3))*16+(ib&1)*8+j*4 for row in range(row0,row0+8) for j in range(2)]
   assert len({(a//4)%32 for a in addresses})==16;bank_tests+=1
# Ownership/phase proof: next bank's four quarters publish byslice3; consumed only afterslice7.
current=[None,None];current[0]=0;published=[set(range(4)),set()]
for b in range(BLOCKS):
 bank=b&1;assert current[bank]==b and published[bank]==set(range(4))
 future=bank^1
 if b+1<BLOCKS:current[future]=b+1;published[future]=set()
 for s in range(8):
  assert current[bank]==b and published[bank]==set(range(4))
  if b+1<BLOCKS and s<4:published[future].add(s)
  if s==7 and b+1<BLOCKS:assert current[future]==b+1 and published[future]==set(range(4))
print(json.dumps({'status':'PASS CPU bytes/addresses/abstractphase only; no kernel implemented','raw_bank_bytes':RAW,'two_raw_plus_decoded_bytes':TOTAL,'two_WG_LDS_bytes':2*TOTAL,'safe_8B_global_packet_copies':copies,'source_8B_packet_starts_aligned16':aligned16,'source_alignment_contract':2,'all_packet_reads_within_original66B_block':True,'exact_recovered_decoder_packets':decode_packets,'bank_address_cohorts_checked':bank_tests,'bank_scope':'32x4B bankaddress uniqueness for8rows x2words; NOT measured cycles','all_20_base_half_values_distinct_per_row':True,'barriers_candidate_bootstrap2_plus160x2':322,'canonical_bootstrap1_plus80x2':161,'conditional_raw_VMEM_wave_encodings_K5120_2b64_copy':240,'old_raw_VMEM_wave_encodings_K5120_cachedscale':800,'whole_VMEM_encodings_2400_to1840_only_if_actual_lowering':True,'performance_claim':False},indent=2))
