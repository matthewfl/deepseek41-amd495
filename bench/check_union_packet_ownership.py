#!/usr/bin/env python3
"""Exact packet coverage/alignment; illustrative bank model, not HW conflicts."""
import collections,json,argparse
p=argparse.ArgumentParser();p.add_argument('--output',required=True);a=p.parse_args();r={}
for name,fn in [('old',lambda c:(c//64,c%64*8)),('key_first',lambda c:(c%16,c//16*8))]:
 packets=[fn(t+i*512) for t in range(512) for i in range(2)];assert len(set(packets))==1024 and set(packets)=={(k,d) for k in range(16)for d in range(0,512,8)}
 assert all((k*512+d)*2%16==0 and (k*520+d)*2%16==0 for k,d in packets)
 x={'all1024_unique_packets':True,'global_and_K_LDS_16B_alignment':True,'bank_model':{}}
 for banks in [32,64]:
  va=[(fn(l)[1]*24+fn(l)[0])*2 for l in range(32)];v=collections.Counter((b//4)%banks for b in va)
  ka=[(fn(l)[0]*520+fn(l)[1])*2 for l in range(32)];k=collections.Counter(((b+j)//4)%banks for b in ka for j in range(0,16,4))
  x['bank_model'][banks]={'V_fixed_halfword_unique_banks':len(v),'V_max_lanes_per_bank':max(v.values()),'V_distinct_byte_addresses':len(set(va)),'K_b128_all4words_unique_banks':len(k),'K_max_words_per_bank':max(k.values()),'V_lane_byte_addresses':va,'K_lane_byte_addresses':ka}
 r[name]=x
r['caveat']='wordinterleave32/64alternatives;actualCU/WGPbankdomain/issuegroups/storecoalescingnotmeasured;countsnotconflictcycles';open(a.output,'w').write(json.dumps(r,indent=2)+'\n');print(json.dumps({n:{b:{k:v for k,v in x.items() if 'addresses'not in k}for b,x in r[n]['bank_model'].items()}for n in ['old','key_first']},indent=2))
