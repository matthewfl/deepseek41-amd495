"""Address-only four-row/K64 layout for the private BF16-table control."""
def once(text,old,new):
    assert text.count(old)==1,(old,text.count(old))
    return text.replace(old,new)

def transform(helper,device,host):
    # Wrapper starts at m0*20 records. m0 is a multiple of128, hence of4.
    helper=once(helper,'group=(ks&3)*2+(tid&1);','group=(row&3)*2+(tid&1);')
    for role in ['g','u']:
        helper=once(helper,f'reinterpret_cast<const NibbleBlock*>(W{role}+size_t(row)*wrow_bytes)+ks/4',f'reinterpret_cast<const NibbleBlock*>(W{role})+size_t(row/4)*(K/MMB_BK)+ks')
        helper=once(helper,f'p{role}->codes[group*4+il]',f'p{role}->codes[(row&3)*8+(tid&1)*4+il]')
    device=once(device,'out[b].table[group]=nibble_magnitude_table(d);','const size_t stripe=(size_t(slot)*2+role)*2304*20+size_t(row/4)*80+kb*4+group/2;\n out[stripe].table[(row&3)*2+(group&1)]=nibble_magnitude_table(d);')
    device=once(device,'out[b].codes[group*4+il]=nibble_code8','out[stripe].codes[(row&3)*8+(group&1)*4+il]=nibble_code8')
    start=device.index('__global__ void nibble_decode_oracle(');end=device.index('\n// All 64 pairs',start)
    device=device[:start]+'''__global__ void nibble_decode_oracle(const NibbleBlock*packed,uint16_t*out,size_t blocks){
 size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;if(i>=blocks*32)return;
 // Output remains canonical role/row/K-major. This oracle never exposes stripes.
 const int role=i/(2304*640),row=i/640%2304,k8=i%640,ks=k8/8,parity=(k8%8)/4,il=k8%4;
 const size_t stripe=size_t(role)*2304*20+size_t(row/4)*80+ks;
 const uint2 table=packed[stripe].table[(row&3)*2+parity];
 nibble_store8(packed[stripe].codes[(row&3)*8+parity*4+il],table,out+i*8);
}'''+device[end:]
    host=once(host,'auto&z=repacked[(size_t(role)*I+m)*20+kb];','auto&z=repacked[size_t(role)*I*(D/256)+size_t(m/4)*(D/64)+kb*4+group/2];')
    host=host.replace('z.table[group]','z.table[(m%4)*2+group%2]')
    host=once(host,'z.codes[group*4+il]','z.codes[(m%4)*8+(group%2)*4+il]')
    return helper,device,host

def validate_layout():
    # Full plane address bijection, independent of GPU execution/content.
    rows,K=2304,5120;records=rows*K//256
    codes=bytearray(records*32);tables=bytearray(records*8)
    for row in range(rows):
        for kb in range(K//256):
            for group in range(8):
                stripe=(row//4)*(K//64)+kb*4+group//2
                t=stripe*8+(row%4)*2+group%2
                assert not tables[t];tables[t]=1
                for il in range(4):
                    c=stripe*32+(row%4)*8+(group%2)*4+il
                    assert not codes[c];codes[c]=1
                    # Consumer and canonical-output oracle reconstruct same address.
                    k8=kb*32+group*4+il;ks=k8//8;parity=k8%8//4
                    assert stripe==(row//4)*80+ks
                    assert c==stripe*32+(row%4)*8+parity*4+k8%4
    assert all(codes) and all(tables)
    assert records==46080 and records*192==8847360
    # All production M tile bases retain the unchanged wrapper offset.
    for m0 in range(0,rows,128):assert (m0//4)*80==m0*20
    return {'records_per_role':records,'code_words':len(codes),'table_pairs':len(tables),'row_M_tiles':rows//128,'bijective':True}

if __name__=='__main__':
    import json
    print(json.dumps(validate_layout(),sort_keys=True))
