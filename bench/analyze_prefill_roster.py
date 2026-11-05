#!/usr/bin/env python3
"""Offline actual snapshot validation/counting. Never loads GPU or weight payloads."""
import argparse,array,collections,hashlib,json,math,pathlib,sys,tempfile,struct
U32MAX=2**32-1
def fail(message):raise ValueError(message)
def ceildiv(n,d):return (n+d-1)//d
def load(root,name,code,count,receipt):
 p=root/name;size=p.stat().st_size;expected=count*array.array(code).itemsize
 if size!=expected:fail(f'{name}: bytes{size} != {expected}')
 digest=hashlib.sha256()
 with p.open('rb') as f:
  while chunk:=f.read(1<<20):digest.update(chunk)
 receipt[name]={'bytes':size,'sha256':digest.hexdigest()}
 if code=='H':return None # BF16 values need no conversion/counting; bounded streaming hash.
 v=array.array(code)
 with p.open('rb') as f:v.fromfile(f,count)
 return v

def analyze(root):
 if sys.byteorder!='little':fail('snapshot schema is little-endian')
 raw=(root/'manifest.json').read_bytes();m=json.loads(raw);files={'manifest.json':{'bytes':len(raw),'sha256':hashlib.sha256(raw).hexdigest()}}
 if m.get('schema')!=1:fail('unsupported schema')
 T,R,E,D,I=[m[k] for k in ('tokens','routes','experts','dim','intermediate')];threshold=m['threshold']
 if not(6<=T<=16384 and 1<=R<=32 and R<=E<=4096 and D%256==I%256==0 and 256<=D<=8192 and 256<=I<=8192 and threshold in (64,65,96,128)):fail('invalid dimensions')
 ids=load(root,'ids.i32','i',T*R,files);weights=load(root,'routing.f32','f',T*R,files);fmt=load(root,'formats.u8','B',E,files);ptr=load(root,'pointers.u64','Q',6*E,files)
 bounds=load(root,'bounds.i32','i',E+1,files);src=load(root,'ids-src.i32','i',T*R,files);dst=load(root,'ids-dst.i32','i',T*R,files)
 big=load(root,'desc-big.u32','I',T*R//128+E+1,files);small=load(root,'desc-small.u32','I',2*E+1,files)
 for n in ['compact-input.bf16','native-input.bf16']:load(root,n,'H',D*T,files)
 if not all(math.isfinite(x) for x in weights):fail('nonfinite routing')
 counts=[0]*E
 for t in range(T):
  row=ids[t*R:(t+1)*R]
  if len(set(row))!=R:fail('duplicate expert within token')
  for e in row:
   if not 0<=e<E:fail('expert out of range')
   counts[e]+=1
 if bounds[0]!=0 or bounds[-1]!=T*R or any(bounds[e+1]-bounds[e]!=counts[e] for e in range(E)):fail('bounds mismatch')
 if counts!=m['expert_counts']:fail('manifest counts mismatch')
 if any(f not in (4,16) for f in fmt):fail('unsupported format')
 if any(not ptr[k*E+e] for e in range(E) for k in range(6 if fmt[e]==4 else 3)):fail('null required pointer')
 seen=set()
 for e in range(E):
  for r in range(bounds[e],bounds[e+1]):
   d=dst[r]
   if d in seen or not 0<=d<T*R or ids[d]!=e or src[r]!=d//R:fail('source/destination permutation mismatch')
   seen.add(d)
 valid={};descs=[]
 for name,values,BN in [('big',big,128),('small',small,64)]:
  expected=[]
  for e,n in enumerate(counts):
   if (name=='big')==(n>=threshold):expected += [e|(j<<16) for j in range(ceildiv(n,BN))]
  actual=[x for x in values if x!=U32MAX]
  if list(values[:len(actual)])!=actual or actual!=expected:fail(f'{name} descriptors mismatch')
  if len(actual)!=m['valid_'+name]:fail('manifest valid descriptor count mismatch')
  valid[name]={'actual_valid':len(actual),'sentinel_padding':len(values)-len(actual),'capacity':len(values)}
  for d in actual:
   e=d&65535;j=d>>16;n=min(BN,counts[e]-j*BN)
   if not 0<n<=BN:fail('descriptor active rows invalid')
   descs.append((name,e,n))
 result={'schema':1,'snapshot':str(root),'shape':{'tokens':T,'routes':R,'experts':E,'dim':D,'intermediate':I},'valid_descriptors':valid,'files':files,'per_format':{},'per_expert':[]}
 for f in (16,4):
  experts=[e for e in range(E) if fmt[e]==f];active=[e for e in experts if counts[e]];rows=sum(counts[e] for e in experts);ds=[x for x in descs if fmt[x[1]]==f];padded=sum(16*ceildiv(n,16) for _,_,n in ds)
  per_gu=2*I*(D//256)*66 if f==16 else 2*I*D*17//32
  per_down=D*(I//256)*84 if f==16 else D*I*17//32
  repeat_gu=per_gu*len(ds);repeat_down=per_down*len(ds)
  # Production paired BM128 compact bigGU; all otherGU paths BM64. Compact downBM128/nativeBM64.
  gu_ctas=sum(ceildiv(I,128 if f==16 and family=='big' else 64) for family,_,_ in ds)
  down_ctas=len(ds)*ceildiv(D,128 if f==16 else 64)
  useful_gu=4*D*I*rows;useful_down=2*D*I*rows;issued_gu=4*D*I*padded;issued_down=2*D*I*padded
  result['per_format'][str(f)]={'all_experts':len(experts),'active_experts':len(active),'valid_routes':rows,'Q_histogram':dict(sorted(collections.Counter(counts[e] for e in experts).items())),'big_descriptors':sum(x[0]=='big' for x in ds),'small_descriptors':sum(x[0]=='small' for x in ds),'active_16fragment_rows':padded,'WMMA_dot_padding_factor':padded/rows if rows else None,'active_GU_CTAs':gu_ctas,'active_down_CTAs':down_ctas,'useful_GU_FLOP':useful_gu,'useful_down_FLOP':useful_down,'issued_GU_WMMA_FLOP':issued_gu,'issued_down_WMMA_FLOP':issued_down,'issued_hardware_WMMA_instructions':(issued_gu+issued_down)//8192,'unique_selected_weight_payload_bytes':len(active)*(per_gu+per_down),'descriptor_repeated_encoded_GU_bytes':repeat_gu,'descriptor_repeated_encoded_down_bytes':repeat_down,'encoded_payload_repeat_factor':len(ds)/len(active) if active else None}
  if f==16:result['per_format'][str(f)]['source_lane_requested_quant_bytes_excluding_LUT']=len(ds)*(2*I*(D//64)*80+D*(I//64)*80)
 for e,n in enumerate(counts):result['per_expert'].append({'expert':e,'format':fmt[e],'routes':n,'descriptor_count':sum(x[1]==e for x in descs),'active16_rows':sum(16*ceildiv(x[2],16) for x in descs if x[1]==e)})
 result['totals']={k:sum(x[k] for x in result['per_format'].values()) for k in ['valid_routes','active_16fragment_rows','useful_GU_FLOP','useful_down_FLOP','issued_GU_WMMA_FLOP','issued_down_WMMA_FLOP','issued_hardware_WMMA_instructions','unique_selected_weight_payload_bytes','descriptor_repeated_encoded_GU_bytes','descriptor_repeated_encoded_down_bytes']}
 result['limits']=['Counts are one actual layer/band, not a whole-model or serving throughput estimate.','WMMA arithmetic rounds active query fragments to16, not descriptorBN64/128 capacity.','Encoded payload rereads count each actual N descriptor; cache reuse and broadcast mean these are NOT measured DDR bytes.','Compact source-lane requested bytes include repeated scale/payload reads, exclude lookup tables/address metadata, and are NOT physical transactions.','Activation/layout/epilogue/scales traffic beyond reported encoded payload model is not a controller roofline.','No weight payload export: process-local pointer table is not durable replay authority.']
 return result

def selftest():
 with tempfile.TemporaryDirectory() as d:
  p=pathlib.Path(d);T=130;D=I=256
  vals={'ids.i32':('i',[0]*T),'routing.f32':('f',[1]*T),'formats.u8':('B',[16]),'pointers.u64':('Q',[1,2,3,0,0,0]),'bounds.i32':('i',[0,T]),'ids-src.i32':('i',list(range(T))),'ids-dst.i32':('i',list(range(T))),'desc-big.u32':('I',[0,1<<16,U32MAX]),'desc-small.u32':('I',[U32MAX]*3),'compact-input.bf16':('H',[0]*(D*T)),'native-input.bf16':('H',[0]*(D*T))}
  for n,(c,v) in vals.items():(p/n).write_bytes(array.array(c,v).tobytes())
  (p/'manifest.json').write_text(json.dumps(dict(schema=1,tokens=T,routes=1,experts=1,dim=D,intermediate=I,threshold=65,expert_counts=[T],valid_big=2,valid_small=0)))
  r=analyze(p);assert r['totals']['valid_routes']==130 and r['totals']['active_16fragment_rows']==144;assert r['per_format']['16']['active_GU_CTAs']==4
  (p/'desc-big.u32').write_bytes(array.array('I',[0,U32MAX,1<<16]).tobytes())
  try:analyze(p)
  except ValueError:pass
  else:fail('bad descriptor fixture accepted')
  (p/'desc-big.u32').write_bytes(array.array('I',[0,1<<16,U32MAX]).tobytes())
  (p/'native-input.bf16').write_bytes(b'')
  try:analyze(p)
  except ValueError:pass
  else:fail('truncated BF16 owner accepted')
 print('PASS synthetic valid/bad descriptor, bad size and16-fragment padding arithmetic')
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('snapshot',type=pathlib.Path,nargs='?');p.add_argument('--output',type=pathlib.Path);p.add_argument('--self-test',action='store_true');a=p.parse_args()
 if a.self_test:selftest()
 if a.snapshot:
  r=analyze(a.snapshot);out=json.dumps(r,indent=2)+'\n'
  if a.output:a.output.write_text(out)
  else:print(out,end='')
