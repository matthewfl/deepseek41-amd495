import struct,json,sys,collections,argparse
parser=argparse.ArgumentParser(description='Exact captured draft cohorts; no tokenizer/model payload load')
parser.add_argument('--capture-run',required=True)
parser.add_argument('--model',required=True)
parser.add_argument('--output',required=True)
parser.add_argument('--cold-request',type=int,default=2)
parser.add_argument('--continued-request',type=int,default=3)
args=parser.parse_args()
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]/'bench'))
from confidence_stream_cpu import request_rounds
from confidence_width_cpu import headers
base=Path(args.capture_run)
model=Path(args.model)
with model.open('rb') as f:
 def num(fmt):return struct.unpack('<'+fmt,f.read(struct.calcsize(fmt)))[0]
 def string():return f.read(num('Q')).decode()
 fmt={0:'B',1:'b',2:'H',3:'h',4:'I',5:'i',6:'f',7:'?',10:'Q',11:'q',12:'d'}
 def val(t,keep):
  if t in fmt:return num(fmt[t])
  if t==8:return string()
  if t==9:
   st,n=num('I'),num('Q')
   if not keep and st in fmt:f.seek(n*struct.calcsize(fmt[st]),1);return None
   return [val(st,keep) for _ in range(n)]
  raise ValueError(t)
 assert f.read(4)==b'GGUF';num('I');nt,nk=num('Q'),num('Q');meta={}
 for _ in range(nk):
  k=string();v=val(num('I'),'.engram.' in k)
  if '.engram.' in k:meta[k.split('.engram.',1)[1]]=v
if 'offsets' not in meta:
 meta['offsets']=[]
 for l in range(2):
  running=0
  for prime in meta['primes'][l*24:(l+1)*24]:meta['offsets'].append(running);running+=prime
assert len(meta['layer_ids'])==2 and len(meta['multipliers'])==8 and len(meta['primes'])==48
print({k:(len(v) if isinstance(v,list) else v) for k,v in meta.items()})
allcases=[];stats={}
for phase,req in [('cold',args.cold_request),('continued',args.continued_request)]:
 _,rounds=request_rounds((base/'gdb.log').read_text(),req)
 replay={r['position']:r for r in map(json.loads,(base/f'{phase}-head-replay.jsonl').read_text().splitlines())}
 committed={}
 for r in rounds:
  if r['position'] in replay:committed[r['position']]=replay[r['position']]['seed_token']
  for j,t in enumerate(r['observed_proposals'][:r['accepted']]):committed[r['position']+j+1]=t
 cohorts=[];skipped=[]
 for r in rounds:
  pos=r['position']
  if any(p not in committed for p in range(pos-3,pos)):skipped.append(pos);continue
  ids=replay[pos]['ids'];hist=[committed[pos-j] for j in [1,2,3]];tables=[[],[]]
  for token in ids:
   compressed=[meta['token_map'][token]]+[meta['token_map'][t] for t in hist]
   for l in range(2):
    h=(compressed[0]*meta['multipliers'][l*4])&((1<<64)-1)
    rows=[]
    for j in range(1,4):
     h^=(compressed[j]*meta['multipliers'][l*4+j])&((1<<64)-1)
     for head in range(8):
      col=l*24+(j-1)*8+head;rows.append(h%meta['primes'][col]+meta['offsets'][col])
    tables[l].append(rows)
   hist=[token]+hist[:2]
  cohorts.append(dict(phase=phase,position=pos,history=[committed[pos-j] for j in [1,2,3]],tokens=ids,rows=tables))
 stat=dict(cases=len(cohorts),skipped_missing_prompt_tail=skipped,capacities={})
 for cap in [4096,16384]:
  cache=collections.OrderedDict();hit=total=0;byng=collections.Counter();den=collections.Counter();latehit=latetotal=0
  for c in cohorts:
   for stage in [0,1]:
    for l in range(2):
     # Production deduplicates rows within each table's seed/late batch.
     rows={row:col//8+2 for lane in ([0] if stage==0 else [1,2]) for col,row in enumerate(c['rows'][l][lane])}
     for row,ng in rows.items():
      key=l,row;total+=1;den[ng]+=1
      if stage:latetotal+=1
      if key in cache:
       hit+=1;byng[ng]+=1;latehit+=bool(stage);cache.move_to_end(key)
      else:
       cache[key]=None
       if len(cache)>cap:cache.popitem(last=False)
  stat['capacities'][cap]=dict(hits=hit,lookups=total,hit_fraction=hit/total,late_hits=latehit,late_lookups=latetotal,late_hit_fraction=latehit/latetotal,by_ngram={ng:dict(hits=byng[ng],lookups=den[ng],fraction=byng[ng]/den[ng]) for ng in den})
 stats[phase]=stat;allcases+=cohorts
out=Path(args.output);out.mkdir(exist_ok=True)
(out/'corpus.json').write_text(json.dumps(dict(scope='actual captured fixed-q3 proposed cohorts; nonterminal, unknown prompt tail skipped',capture_run=str(base),requests=dict(cold=args.cold_request,continued=args.continued_request),model=str(model),hash_metadata=meta,table_offsets=[headers(model)[f'blk.{layer}.engram_embd.weight'][2] for layer in meta['layer_ids']],cases=allcases)))
(out/'summary.json').write_text(json.dumps(stats,indent=2)+'\n');print(json.dumps(stats,indent=2))
