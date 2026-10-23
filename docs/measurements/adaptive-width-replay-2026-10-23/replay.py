#!/usr/bin/env python3
"""Replay recorded adaptive observations/cost confidence; no invented target rounds."""
import collections,json,math,pathlib,sys
source=pathlib.Path(sys.argv[1]); data=json.loads(source.read_text()); seed={2:75.,3:100.,4:122.,5:123.}
class Costs:
 def __init__(self, carried=None, weights=None):
  self.mean={};self.samples=collections.Counter();self.at=collections.Counter();self.step=0
  if carried:
   self.mean=carried.copy();self.samples.update({q:4+min(16,weights[q] if weights is not None else 16) for q in carried})
 def trusted(self,q):return q in self.mean and self.samples[q]>=8
 def scaled(self,q):
  others=[r for r in seed if r!=q and self.trusted(r)]
  if not others:return seed[q],False
  r=min(others,key=lambda r:(abs(r-q),r));return seed[q]*self.mean[r]/seed[r],True
 def observe(self,q,cost):
  self.step+=1
  if q in self.mean and self.step-self.at[q]>64:self.samples[q]=4
  self.at[q]=self.step;self.samples[q]+=1
  if self.samples[q]<=4:return
  ref,scaled=(self.mean[q],False) if self.trusted(q) else self.scaled(q)
  # C++ increments samples before cost_trusted(), including the fourth live sample.
  # If no earlier mean exists, sample5 initializes it without a clipping reference.
  if self.trusted(q) or scaled:cost=min(cost,1.25*ref)
  live=min(self.samples[q]-4,16)
  self.mean[q]=cost if live<=1 else self.mean[q]+(cost-self.mean[q])/live
out={'source':str(source),'scope':'Observed-width cost-confidence replay; not a counterfactual scheduling/TPS simulation. Outer round seconds approximate inner observed_step_cost; trust/sample counts exact.','fixed':[],'adaptive':[]}
for case in data['cases']:
 if not case['mode'].startswith('fixed'):continue
 rows=[r for r in case['rounds']if r['proposed']>0]
 if not rows:continue
 out['fixed'].append({'mode':case['mode'],'repeat':case['repeat'],'rounds':len(rows),'mean_round_ms':sum(r['seconds'] for r in rows)*1000/len(rows),'mean_outputs':sum(r['outputs']for r in rows)/len(rows),'prefix_histogram':dict(collections.Counter(r['accepted']for r in rows)),'reported_tps':case['sustained_tps']})
carried=None
for case in data['cases']:
 if not case['mode'].startswith('adaptive'):continue
 c=Costs(carried);arrivals=collections.defaultdict(list);first_finite={};first_trust={}
 for step,r in enumerate(case['rounds'],1):
  q=r['proposed']+1
  if q<=1:continue
  arrivals[q].append(step);was_finite=q in c.mean;was_trusted=c.trusted(q)
  c.observe(q,r['seconds']*1000)
  if not was_finite and q in c.mean:first_finite[q]=step
  if not was_trusted and c.trusted(q):first_trust[q]=step
 result={'mode':case['mode'],'repeat':case['repeat'],'rounds':len(case['rounds']),'reported_tps':case['sustained_tps'],'initial_import_weight':{str(q):16 for q in carried or {}},'widths':{str(q):{'arrivals':arrivals[q],'samples':len(arrivals[q]),'live_samples_at_end':max(0,c.samples[q]-4),'trusted_at_end':c.trusted(q),'first_finite_round':first_finite.get(q),'first_trusted_round':first_trust.get(q),'replayed_mean_ms':c.mean.get(q)}for q in seed}}
 out['adaptive'].append(result);carried=c.mean.copy()

# Cost-aware decision replay on RECORDED observations. Both policies consume
# identical actual widths/acceptances; divergent choices are NOT used to invent
# target outcomes at unseen positions, so this is not a TPS counterfactual.
class Decision(Costs):
 def __init__(self,carried=None,weights=None):
  super().__init__(carried,weights);self.prefix=[.75]*5;self.steps=0;self.clean=False
 def price(self,q):
  if q in self.mean:return self.mean[q] if self.trusted(q) else self.scaled(q)[0]
  value=self.scaled(q)[0]
  for below in range(q-1,1,-1):
   if self.trusted(below):value=min(value,self.mean[below]);break
  return value
 def choose(self):
  utility={};expected=1
  for q in range(2,6):expected+=self.prefix[q-1];utility[q]=expected/self.price(q)
  best=max(utility,key=utility.get)
  if self.steps>0 and self.steps%17==0:return min(5,best+1)
  if self.clean and best<5 and utility[best+1]>=utility[best]*.97:return best+1
  return best
 def feedback(self,q,accepted,cost):
  self.steps+=1;clean=accepted>=q
  deepest=self.prefix[q-1];shallower=self.prefix[q-2]if q>=3 else 1
  extrapolated=min(deepest,max(0,deepest*deepest/shallower))if shallower>0 else 0
  for depth in range(1,5):
   if depth<q:sample=float(accepted>depth)
   elif not clean:sample=0
   elif depth==q:sample=extrapolated
   else:continue
   self.prefix[depth]=.8*self.prefix[depth]+.2*sample
  self.observe(q,cost);self.clean=clean
states={False:(None,None),True:(None,None)};decision_replay=[]
for case in data['cases']:
 if not case['mode'].startswith('adaptive'):continue
 controllers={preserve:Decision(*states[preserve])for preserve in states}
 rows=[];remaining=sum(r['outputs']for r in case['rounds'])
 for step,r in enumerate(case['rounds'],1):
  q=r['proposed']+1
  predictions={preserve:min(c.choose(),remaining)for preserve,c in controllers.items()}
  if q>1:
   rows.append({'round':step,'recorded_width':q,'old_replay_choice':predictions[False],'preserved_weight_replay_choice':predictions[True]})
   for c in controllers.values():c.feedback(q,r['accepted']+1,r['seconds']*1000)
  remaining-=r['outputs']
 for preserve,c in controllers.items():states[preserve]=(c.mean.copy(),{q:min(16,max(0,c.samples[q]-4))for q in c.mean}if preserve else None)
 decision_replay.append({'repeat':case['repeat'],'rows':rows,'old_replay_matches_recorded':sum(r['old_replay_choice']==r['recorded_width']for r in rows),'observed_rounds':len(rows),'changed_choices':sum(r['old_replay_choice']!=r['preserved_weight_replay_choice']for r in rows)})
out['teacher_forced_decision_replay']=decision_replay
# Replace the earlier print result with the extended record.

print(json.dumps(out,indent=2))
