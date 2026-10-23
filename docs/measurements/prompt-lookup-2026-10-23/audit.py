import json,time
from pathlib import Path
def audit(prompt,output,nmin,nmax,qcap):
    # Index contains only consumed history; current known pending seed is
    # available for exact suffix matching/continuation, but isn't indexed yet.
    history=list(prompt)
    index={n:{} for n in range(nmin,nmax+1)}
    for n in index:
        d=index[n]
        for start in range(len(history)-n+1):d[tuple(history[start:start+n])]=start
    decisions=[]
    for i in range(len(output)-1):
        history.append(output[i])
        remaining=len(output)-1-i
        q=min(qcap,remaining)
        proposal=[];chosen_n=0;match_start=-1
        if q>1:
            for n in range(nmax,nmin-1,-1):
                key=tuple(history[-n:]);start=index[n].get(key)
                if start is not None and start+n<len(history):
                    proposal=history[start+n:min(start+n+q-1,len(history))]
                    if proposal:chosen_n=n;match_start=start;break
        accepted=0
        for a,b in zip(proposal,output[i+1:]):
            if a!=b:break
            accepted+=1
        decisions.append({'pending_index':i,'n':chosen_n,'match_start':match_start,'proposed':len(proposal),'accepted':accepted,'commit_yield':1+accepted})
        # Now this seed becomes consumed before the next decision.
        for n,d in index.items():
            if len(history)>=n:d[tuple(history[-n:])]=len(history)-n
    visited=[];at=0
    while at<len(output)-1:
        d=decisions[at];visited.append(d);at+=d['commit_yield']
    hits=[d for d in decisions if d['proposed']]
    return {'min_ngram':nmin,'max_ngram':nmax,'qcap':qcap,'decision_positions':len(decisions),'hit_positions':len(hits),'accepted_on_hits':sum(d['accepted']for d in hits),'proposed_on_hits':sum(d['proposed']for d in hits),'hit_precision':sum(d['accepted']for d in hits)/sum(d['proposed']for d in hits) if hits else 0,'pure_lookup_or_ar_rounds':len(visited),'pure_lookup_or_ar_yield':(len(output)-1)/len(visited),'lookup_rounds':sum(d['proposed']>0 for d in visited),'lookup_zero_accept_rounds':sum(d['proposed']>0 and d['accepted']==0 for d in visited),'decisions':decisions}
def main():
    import argparse
    parser = argparse.ArgumentParser(description="Causal latest/longest prompt lookup; future output is used only for scoring")
    parser.add_argument("input", type=Path, help="native benchmark input JSON containing exact prompt IDs")
    parser.add_argument("grid", type=Path, help="completed benchmark JSON containing actual target output IDs")
    parser.add_argument("output", type=Path)
    args=parser.parse_args()
    inp=json.loads(args.input.read_text()); grid=json.loads(args.grid.read_text())
    tokens=grid["cases"][0]["tokens"]
    assert all(c["tokens"]==tokens for c in grid["cases"])
    result={"prompt_tokens":len(inp["tokens"]), "output_tokens":len(tokens), "runs":[]}
    for lo,hi in [(2,4),(3,8),(4,16)]:
        for q in [2,3,4,5]: result["runs"].append(audit(inp["tokens"],tokens,lo,hi,q))
    args.output.write_text(json.dumps(result,indent=2)+"\n")
if __name__=="__main__": main()
