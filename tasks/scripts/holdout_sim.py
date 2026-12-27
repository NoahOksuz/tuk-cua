"""Template hold-out check: TF-IDF (1-2 gram) nearest-neighbour cosine of every probe instruction vs all train instructions.
  python3 scripts/holdout_sim.py <probe manifest> <train manifest> [<train manifest> ...]"""
import json,sys,math,re,collections
def load(p, f=lambda r: True): return [r for r in (json.loads(l) for l in open(p)) if f(r)]
probe=load(sys.argv[1])
train=[]
for p in sys.argv[2:]: train+=load(p, lambda r: r["split"]=="train")
print("probe",len(probe),"train corpus",len(train))
tok=lambda s: (lambda w: w+[a+" "+b for a,b in zip(w,w[1:])])(re.findall(r"[a-z0-9]+",s.lower()))
docs=[tok(r["instruction"]) for r in train+probe]
df=collections.Counter(t for d in docs for t in set(d)); N=len(docs)
def vec(d):
    c=collections.Counter(d); v={t:(1+math.log(n))*math.log((1+N)/(1+df[t])) for t,n in c.items()}
    z=math.sqrt(sum(x*x for x in v.values())) or 1; return {t:x/z for t,x in v.items()}
TV=[vec(d) for d in docs[:len(train)]]; PV=[vec(d) for d in docs[len(train):]]
inv=collections.defaultdict(list)
for j,v in enumerate(TV):
    for t,x in v.items(): inv[t].append((j,x))
res=[]
for i,p in enumerate(PV):
    acc=collections.Counter()
    for t,x in p.items():
        for j,y in inv.get(t,()): acc[j]+=x*y
    j,s=acc.most_common(1)[0]; res.append((s,i,j))
nn=sorted(r[0] for r in res)
print("nn cos p50 %.3f p90 %.3f max %.3f"%(nn[len(nn)//2],nn[int(.9*len(nn))],nn[-1]))
for s,i,j in sorted(res,reverse=True)[:6]:
    print("%.3f | %s | %s\n      ~ %s | %s"%(s,probe[i]["scenario"],probe[i]["instruction"][:150],train[j].get("scenario",train[j]["family"]),train[j]["instruction"][:150]))
