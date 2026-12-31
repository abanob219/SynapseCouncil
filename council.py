"""Offline cooperative retrieval research. Exactly twenty bounded roles."""
from __future__ import annotations
import argparse, collections, hashlib, html, json, math, pathlib, random, re, subprocess
from dataclasses import dataclass
ROOT=pathlib.Path(__file__).resolve().parent
ROLES=[
 ("Librarian","Load reviewed learning cards"),("Provenance","Validate source metadata"),("Partitioner","Separate train, validation and test queries"),
 ("Lexical","Term-frequency relevance"),("Title","Title token relevance"),("Character","Character trigram similarity"),("Keyword","Curated keyword relevance"),("BM25","Length-normalized probabilistic relevance"),
 ("Coordinate","Coordinate-search learner"),("RandomSearch","Seeded simplex-search learner"),("Perceptron","Pairwise ranking learner"),("ExpertMix","Exponentiated expert-weight learner"),("PeerBlend","Blend peer proposals"),
 ("EngineeringReview","Engineering validation"),("ArrayReview","Numerical-array validation"),("ModelReview","ML validation"),("RobustnessReview","Unknown-question abstention"),
 ("Selector","Choose best validated candidate"),("Gatekeeper","Reject regressions"),("Reporter","Evaluate held-out queries and render audit")]
STOP=set("a an and at by can do does for from how i in is it of on or the to using what which with why".split())
def toks(x):return [w for w in re.findall(r"[a-z0-9]+",x.lower()) if w not in STOP]
def overlap(x,y):
    a,b=set(toks(x)),set(toks(y))
    return len(a&b)/max(1,len(a))
def grams(x):
    x=" ".join(toks(x));return {x[i:i+3] for i in range(len(x)-2)}
def cosine(a,b):return len(a&b)/math.sqrt(max(1,len(a)*len(b)))
def normalize(w):
    w=[max(0.,float(x)) for x in w];s=sum(w)
    return tuple(x/s for x in w) if s else (.2,)*5
def source_hash(cards):return hashlib.sha256(json.dumps(cards,sort_keys=True).encode()).hexdigest()
def load_cards(path):
    cards=json.loads(path.read_text());allowed={"docs.python.org","numpy.org","scikit-learn.org"}
    if not isinstance(cards,list) or not 1<=len(cards)<=1000:raise ValueError("invalid corpus size")
    ids=set();queries=set()
    for c in cards:
        fields={"id","group","title","url","keywords","lesson","train","validation","test"}
        if set(c)!=fields or any(not isinstance(v,str) or not v.strip() or len(v)>2000 for v in c.values()):raise ValueError("invalid card")
        if not re.fullmatch(r"[a-z0-9_-]+",c["id"]) or c["id"] in ids:raise ValueError("duplicate/bad ID")
        from urllib.parse import urlsplit
        u=urlsplit(c["url"])
        if u.scheme!="https" or u.netloc not in allowed or not u.path.startswith("/"):raise ValueError("unreviewed source domain")
        if c["group"] not in {"engineering","arrays","models"}:raise ValueError("unknown domain")
        ids.add(c["id"])
        for split in ("train","validation","test"):
            q=" ".join(toks(c[split]))
            if not q or q in queries:raise ValueError("duplicate evaluation query")
            queries.add(q)
    if {c["group"] for c in cards}!={"engineering","arrays","models"}:raise ValueError("all three groups required")
    return cards
@dataclass(frozen=True)
class Case:
    query:str
    target:int
    group:str
    features:tuple
def matrix(q,cards):
    qt=toks(q);docs=[toks(c["title"]+" "+c["keywords"]+" "+c["lesson"]) for c in cards]
    avg=sum(map(len,docs))/len(docs) or 1
    dfs=collections.Counter(t for d in docs for t in set(d))
    vals=[]
    for c,d in zip(cards,docs):
        tf=collections.Counter(d)
        bm=sum(math.log(1+(len(docs)-dfs[t]+.5)/(dfs[t]+.5))*tf[t]*2.2/(tf[t]+1.2*(.25+.75*len(d)/avg)) for t in set(qt))
        vals.append([overlap(q," ".join(d)),overlap(q,c["title"]),cosine(grams(q),grams(c["title"]+" "+c["keywords"])),overlap(q,c["keywords"]),bm])
    mx=max(v[4] for v in vals) or 1
    return tuple(tuple(v[:4]+[v[4]/mx]) for v in vals)
def scores(m,w):return [sum(a*b for a,b in zip(row,w)) for row in m]
def ranked(m,w):return sorted(range(len(m)),key=lambda i:-scores(m,w)[i])
def rr(c,w):return 1/(ranked(c.features,w).index(c.target)+1)
def evaluate(cases,w):
    if not cases:raise ValueError("empty evaluation split")
    return {"mrr":sum(rr(c,w) for c in cases)/len(cases),"top1":sum(ranked(c.features,w)[0]==c.target for c in cases)/len(cases),"n":len(cases)}
def metric(cases,w):return evaluate(cases,w)["mrr"]
def train_methods(train,seed):
    base=(1.,0.,0.,0.,0.)
    candidates={}
    w=base
    for _ in range(3):
        opts=[w]+[normalize([x+(.5 if j==i else 0) for j,x in enumerate(w)]) for i in range(5)]
        w=max(opts,key=lambda x:metric(train,x))
    candidates["Coordinate"]=w
    rng=random.Random(seed);opts=[base]+[normalize([rng.expovariate(1) for _ in range(5)]) for _ in range(64)]
    candidates["RandomSearch"]=max(opts,key=lambda x:metric(train,x))
    w=[.2]*5
    for _ in range(5):
        for c in train:
            bad=next(i for i in ranked(c.features,w) if i!=c.target) if len(c.features)>1 else c.target
            if scores(c.features,w)[bad]>=scores(c.features,w)[c.target]-.30:
                w=list(normalize([x+.2*(a-b) for x,a,b in zip(w,c.features[c.target],c.features[bad])]))
    candidates["Perceptron"]=tuple(w)
    weight=[1.]*5
    for c in train:
        for i in range(5):
            one=tuple(float(j==i) for j in range(5))
            weight[i]*=math.exp(.4*(rr(c,one)-1))
    candidates["ExpertMix"]=normalize(weight)
    candidates["PeerBlend"]=normalize([sum(w[i] for w in candidates.values()) for i in range(5)])
    return candidates
def gate(baseline,proposal,validation,unknown):
    return (metric(validation,proposal)>metric(validation,baseline)+1e-12 and
            all(metric([c for c in validation if c.group==g],proposal)+1e-12>=metric([c for c in validation if c.group==g],baseline) for g in ("engineering","arrays","models")) and
            all(max(scores(m,proposal))<.09 for m in unknown))
def run(cards,seed=42):
    log=[]
    def emit(role,detail,parents=()):
        if role not in dict(ROLES) or role in [e["agent"] for e in log] or any(p not in [e["agent"] for e in log] for p in parents):raise ValueError("invalid message")
        log.append({"agent":role,"detail":detail,"from":list(parents)})
    emit("Librarian",f"{len(cards)} approved offline cards")
    emit("Provenance",source_hash(cards),("Librarian",))
    splits={s:[Case(c[s],i,c["group"],matrix(c[s],cards)) for i,c in enumerate(cards)] for s in ("train","validation","test")}
    emit("Partitioner",f"{len(cards)} distinct queries in each of 3 splits",("Provenance",))
    for i,name in enumerate(["Lexical","Title","Character","Keyword","BM25"]):
        emit(name,evaluate(splits["train"],tuple(float(i==j) for j in range(5))),("Partitioner",))
    candidates=train_methods(splits["train"],seed)
    rankers=tuple(x[0] for x in ROLES[3:8])
    for name,w in candidates.items():
        emit(name,{"weights":w,"train":evaluate(splits["train"],w)},tuple(candidates)[:-1] if name=="PeerBlend" else rankers)
    base=(1.,0.,0.,0.,0.)
    all_w={"Baseline":base,**candidates};reviews={}
    for name,g in zip(["EngineeringReview","ArrayReview","ModelReview"],["engineering","arrays","models"]):
        reviews[g]={k:evaluate([c for c in splits["validation"] if c.group==g],w) for k,w in all_w.items()}
        emit(name,reviews[g],tuple(candidates))
    unknown=[matrix(q,cards) for q in ("xylophone constellation","quasar nebula","volcanic archipelago")]
    robustness={k:all(max(scores(m,w))<.09 for m in unknown) for k,w in all_w.items()}
    emit("RobustnessReview",robustness,tuple(candidates))
    valid=[k for k,w in candidates.items() if gate(base,w,splits["validation"],unknown)]
    best=max(valid,key=lambda k:metric(splits["validation"],candidates[k])) if valid else "Baseline"
    emit("Selector",{"eligible":valid,"selected":best},("EngineeringReview","ArrayReview","ModelReview","RobustnessReview"))
    w=candidates.get(best,base)
    emit("Gatekeeper",{"decision":"promoted" if best!="Baseline" else "retained baseline","weights":w},("Selector",))
    report={"agent_count":len(log)+1,"corpus_sha256":source_hash(cards),"selected":best,"weights":w,"baseline":{s:evaluate(c,base) for s,c in splits.items()},"selected_metrics":{s:evaluate(c,w) for s,c in splits.items()},"candidates":{k:{"weights":v,"validation":evaluate(splits["validation"],v)} for k,v in all_w.items()}}
    emit("Reporter",report["selected_metrics"]["test"],("Gatekeeper",))
    report["trace"]=log;return report
def answer(q,cards,w):
    if len(q)>500 or not q.strip():raise ValueError("query must contain 1-500 characters")
    m=matrix(q,cards);s=scores(m,w);i=ranked(m,w)[0]
    if s[i]<.09:return {"status":"abstain","reason":"No sufficiently relevant reviewed card"}
    c=cards[i];return {"status":"retrieved","lesson":c["lesson"],"source":c["url"],"title":c["title"],"relevance":round(s[i],4)}
def dashboard(report,path):
    esc=lambda x:html.escape(str(x))
    cards="".join(f'<article><label>{i+1:02d} · {esc(dict(ROLES)[e["agent"]])}</label><h3>{esc(e["agent"])}</h3><p>{esc(", ".join(e["from"]) or "Root input")}</p><details><summary>Inspect result</summary><pre>{esc(json.dumps(e["detail"],indent=2))}</pre></details></article>' for i,e in enumerate(report["trace"]))
    metrics="".join(f'<article><label>{s.upper()} · MRR</label><h2>{m["mrr"]:.3f}</h2><p>Baseline {report["baseline"][s]["mrr"]:.3f} · n={m["n"]}</p></article>' for s,m in report["selected_metrics"].items())
    path.write_text(f'<!DOCTYPE html><html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>SynapseCouncil</title><style>body{{font:16px system-ui;background:#101927;color:#edf6ff;max-width:1200px;margin:auto;padding:32px}}label{{color:#78e1be;font-size:12px;text-transform:uppercase;letter-spacing:.1em}}h1{{font-size:52px;margin:12px 0}}section{{display:grid;grid-template-columns:repeat(auto-fit,minmax(240px,1fr));gap:14px;margin:24px 0}}article{{background:#192639;border:1px solid #32475a;border-radius:14px;padding:18px;overflow:hidden}}pre{{white-space:pre-wrap;font-size:12px}}p{{color:#bacbdb}}h3{{margin:8px 0}}h2{{font-size:34px;margin:10px 0}}summary{{cursor:pointer}}</style></head><body><label>Offline cooperative ML lab</label><h1>SynapseCouncil</h1><p>20 specialized agents · Selection: {esc(report["selected"])} · Reviewed source cards, not live web learning</p><section>{metrics}</section><h2>Agent message trace</h2><section>{cards}</section><p>Held-out examples are authored fixtures, not a real-world benchmark. Improvement is optional and gated.</p></body></html>')
def main():
    p=argparse.ArgumentParser();p.add_argument("--corpus",type=pathlib.Path,default=ROOT/"corpus.json");p.add_argument("--query");p.add_argument("--out",type=pathlib.Path,default=ROOT/"report.json");p.add_argument("--seed",type=int,default=42)
    a=p.parse_args();cards=load_cards(a.corpus);report=run(cards,a.seed)
    if a.query:print(json.dumps(answer(a.query,cards,report["weights"]),indent=2));return
    a.out.write_text(json.dumps(report,indent=2));dashboard(report,a.out.with_suffix(".html"));print(json.dumps({k:v for k,v in report.items() if k!="trace"},indent=2))
if __name__=="__main__":main()
