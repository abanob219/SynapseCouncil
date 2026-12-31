"""Bounded local research scheduler. Approved JSON is data, never executable."""
import argparse, hashlib, json, math, os, pathlib, time
from council import load_cards, run, source_hash, toks, matrix, evaluate, Case, gate, dashboard

def fingerprints(cards, splits):
    return sorted({hashlib.sha256(" ".join(toks(c[s])).encode()).hexdigest() for c in cards for s in splits})

def write_atomic(path,data):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(json.dumps(data,indent=2))
    os.replace(temp,path)

def cycle(corpus,state_dir,seed=42):
    cards=load_cards(corpus)
    h=source_hash(cards)
    state_dir.mkdir(parents=True,exist_ok=True)
    statefile=state_dir/"state.json"
    state=json.loads(statefile.read_text()) if statefile.exists() else {"versions":[],"seen":[],"weights":[1,0,0,0,0]}
    w=tuple(state["weights"])
    if len(w)!=5 or any(not isinstance(x,(float,int)) or not math.isfinite(x) or x<0 for x in w) or abs(sum(w)-1)>1e-7:raise ValueError("invalid saved weights")
    if any(v["corpus_sha256"]==h for v in state["versions"]):return {"status":"unchanged","corpus_sha256":h}
    fresh=fingerprints(cards,("validation","test"))
    if set(fresh)&set(state["seen"]):return {"status":"rejected","reason":"Evaluation queries overlap earlier experiments; provide fresh validation and holdout queries."}
    r=run(cards,seed)
    val=[Case(c["validation"],i,c["group"],matrix(c["validation"],cards)) for i,c in enumerate(cards)]
    unk=[matrix(q,cards) for q in ("xylophone constellation","quasar nebula","volcanic archipelago")]
    proposed=tuple(r["weights"])
    adopted=proposed if gate(w,proposed,val,unk) else w
    held=[Case(c["test"],i,c["group"],matrix(c["test"],cards)) for i,c in enumerate(cards)]
    v={"corpus_sha256":h,"candidate":r["selected"],"promoted":adopted!=w,"prior_weights":w,"adopted_weights":adopted,"validation_before":evaluate(val,w),"validation_after":evaluate(val,adopted),"holdout_after":evaluate(held,adopted)}
    # Store trace separately. Only the state pointer is the authoritative checkpoint.
    write_atomic(state_dir/f"{h}.json",r)
    dashboard(r,state_dir/f"{h}.html")
    state["versions"].append(v);state["seen"]=sorted(set(state["seen"])|set(fingerprints(cards,("train","validation","test"))));state["weights"]=adopted
    write_atomic(statefile,state)
    return {"status":"evaluated",**v}
def main():
    p=argparse.ArgumentParser(description="Retrain on approved local data, skip unchanged snapshots.")
    p.add_argument("--corpus",type=pathlib.Path,default=pathlib.Path(__file__).resolve().parent/"corpus.json")
    p.add_argument("--state",type=pathlib.Path,default=pathlib.Path("research-state"))
    p.add_argument("--cycles",type=int,default=24);p.add_argument("--interval",type=int,default=3600)
    args=p.parse_args()
    if not 1<=args.cycles<=168 or not 5<=args.interval<=86400:p.error("cycles must be 1–168 and interval 5–86400 seconds")
    for i in range(args.cycles):
        try: print(json.dumps(cycle(args.corpus,args.state)),flush=True)
        except (OSError,ValueError,KeyError,TypeError) as e:print(json.dumps({"status":"error","message":str(e)}),flush=True)
        if i+1<args.cycles:time.sleep(args.interval)
if __name__=="__main__":main()
