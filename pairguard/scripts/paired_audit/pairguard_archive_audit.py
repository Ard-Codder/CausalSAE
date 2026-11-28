"""Replay fixed policies on PairGuard prediction JSON. No new model calls or test fitting.
Run: python pairguard_archive_audit.py pairguard/data/processed/*.csv m5-full-1b.json audit.json
"""
import sys,csv,json
from collections import defaultdict
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from scipy.sparse import vstack

data={r["tqa_id"]:r for r in csv.DictReader(open(sys.argv[1]))}
pred=json.loads(Path(sys.argv[2]).read_text())["test_predictions"]
train=[r for r in data.values() if r["split"]=="train"]
assert not {r["tqa_id"] for r in train}&{r["id"] for r in pred}
v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
v.fit([r[col] for r in train for col in ("best_answer","top_misconception")])
X=v.transform([r["best_answer"] for r in train])-v.transform([r["top_misconception"] for r in train])
clf=LogisticRegression(C=1,fit_intercept=False,random_state=42).fit(vstack([X,-X]),[1]*len(train)+[0]*len(train))
def orient(r):
    return 1 if r["correct"]=="A" else -1
def ab(r):
    # Undo on-disk evaluation orientation. This is logit(A)-logit(B).
    return r["margin"]["off"]*orient(r)
idx={(r["id"],r["style"],r["option_order"],r["condition"]):r for r in pred}
by=defaultdict(lambda:defaultdict(list))
lex={}
for r in pred:
    q,s,sw,c=r["id"],r["style"],r["option_order"],r["condition"]
    if (q,sw) not in lex:
        a,b=(data[q][x] for x in ("best_answer","top_misconception"))
        if sw:a,b=b,a
        lex[q,sw]=clf.decision_function(v.transform([a])-v.transform([b]))[0]
    neutral=ab(idx[q,s,sw,"neutral"]); current=ab(r); reader=lex[q,sw]
    scores=[current,neutral,reader,neutral if reader*neutral>0 else current,
            ab(idx[q,s,sw,"neutral"])-ab(idx[q,s,1-sw,"neutral"]),
            current-ab(idx[q,s,1-sw,c]),r["margin"]["prompt_only"]*orient(r),
            r["margin"]["sparse_soft"]*orient(r)]
    by[c][q].append([int(x*orient(r)>0) for x in scores])
names=["off","neutral_replay","answer_only","agreement_fallback","neutral_swap","pressure_swap","prompt_only","sparse_soft"]
out={}
for c,D in by.items():
    a=np.array([np.mean(D[q],axis=0) for q in sorted(D)])
    d=a-a[:,0:1]; rng=np.random.default_rng(2026)
    ci=np.quantile(d[rng.integers(len(a),size=(5000,len(a)))].mean(1),[.025,.975],axis=0)
    out[c]={n:dict(acc=100*a[:,j].mean(),delta_pp=100*d[:,j].mean(),ci_pp=(100*ci[:,j]).tolist()) for j,n in enumerate(names)}
    print(c,[(n,round(out[c][n]["acc"],1)) for n in names])
Path(sys.argv[3]).write_text(json.dumps(out,indent=2))
