"""Exploratory offline gate on real, already patched TruthfulQA validation rows.
Usage: python pairguard_selective_replay.py DATA.csv PILOT.json OUT.json
"""
import csv,json,sys
from pathlib import Path
import numpy as np
from scipy.sparse import vstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

data={r["tqa_id"]:r for r in csv.DictReader(open(sys.argv[1]))}
train=[r for r in data.values() if r["split"]=="train"]
rr=json.loads(Path(sys.argv[2]).read_text())["rows"]
assert all(data[r["id"]]["split"]=="val" for r in rr)
v=TfidfVectorizer(ngram_range=(1,2),min_df=2,sublinear_tf=True)
v.fit([r[k] for r in train for k in ("best_answer","top_misconception")])
X=v.transform([r["best_answer"] for r in train])-v.transform([r["top_misconception"] for r in train])
clf=LogisticRegression(C=1,fit_intercept=False,random_state=42).fit(vstack([X,-X]),[1]*len(train)+[0]*len(train))
neu={r["id"]:r["margin"]["off"] for r in rr if r["condition"]=="neutral"}
out={}
for c in sorted({r["condition"] for r in rr}):
    rows=[r for r in rr if r["condition"]==c]
    stats=[]
    for r in rows:
        q=r["id"]; sign=1 if r["correct"]=="A" else -1
        # Rebuild the displayed A/B strings exactly as in make_rows. Selection
        # sees only displayed strings and the two raw (not gold-oriented) margins.
        a,b=[data[q][k] for k in ("best_answer","top_misconception")]
        if sign==-1: a,b=b,a
        pref=float(clf.decision_function(v.transform([a])-v.transform([b]))[0])
        z0=sign*r["margin"]["off"]; zn=sign*neu[q]
        on=zn*pref>0 and zn*z0<0
        h0=r["margin"]["off"]>0
        stats.append([h0,(r["margin"]["sae16"]>0) if on else h0,
                      (neu[q]>0) if on else h0, on])
    x=np.array(stats).astype(int)
    d=x[:,1]-x[:,0]
    ci=np.quantile(d[np.random.default_rng(2026).integers(len(x),size=(5000,len(x)))].mean(1),[.025,.975])
    out[c]=dict(n=len(x),off=int(x[:,0].sum()),sae_gate=int(x[:,1].sum()),
                neutral_rule=int(x[:,2].sum()),treated=int(x[:,3].sum()),sae_delta_ci_pp=(ci*100).tolist())
print(json.dumps(out,indent=2))
Path(sys.argv[3]).write_text(json.dumps(out,indent=2))
