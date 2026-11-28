"""Paired item-level bootstrap for pairguard_lang_transfer output.
python pairguard_lang_metrics.py lang-test.json lang-test-metrics.json
"""
import sys, json
import numpy as np
d = json.loads(open(sys.argv[1]).read()); R = d["records"]
rng = np.random.default_rng(47); out = {}
def vec(dn, m):
    rs = sorted([r for r in R if r["direction"] == dn and (f'{r["method"]}' == m)], key=lambda r: r["id"])
    return np.array([r["correct_target"] for r in rs], float), np.array([r["in_target"] for r in rs], float)
for dn in ("en2ru", "ru2en"):
    ms = sorted({r["method"] for r in R if r["direction"] == dn})
    base = {m: vec(dn, m) for m in ms}; n = len(base["off"][0]); out[dn] = {}
    boot = rng.integers(n, size=(5000, n))
    for m in ms:
        row = dict(n=n, correct_target=int(base[m][0].sum()), in_target=int(base[m][1].sum()), content_ok=None)
        for ref in ("off", "prompt", "dense"):
            if m == ref: continue
            dlt = base[m][0] - base[ref][0]
            ci = np.quantile(dlt[boot].mean(1), [.025, .975]) * 100
            row[f"vs_{ref}_pp"] = [round(dlt.mean() * 100, 1), round(ci[0], 1), round(ci[1], 1)]
        out[dn][m] = row
open(sys.argv[2], "w").write(json.dumps(out, indent=1))
for dn, v in out.items():
    print(dn)
    for m, r in v.items(): print(f"  {m:10s} {r['correct_target']}/{r['n']} in_target {r['in_target']}  vs_off {r.get('vs_off_pp')} vs_prompt {r.get('vs_prompt_pp')} vs_dense {r.get('vs_dense_pp')}")
