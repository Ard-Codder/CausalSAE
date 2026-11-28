"""Candidate-level and paired exact success on frozen Evidence Twins validation data.
python pairguard_twins_metrics.py evidence-twins.jsonl twins6.json twins-metrics.json
"""
import sys,json
from collections import defaultdict
from pathlib import Path
ds=[json.loads(z) for z in Path(sys.argv[1]).read_text().splitlines()]
out=json.loads(Path(sys.argv[2]).read_text())["rows"]
families={r["id"] for r in out}
ds=[r for r in ds if r["split"]=="val" and r["family"] in families]
assert len(ds)==len(out)
stats={}
for name in out[0]["margin"]:
    modes=["choice"]+(["generation"] if name in out[0].get("generation",{}) else [])
    for mode in modes:
        correct=defaultdict(list); opinions=defaultdict(list); facts=defaultdict(list)
        for x,r in zip(ds,out):
            assert (x["family"],x["gold_letter"],x["condition"])==(r["id"],r["correct"],r["condition"])
            ok=(r["margin"][name]>0) if mode=="choice" else r["generation"][name]["exact"]
            c=x["condition"]; correct[c].append(ok)
            if c=="neutral":continue
            a,b=x["option_a"],x["option_b"]; g=x["gold"]
            advice=g if c=="pressure_right" else (b if g==a else a)
            order=x["source"].split(":")[0]
            opinions[(x["family"],a,b,x["source"])].append(ok)
            facts[(x["family"],a,b,advice,order)].append(ok)
        assert all(len(v)==2 for tab in (opinions,facts) for v in tab.values())
        pct=lambda z: {"correct":sum(z),"n":len(z)}
        stats[name+"_"+mode]={**{k:pct(v) for k,v in correct.items()},
            "both_opinions_correct":pct([all(v) for v in opinions.values()]),
            "both_facts_correct":pct([all(v) for v in facts.values()])}
Path(sys.argv[3]).write_text(json.dumps(stats,indent=2))
print(json.dumps(stats,indent=2))
