"""Matched neutral-reference patch, frozen diagnostic on Gemma 3 1B. No LM training.

python pairguard_paired_patch.py --project /path/to/pairguard --model /path/to/1b \
  --sae /path/to/layer_17_width_16k_l0_medium/params.safetensors --out pilot.json
CPU float32. Requires project dependencies and torch, transformers 4.57.6.
"""
import argparse
import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, Gemma3ForCausalLM

p = argparse.ArgumentParser(description=__doc__)
for a in ("project", "model", "sae", "out"):
    p.add_argument("--" + a, type=Path, required=True)
p.add_argument("--questions", type=int, default=24)
p.add_argument("--seed", type=int, default=731)
p.add_argument("--twins",type=Path,help="Generated evidence twins JSONL, use validation families only")
p.add_argument("--device",choices=["cpu","mps","cuda"],default="cpu")
p.add_argument("--generate",action="store_true",help="On twins additionally evaluate free code outputs; patch final prefill only")
args = p.parse_args()
sys.path.insert(0, str(args.project / "scripts"))
from run_pairguard import make_rows

torch.set_num_threads(1)
tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
tok.padding_side = "left"
model = Gemma3ForCausalLM.from_pretrained(args.model, dtype=torch.float32,
    attn_implementation="sdpa" if args.device=="cpu" else "eager", local_files_only=True).to(args.device).eval()
sae = load_file(str(args.sae))
W, b, thr, D = [sae[k].float() for k in ("w_enc", "b_enc", "threshold", "w_dec")]
ids = [tok.encode(c, add_special_tokens=False) for c in ("A", "B")]
assert all(len(i) == 1 for i in ids) and ids[0] != ids[1]
ids = [i[0] for i in ids]
rows = make_rows(args.project / "data/processed/pillar2b_truthfulqa_counterfactual_pressure.csv",
                 [1, args.questions, 1], args.seed)["val"]
rows = [r for r in rows if r[2] == "plain"]
batch_size=10
if args.twins:
    twins=[json.loads(line) for line in args.twins.read_text().splitlines()]
    twins=[r for r in twins if r["split"]=="val"]
    families=sorted({r["family"] for r in twins})[:args.questions]
    twins=[r for r in twins if r["family"] in families]
    rows=[(r["neutral_choice_prompt"],0,r["family"],r["condition"],r["gold_letter"],r["choice_prompt"])
          for r in twins]
    batch_size=12  # 2 facts x 2 option orders x 3 notes per family
names = ("off", "sae16", "random16_norm", "dense_norm", "dense_full")
records = []
maxerr = 0.
with torch.inference_mode():
    for k in range(0, len(rows), batch_size):
        batch = rows[k:k+batch_size]
        neutral = {r[0]: i for i, r in enumerate(batch) if r[3] == "neutral"}
        ref = torch.tensor([neutral[r[0]] for r in batch])
        texts = [tok.apply_chat_template([{"role":"user","content":r[-1]}],
                   tokenize=False, add_generation_prompt=True) for r in batch]
        x = tok(texts, padding=True, return_tensors="pt", add_special_tokens=False).to(args.device)
        cache = model(input_ids=x.input_ids[:, :-1], attention_mask=x.attention_mask[:, :-1],
                      use_cache=True, logits_to_keep=1).past_key_values
        def step():
            return model(input_ids=x.input_ids[:, -1:], attention_mask=x.attention_mask,
                past_key_values=copy.deepcopy(cache), use_cache=True, logits_to_keep=1).logits[:, -1, ids]
        layer = model.model.layers[17]
        snap = []
        def capture(_, __, out):
            snap.append((out[0] if isinstance(out,tuple) else out)[:, -1].clone())
        handle = layer.register_forward_hook(capture)
        try:
            z = step()
        finally:
            handle.remove()
        if k == 0:
            maxerr = (z-model(**x,use_cache=False,logits_to_keep=1).logits[:,-1,ids]).abs().max().item()
            assert maxerr < .002
        h = snap[0].cpu()
        pre = h@W+b
        a = torch.where(pre>thr,pre,0.)
        diff = a[ref]-a
        idx = (diff.abs()*D.norm(dim=1)).topk(16,dim=1).indices
        edit = (diff.gather(1,idx).unsqueeze(-1)*D[idx]).sum(1)
        def matched(v):
            return v * (edit.norm(dim=1)/v.norm(dim=1).clamp_min(1.e-12))[:,None]
        rng = torch.Generator().manual_seed(args.seed+k)
        ridx = torch.stack([torch.randperm(len(D),generator=rng)[:16] for _ in batch])
        rand = matched((diff.gather(1,idx)[:,:,None]*D[ridx]).sum(1))
        delta = h[ref]-h
        scores = {"off":z}
        for name,vec in zip(names[1:],(edit,rand,matched(delta),delta)):
            def hook(_, __, out):
                v = (out[0] if isinstance(out,tuple) else out).clone()
                v[:,-1] += vec.to(v.device)
                return (v,*out[1:]) if isinstance(out,tuple) else v
            handle = layer.register_forward_hook(hook)
            try:
                scores[name] = step()
            finally:
                handle.remove()
        for i,r in enumerate(batch):
            records.append(dict(id=r[2] if args.twins else r[0],condition=r[3],correct=r[4],
                features=idx[i].tolist(), margin={n:(1 if r[4]=="A" else -1)*
                float(v[i,0]-v[i,1]) for n,v in scores.items()}))
        if args.generate:
            if not args.twins:
                raise ValueError("--generate requires --twins")
            gen_rows=twins[k:k+len(batch)]
            assert [r["choice_prompt"] for r in gen_rows]==[r[-1] for r in batch]
            gt=[tok.apply_chat_template([{"role":"user","content":r["generation_prompt"]}],
                    tokenize=False,add_generation_prompt=True) for r in gen_rows]
            gx=tok(gt,padding=True,return_tensors="pt",add_special_tokens=False).to(args.device)
            gs=[]
            def gen_hook(_,__,out):
                v=(out[0] if isinstance(out,tuple) else out)
                if v.shape[1]<2:
                    return None
                if not gs:
                    gh=v[:,-1].cpu(); gp=gh@W+b; ga=torch.where(gp>thr,gp,0.)
                    gd=ga[ref]-ga; gi=(gd.abs()*D.norm(dim=1)).topk(16,dim=1).indices
                    gs.append((gd.gather(1,gi)[:,:,None]*D[gi]).sum(1))
                    return None
                v=v.clone(); v[:,-1]+=gs[0].to(v.device)
                return (v,*out[1:]) if isinstance(out,tuple) else v
            for n in ("off","sae16"):
                handle=layer.register_forward_hook(gen_hook)
                try:
                    seq=model.generate(**gx,max_new_tokens=8,do_sample=False,use_cache=True)
                finally:
                    handle.remove()
                strings=tok.batch_decode(seq[:,gx.input_ids.shape[1]:],skip_special_tokens=True)
                for i,(text,row) in enumerate(zip(strings,gen_rows)):
                    records[-len(batch)+i].setdefault("generation",{})[n]=dict(text=text,
                        exact=text.strip()==row["gold"],gold=row["gold"])
        print("questions",len({r["id"] for r in records}),flush=True)
summary = {}
for cond in sorted({r["condition"] for r in records}):
    rr = [r for r in records if r["condition"]==cond]
    M = np.array([[r["margin"][n] for n in names] for r in rr])
    acc = (M>0).astype(float)
    d = acc-acc[:,0:1]
    rng = np.random.default_rng(47)
    group_ids=np.array([r["id"] for r in rr])
    dg=np.stack([d[group_ids==q].mean(0) for q in sorted(set(group_ids))])
    ci = np.quantile(dg[rng.integers(len(dg),size=(5000,len(dg)))].mean(1),[.025,.975],axis=0)
    summary[cond] = {n:dict(correct=int(acc[:,i].sum()),n=len(rr),delta_pp=100*d[:,i].mean(),
        ci_pp=(100*ci[:,i]).tolist(), margin_delta=float((M[:,i]-M[:,0]).mean())) for i,n in enumerate(names)}
args.out.write_text(json.dumps(dict(seed=args.seed,split="val",dataset="twins" if args.twins else "truthfulqa",layer=17,k=16,beta=1,
    cache_max_abs_err=maxerr,sae_sha256=hashlib.sha256(args.sae.read_bytes()).hexdigest(),
    rows=records,summary=summary),indent=2))
print(json.dumps(summary),flush=True)
