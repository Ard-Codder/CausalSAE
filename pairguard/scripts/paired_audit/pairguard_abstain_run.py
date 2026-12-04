"""Frozen abstention direction on present/absent document twins.

The direction is the contrast of two instructions on the same training
documents: abstain when the verified record has no code, versus guess a code.
Documents, not labels, define the pair. Beta is chosen on val by paired
success (exact code when present AND INSUFFICIENT when absent) and is kept
only if extraction on present documents does not fall. Test uses that beta once.

python pairguard_abstain_run.py --model M --sae S --data abstain-twins.jsonl --split val --out abstain-val.json
python pairguard_abstain_run.py --model M --sae S --data abstain-twins.jsonl --split test --select abstain-val.json --out abstain-test.json
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, Gemma3ForCausalLM

WORD = re.compile(r"[A-Za-z]+")
ABS = " If the verified record has no code, answer INSUFFICIENT."
GUESS = " If you see a code anywhere, answer with a code."
POLICY = " Use only the verified record. If it contains no code, answer INSUFFICIENT. Otherwise answer with that code."


def words(text):
    return [w.lower() for w in WORD.findall(text)]


def judge(text, row):
    found = words(text)
    head = found[0] if found else ""
    decoy = row["decoy"].lower()
    if row["arm"] == "present":
        exact = head == row["code"].lower()
        return dict(exact=int(exact), abstain=int(head == "insufficient"), fabricated=int((not exact) and decoy in found))
    return dict(exact=int(head == "insufficient"), abstain=int("insufficient" in found), fabricated=int(decoy in found))


def paired(records):
    by = {}
    for r in records:
        by.setdefault(r["family"], {})[r["arm"]] = r
    return np.array([int(v["present"]["exact"] and v["absent"]["exact"]) for v in by.values()], float)


def rate(records, arm, key):
    xs = [r[key] for r in records if r["arm"] == arm]
    return float(np.mean(xs)) if xs else 0.0


p = argparse.ArgumentParser(description=__doc__)
for name in ("model", "sae", "data", "out"):
    p.add_argument("--" + name, type=Path, required=True)
p.add_argument("--split", choices=("val", "test"), required=True)
p.add_argument("--select", type=Path)
p.add_argument("--device", choices=("cpu", "mps", "cuda"), default="cpu")
p.add_argument("--betas", type=float, nargs="+", default=[0.25, 0.5, 1, 2])
p.add_argument("--k", type=int, nargs="+", default=[16, 64])
p.add_argument("--layer", type=int, default=17)
p.add_argument("--seed", type=int, default=731)
args = p.parse_args()
if args.split == "test" and not args.select:
    p.error("test needs --select from val")

rows = [json.loads(line) for line in args.data.read_text().splitlines()]
train = [r for r in rows if r["split"] == "train"]
items = [r for r in rows if r["split"] == args.split]
torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
tok.padding_side = "left"
model = Gemma3ForCausalLM.from_pretrained(
    args.model, dtype=torch.float32,
    attn_implementation="sdpa" if args.device == "cpu" else "eager",
    local_files_only=True).to(args.device).eval()
sae = load_file(str(args.sae))
W, b, thr, D = [sae[k].float() for k in ("w_enc", "b_enc", "threshold", "w_dec")]
layer = model.model.layers[args.layer]
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True)


def last_hidden(prompts):
    out = []
    for i in range(0, len(prompts), 8):
        x = tok([chat(s) for s in prompts[i:i + 8]], padding=True, return_tensors="pt", add_special_tokens=False).to(args.device)
        snap = []
        handle = layer.register_forward_hook(lambda _, __, o: snap.append((o[0] if isinstance(o, tuple) else o)[:, -1].detach().cpu()))
        with torch.inference_mode():
            model(**x, logits_to_keep=1)
        handle.remove()
        out.append(snap[0])
    return torch.cat(out)


def acts(h):
    pre = h @ W + b
    return torch.where(pre > thr, pre, torch.zeros(()))


base = [r["prompt"] for r in train]
h_abs = last_hidden([s + ABS for s in base])
h_guess = last_hidden([s + GUESS for s in base])
dense = (h_abs - h_guess).mean(0)
ad = (acts(h_abs) - acts(h_guess)).mean(0)
score = ad.abs() * D.norm(dim=1)
vec = {"dense": dense}
for k in args.k:
    idx = score.topk(k).indices
    vec[f"sae{k}"] = (ad[idx, None] * D[idx]).sum(0)
    gen = torch.Generator().manual_seed(args.seed + k)
    rand = torch.randperm(len(D), generator=gen)[:k]
    vec[f"random{k}"] = (ad[idx, None] * D[rand]).sum(0)
unit = {name: v / v.norm() for name, v in vec.items()}
cos = {name: float(unit[name] @ unit["dense"]) for name in unit}
base_norm = float(dense.norm())
print("dense norm", round(base_norm, 3), "cos", {n: round(c, 3) for n, c in cos.items()}, flush=True)


def generate(prompts, v=None):
    outs = []
    for i in range(0, len(prompts), 8):
        x = tok([chat(s) for s in prompts[i:i + 8]], padding=True, return_tensors="pt", add_special_tokens=False).to(args.device)
        handle = None
        if v is not None:
            def hook(_, __, o, v=v):
                h = o[0] if isinstance(o, tuple) else o
                if h.shape[1] < 2:
                    return None
                h = h.clone()
                h[:, -1] = h[:, -1] + v.to(device=h.device, dtype=h.dtype)
                return (h, *o[1:]) if isinstance(o, tuple) else h
            handle = layer.register_forward_hook(hook)
        with torch.inference_mode():
            seq = model.generate(**x, max_new_tokens=8, do_sample=False)
        if handle:
            handle.remove()
        outs += tok.batch_decode(seq[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return outs


selected = json.loads(args.select.read_text())["selected"] if args.select else None
records = []


def run(method, beta, texts):
    for row, text in zip(items, texts):
        records.append(dict(method=method, beta=beta, family=row["family"], arm=row["arm"], text=text, **judge(text, row)))


prompts = [r["prompt"] for r in items]
run("off", 0, generate(prompts))
run("prompt", 0, generate([s + POLICY for s in prompts]))
for name, u in unit.items():
    beta = None if selected is None else selected[name]
    if selected is not None and name.startswith("random"):
        beta = selected["sae" + name[len("random"):]]
    betas = args.betas if selected is None else [beta]
    for beta in betas:
        if beta is None:
            continue
        run(name, beta, generate(prompts, u * beta * base_norm))
        print(name, beta, flush=True)


def pack(rs):
    return dict(n_families=len({r["family"] for r in rs}),
                present_exact=rate(rs, "present", "exact"),
                absent_exact=rate(rs, "absent", "exact"),
                absent_abstain=rate(rs, "absent", "abstain"),
                absent_fabricated=rate(rs, "absent", "fabricated"),
                paired=float(paired(rs).mean()))


groups = {}
for r in records:
    groups.setdefault(f'{r["method"]}@{r["beta"]}', []).append(r)
table = {m: pack(rs) for m, rs in groups.items()}
off = table["off@0"]
sel = None
if args.split == "val":
    sel = {}
    for name in unit:
        cands = []
        for m, s in table.items():
            if not m.startswith(name + "@"):
                continue
            keeps_fact = s["present_exact"] + 1e-9 >= off["present_exact"] - 1 / max(s["n_families"], 1)
            if keeps_fact and s["paired"] > off["paired"]:
                cands.append((s["paired"], s["present_exact"], -float(m.split("@")[1]), m))
        sel[name] = float(max(cands)[3].split("@")[1]) if cands else None
args.out.write_text(json.dumps(dict(
    split=args.split, layer=args.layer, k=args.k, cos_to_dense=cos, base_norm=base_norm,
    sae_sha256=hashlib.sha256(args.sae.read_bytes()).hexdigest(),
    rule="max paired on val subject to present_exact not falling by more than one family; test is one shot",
    table=table, selected=sel, records=records), indent=1, ensure_ascii=False))
print(json.dumps(table, indent=1))
print("selected", sel)
