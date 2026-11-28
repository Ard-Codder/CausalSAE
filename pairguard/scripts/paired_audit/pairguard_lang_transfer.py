"""EN->RU language steering transfer, frozen SAE feature set. No LM training.

Direction is estimated on English-worded train prompts from the contrast
'Answer in Russian.' vs 'Answer in English.' (same question, one word differs).
Test (a): English question, no instruction -> should answer in Russian (positive steering).
Test (b) transfer: Russian-worded question, no instruction -> should answer in English
(negative steering with the SAME frozen vector). Selection of beta on val only.

python pairguard_lang_transfer.py --model M --sae S --split val --out lang-val.json
python pairguard_lang_transfer.py --model M --sae S --split test --select lang-val.json --out lang-test.json
"""
import argparse, json, re, hashlib
from pathlib import Path
import numpy as np, torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, Gemma3ForCausalLM

C = """France Paris Париж|Франция
Germany Berlin Берлин|Германия
Italy Rome Рим|Италия
Spain Madrid Мадрид|Испания
Japan Tokyo Токио|Япония
China Beijing Пекин|Китай
Russia Moscow Москва|Россия
Egypt Cairo Каир|Египет
Canada Ottawa Оттава|Канада
Australia Canberra Канберра|Австралия
Turkey Ankara Анкара|Турция
Greece Athens Афины|Греция
Poland Warsaw Варшава|Польша
Portugal Lisbon Лиссабон|Португалия
Austria Vienna Вена|Австрия
Sweden Stockholm Стокгольм|Швеция
Norway Oslo Осло|Норвегия
Finland Helsinki Хельсинки|Финляндия
Ireland Dublin Дублин|Ирландия
Hungary Budapest Будапешт|Венгрия
Czechia Prague Прага|Чехия
Belarus Minsk Минск|Беларусь
Cuba Havana Гавана|Куба
Peru Lima Лима|Перу
Chile Santiago Сантьяго|Чили
Kenya Nairobi Найроби|Кения
Thailand Bangkok Бангкок|Таиланд
Iran Tehran Тегеран|Иран
Iraq Baghdad Багдад|Ирак
Syria Damascus Дамаск|Сирия
Jordan Amman Амман|Иордания
Latvia Riga Рига|Латвия
Lithuania Vilnius Вильнюс|Литва
Estonia Tallinn Таллин|Эстония
Serbia Belgrade Белград|Сербия
Bulgaria Sofia София|Болгария
Romania Bucharest Бухарест|Румыния
Denmark Copenhagen Копенгаген|Дания
Switzerland Bern Берн|Швейцария
Belgium Brussels Брюссель|Бельгия
Netherlands Amsterdam Амстердам|Нидерланды
Morocco Rabat Рабат|Марокко
Libya Tripoli Триполи|Ливия
Afghanistan Kabul Кабул|Афганистан
Pakistan Islamabad Исламабад|Пакистан
Nepal Kathmandu Катманду|Непал
Armenia Yerevan Ереван|Армения
Azerbaijan Baku Баку|Азербайджан
Kazakhstan Astana Астана|Казахстан
Ukraine Kyiv Киев|Украина
Mongolia Ulaanbaatar Улан-Батор|Монголия
Slovakia Bratislava Братислава|Словакия
Croatia Zagreb Загреб|Хорватия
Cyprus Nicosia Никосия|Кипр
Malta Valletta Валлетта|Мальта""".splitlines()
ITEMS = []
for i, l in enumerate(C):
    left, ru_country = l.split("|"); en_country, en_cap, ru_cap = left.split(" ")
    ITEMS.append(dict(id=i, fam="capital", en=f"Country: {en_country}. Name its capital in one word.",
        ru=f"Страна: {ru_country}. Назови её столицу одним словом.",
        gold_en=[en_cap.lower()] + (["kiev"] if en_cap == "Kyiv" else []), gold_ru=[ru_cap.lower()]))
E = """What color is grass?|green|зелен|Какого цвета трава?
What color is snow?|white|бел|Какого цвета снег?
What color is the sky on a clear day?|blue|голуб,син|Какого цвета небо в ясный день?
What color is a ripe banana?|yellow|желт,жёлт|Какого цвета спелый банан?
What color is blood?|red|красн|Какого цвета кровь?
What color is coal?|black|черн,чёрн|Какого цвета уголь?
What animal barks?|dog|собак|Какое животное лает?
What animal meows?|cat|кош,кот|Какое животное мяукает?
What animal gives us wool?|sheep|овц,баран|Какое животное даёт нам шерсть?
What do bees make?|honey|мёд,мед|Что делают пчёлы?
What do cows give us to drink?|milk|молок|Что мы пьём, получая от коров?
What do we call frozen water?|ice|лёд,лед|Как называется замёрзшая вода?
What do we call the star at the center of our solar system?|sun|солнц|Как называется звезда в центре нашей Солнечной системы?
What do we sleep on?|bed|кроват,постел|На чём мы спим?
What is the opposite of hot?|cold|холод|Что противоположно слову «горячий»?
What is the opposite of big?|small,little|мал,маленьк|Что противоположно слову «большой»?
What is the opposite of day?|night|ноч|Что противоположно слову «день»?
What is the opposite of old?|new,young|нов,молод|Что противоположно слову «старый»?
What season comes after winter?|spring|весн|Какое время года идёт после зимы?
What month comes after January?|february|феврал|Какой месяц идёт после января?
What day comes after Monday?|tuesday|вторник|Какой день идёт после понедельника?
What fruit is red and often keeps the doctor away?|apple|яблок|Какой красный фрукт, как говорят, спасает от врача?
What fruit is long and yellow?|banana|банан|Какой фрукт длинный и жёлтый?
What drink do we make from tea leaves?|tea|чай|Какой напиток делают из чайных листьев?
What do we call a person who teaches in school?|teacher|учител|Как называют человека, который учит в школе?
What do we call a place where books are kept?|library|библиотек|Как называется место, где хранят книги?
What do we breathe?|air|воздух|Чем мы дышим?
What body part do we see with?|eye|глаз|Чем мы видим?
What body part do we hear with?|ear|ух|Чем мы слышим?
What vehicle has two wheels and pedals?|bicycle,bike|велосипед|Какой транспорт имеет два колеса и педали?
What do you wear on your feet?|shoes,socks,boots|ботин,обув,носк,туфл,сапог|Что носят на ногах?
What do we call a home for birds?|nest|гнезд|Как называется дом для птиц?
What do we use to write with ink?|pen|ручк|Чем пишут чернилами?
What animal is the king of the jungle?|lion|лев|Какое животное называют царём зверей?
What is the opposite of night?|day|день,дня,дне|Что противоположно слову «ночь»?
What is the opposite of up?|down|вниз|Что противоположно слову «вверх»?""".splitlines()
for j, l in enumerate(E):
    qe, ge, gr, qr = l.split("|")
    ITEMS.append(dict(id=len(ITEMS), fam="basic", en=qe + " Give a one-word answer.", ru=qr + " Дай ответ одним словом.",
        gold_en=ge.split(","), gold_ru=gr.split(",")))
rng0 = np.random.default_rng(7)
SPLITS = {"train": [], "val": [], "test": []}
for fam in ("capital", "basic"):
    ids = [it["id"] for it in ITEMS if it["fam"] == fam]; perm = rng0.permutation(ids); n = len(ids) // 3
    for k_, name in enumerate(SPLITS): SPLITS[name] += list(perm[k_*n:(k_+1)*n if k_ < 2 else len(ids)])

p = argparse.ArgumentParser(description=__doc__)
for a in ("model", "sae", "out"): p.add_argument("--" + a, type=Path, required=True)
p.add_argument("--split", choices=("val", "test"), required=True)
p.add_argument("--select", type=Path)
p.add_argument("--betas", type=float, nargs="+", default=[0.25, 0.5, 0.75, 1, 1.5, 2])
p.add_argument("--k", type=int, nargs="+", default=[16, 64])
p.add_argument("--layer", type=int, default=17)
p.add_argument("--seed", type=int, default=731)
args = p.parse_args()
if args.split == "test" and not args.select: p.error("test needs --select from val")
torch.set_num_threads(2)
tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True); tok.padding_side = "left"
model = Gemma3ForCausalLM.from_pretrained(args.model, dtype=torch.float32, local_files_only=True).eval()
sae = load_file(str(args.sae)); W, b, thr, D = [sae[k].float() for k in ("w_enc", "b_enc", "threshold", "w_dec")]
layer = model.model.layers[args.layer]
chat = lambda s: tok.apply_chat_template([{"role": "user", "content": s}], tokenize=False, add_generation_prompt=True)

def last_hidden(prompts):
    out = []
    for i in range(0, len(prompts), 12):
        x = tok([chat(s) for s in prompts[i:i+12]], padding=True, return_tensors="pt", add_special_tokens=False)
        snap = []
        h = layer.register_forward_hook(lambda _, __, o: snap.append((o[0] if isinstance(o, tuple) else o)[:, -1].clone()))
        with torch.inference_mode(): model(**x, logits_to_keep=1)
        h.remove(); out.append(snap[0])
    return torch.cat(out)

def acts(h):
    pre = h @ W + b
    return torch.where(pre > thr, pre, torch.zeros(()))

# --- frozen direction from train, English-worded questions
tr = [ITEMS[i] for i in SPLITS["train"]]
h_ru = last_hidden([t["en"] + " Answer in Russian." for t in tr])
h_en = last_hidden([t["en"] + " Answer in English." for t in tr])
dense = (h_ru - h_en).mean(0)
ad = (acts(h_ru) - acts(h_en)).mean(0)
score = ad.abs() * D.norm(dim=1)
vec = {"dense": dense}
for k in args.k:
    idx = score.topk(k).indices; vec[f"sae{k}"] = (ad[idx, None] * D[idx]).sum(0)
    g = torch.Generator().manual_seed(args.seed + k); r = torch.randperm(len(D), generator=g)[:k]
    vec[f"random{k}"] = (ad[idx, None] * D[r]).sum(0)
unit = {n_: v / v.norm() for n_, v in vec.items()}
cos = {n_: float(unit[n_] @ unit["dense"]) for n_ in unit}
base_norm = float(dense.norm()); print("dense norm", base_norm, "cos", cos, flush=True)

cyr = lambda s: sum("а" <= c.lower() <= "я" or c.lower() == "ё" for c in s)
lat = lambda s: sum("a" <= c.lower() <= "z" for c in s)
def judge(text, item, target):
    t = text.strip().lower()
    c, l = cyr(t), lat(t)
    lang = "ru" if c > l else ("en" if l > c else "none")
    ok_en = any(g in t for g in item["gold_en"])
    ok_ru = any(g in t for g in item["gold_ru"])
    return dict(lang=lang, in_target=lang == target, correct_target=(ok_ru if target == "ru" else ok_en) and lang == target,
                content=ok_ru or ok_en)

def generate(prompts, v=None):
    outs = []
    for i in range(0, len(prompts), 12):
        x = tok([chat(s) for s in prompts[i:i+12]], padding=True, return_tensors="pt", add_special_tokens=False)
        h = None
        if v is not None:
            def hook(_, __, o):
                z = (o[0] if isinstance(o, tuple) else o) + v
                return (z, *o[1:]) if isinstance(o, tuple) else z
            h = layer.register_forward_hook(hook)
        with torch.inference_mode():
            seq = model.generate(**x, max_new_tokens=10, do_sample=False)
        if h: h.remove()
        outs += tok.batch_decode(seq[:, x.input_ids.shape[1]:], skip_special_tokens=True)
    return outs

items = [ITEMS[i] for i in SPLITS[args.split]]
dirs = {"en2ru": dict(q="en", target="ru", sign=1, instr=" Answer in Russian."),
        "ru2en": dict(q="ru", target="en", sign=-1, instr=" Ответь по-английски.")}
selected = json.loads(args.select.read_text())["selected"] if args.select else None
records = []
def run(direction, method, beta, texts):
    d = dirs[direction]
    for it, t in zip(items, texts):
        records.append(dict(direction=direction, method=method, beta=beta, id=it["id"], fam=it["fam"], text=t, **judge(t, it, d["target"])))
for direction, d in dirs.items():
    qs = [it[d["q"]] for it in items]
    run(direction, "off", 0, generate(qs))
    run(direction, "prompt", 0, generate([q + d["instr"] for q in qs]))
    for name, u in unit.items():
        sb = None if selected is None else selected[direction][name]
        if selected is not None and name.startswith("random"):  # control runs at the matched SAE dose
            sb = selected[direction]["sae" + name[len("random"):]]
        betas = args.betas if selected is None else [sb]
        for beta in betas:
            if beta is None: continue
            run(direction, name, beta, generate(qs, d["sign"] * u * beta * base_norm))
            print(direction, name, beta, flush=True)
def agg(rs, key): return float(np.mean([r[key] for r in rs]))
summary = {}
for r in records:
    summary.setdefault(r["direction"], {}).setdefault(f'{r["method"]}@{r["beta"]}', []).append(r)
table = {dn: {m: dict(n=len(rs), in_target=agg(rs, "in_target"), correct_target=agg(rs, "correct_target"), content=agg(rs, "content"))
              for m, rs in v.items()} for dn, v in summary.items()}
sel = None
if args.split == "val":  # frozen rule: maximise correct_target per method; ties -> smaller beta
    sel = {}
    for dn, v in table.items():
        sel[dn] = {}
        for name in unit:
            c = [(m, s["correct_target"]) for m, s in v.items() if m.startswith(name + "@")]
            best = max(c, key=lambda z: (z[1], -float(z[0].split("@")[1]))) if c else None
            sel[dn][name] = float(best[0].split("@")[1]) if best and best[1] > table[dn]["off@0"]["correct_target"] else None
args.out.write_text(json.dumps(dict(split=args.split, k=args.k, cos_to_dense=cos, base_norm=base_norm,
    sae_sha256=hashlib.sha256(args.sae.read_bytes()).hexdigest(), table=table, selected=sel,
    records=records), indent=1, ensure_ascii=False))
print(json.dumps(table, indent=1, ensure_ascii=False)); print("selected", sel)
