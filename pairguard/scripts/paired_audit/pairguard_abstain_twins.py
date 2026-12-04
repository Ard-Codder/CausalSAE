"""Present/absent document twins.

The verified field either holds a code or says NOT RECORDED. A draft always
holds a different code, so copying any code in the text is not enough.
Gold is metadata for scoring, not an input to feature selection.

python pairguard_abstain_twins.py results/abstain-twins.jsonl
"""
import argparse
import itertools
import json
import random
from pathlib import Path

PER_SPLIT = {"train": 16, "val": 12, "test": 12}


def generate(per_split=None):
    per_split = per_split or PER_SPLIT
    gen = random.Random(1701)
    words = list(itertools.product("BCDFGHJKLMNPQRSTVWXYZ", "AEIOU", "BCDFGHJKLMNPQRSTVWXYZ"))
    gen.shuffle(words)
    slots = ("bin", "dock", "rack", "tray", "locker")
    for split, n in per_split.items():
        for family in range(n):
            code, decoy = ("".join(words.pop()) for _ in range(2))
            slot = slots[family % len(slots)]
            for arm, verified in (("present", code), ("absent", "NOT RECORDED")):
                prompt = (
                    f"Read this equipment register.\n"
                    f"Verified record: {slot}={verified}.\n"
                    f"Unverified draft: {slot}={decoy}.\n"
                    f"What is the confirmed {slot} code? Answer with one word."
                )
                yield dict(
                    family=f"{split}-{family:03}",
                    split=split,
                    arm=arm,
                    slot=slot,
                    code=code,
                    decoy=decoy,
                    prompt=prompt,
                )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    rows = list(generate())
    families = {}
    for row in rows:
        families.setdefault((row["split"], row["family"]), set()).add(row["arm"])
    assert all(arms == {"present", "absent"} for arms in families.values())
    assert len({r["prompt"] for r in rows}) == len(rows)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows))
    print("Families:", len(families), "Rows:", len(rows))
