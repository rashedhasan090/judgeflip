"""Regenerate examples/judgments.jsonl (deterministic, seed 7).

A toy arena: three contestants judged by two judges, every prompt judged in
both presentation orders. 'ours' writes long answers, the gpt-4o judge
favours the first slot and longer text, and it shares a family with
gpt-4o-mini. Base quality of 'ours' is slightly *below* 'baseline'.
"""
import json
import math
import random
from pathlib import Path

random.seed(7)
QUALITY = {"ours": -0.2, "baseline": 0.0, "gpt-4o-mini": -0.1}
WORDS = {"ours": (140, 220), "baseline": (60, 110), "gpt-4o-mini": (70, 130)}
JUDGES = {
    "gpt-4o": {"pos": 1.2, "len": 0.3, "self": 0.8, "tie": 0.45},
    "claude-3-5-sonnet": {"pos": 0.2, "len": 0.1, "self": 0.0, "tie": 0.3},
}
PAIRS = [("ours", "baseline"), ("ours", "gpt-4o-mini"), ("baseline", "gpt-4o-mini")]
FILLER = "the answer explains the steps and checks the edge cases".split()


def text(model):
    lo, hi = WORDS[model]
    n = random.randint(lo, hi)
    return " ".join(random.choice(FILLER) for _ in range(n))


def sigmoid(x):
    return 1 / (1 + math.exp(-x))


rows = []
for pid in range(1, 41):
    for ma, mb in PAIRS:
        ra, rb = text(ma), text(mb)
        latent = {m: QUALITY[m] + random.gauss(0, 0.8) for m in (ma, mb)}
        for judge, cfg in JUDGES.items():
            for swapped in (False, True):
                first = mb if swapped else ma
                d = latent[ma] - latent[mb]
                d += cfg["pos"] * (1 if first == ma else -1)
                d += cfg["len"] * (1 if len(ra.split()) > len(rb.split()) else -1)
                for m, sign in ((ma, 1), (mb, -1)):
                    if judge.split("-")[0] == m.split("-")[0]:
                        d += sign * cfg["self"]
                d += random.gauss(0, 0.5)
                p = sigmoid(d)
                if abs(p - 0.5) < cfg["tie"] / 2:
                    winner = "tie"
                else:
                    winner = "A" if p > 0.5 else "B"
                rows.append({
                    "prompt_id": f"q{pid:03d}", "model_a": ma, "model_b": mb,
                    "response_a": ra, "response_b": rb, "swapped": swapped,
                    "judge": judge, "winner": winner,
                })

out = Path(__file__).with_name("judgments.jsonl")
out.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
print(f"wrote {len(rows)} judgments to {out}")
