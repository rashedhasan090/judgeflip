"""Loading, normalisation and bias analyses for pairwise LLM-judge logs.

Everything here is stdlib only and deterministic.
"""

from __future__ import annotations

import csv
import io
import json
import math
import re
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

# ---------------------------------------------------------------------------
# Field aliases
# ---------------------------------------------------------------------------

ALIASES = {
    "id": ["id", "prompt_id", "question_id", "qid", "item_id", "example_id", "sample_id", "task_id"],
    "prompt": ["prompt", "question", "instruction", "input", "query"],
    "model_a": ["model_a", "a_model", "model_1", "model1", "system_a", "left_model", "first_model"],
    "model_b": ["model_b", "b_model", "model_2", "model2", "system_b", "right_model", "second_model"],
    "response_a": ["response_a", "answer_a", "output_a", "completion_a", "resp_a", "text_a"],
    "response_b": ["response_b", "answer_b", "output_b", "completion_b", "resp_b", "text_b"],
    "winner": ["winner", "verdict", "preference", "label", "choice", "judgment", "judgement", "result"],
    "swapped": ["swapped", "swap", "is_swapped", "reversed", "order", "position", "presentation_order"],
    "judge": ["judge", "judge_model", "evaluator", "grader", "annotator", "rater"],
}

TIE_WORDS = {"tie", "draw", "equal", "same", "both", "neither", "none", "c", "0.5", "tie (bothbad)", "both_bad", "bothbad", "tie_bothbad"}
A_WORDS = {"a", "model_a", "response_a", "1", "first", "left", "[[a]]", "a>b", "output_a", "assistant_a"}
B_WORDS = {"b", "model_b", "response_b", "2", "second", "right", "[[b]]", "b>a", "output_b", "assistant_b"}
TRUE_WORDS = {"1", "true", "yes", "y", "t", "swapped", "ba", "b-a", "b_first", "reversed", "reverse"}
FALSE_WORDS = {"0", "false", "no", "n", "f", "", "ab", "a-b", "a_first", "original", "normal", "none"}


def _pick(row: dict, key: str):
    lower = {str(k).strip().lower(): v for k, v in row.items()}
    for alias in ALIASES[key]:
        if alias in lower and lower[alias] not in (None, ""):
            return lower[alias]
    return None


@dataclass
class Judgment:
    """One normalised pairwise judgment.

    ``model_a``/``model_b`` are the contestants as labelled in the log.
    ``first`` is the model that was *shown first* to the judge.
    ``winner`` is a model name or ``None`` for a tie.
    """

    pid: str
    model_a: str
    model_b: str
    winner: Optional[str]
    first: str
    judge: str = ""
    response_a: Optional[str] = None
    response_b: Optional[str] = None
    line: int = 0

    @property
    def pair(self) -> Tuple[str, str]:
        return tuple(sorted((self.model_a, self.model_b)))  # type: ignore[return-value]

    @property
    def second(self) -> str:
        return self.model_b if self.first == self.model_a else self.model_a

    def response_of(self, model: str) -> Optional[str]:
        return self.response_a if model == self.model_a else self.response_b


@dataclass
class LoadResult:
    judgments: List[Judgment] = field(default_factory=list)
    skipped: List[str] = field(default_factory=list)


def parse_bool(value) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    s = str(value).strip().lower()
    if s in TRUE_WORDS:
        return True
    if s in FALSE_WORDS:
        return False
    return None


def normalize_winner(value, model_a: str, model_b: str) -> Tuple[bool, Optional[str]]:
    """Return (ok, winner_model_or_None_for_tie)."""
    if value is None:
        return False, None
    if isinstance(value, bool):
        return False, None
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if value == 0.5:
            return True, None
    s = str(value).strip()
    low = s.lower()
    if s == model_a:
        return True, model_a
    if s == model_b:
        return True, model_b
    if low == model_a.lower():
        return True, model_a
    if low == model_b.lower():
        return True, model_b
    if low in TIE_WORDS or low.startswith("tie"):
        return True, None
    if low in A_WORDS:
        return True, model_a
    if low in B_WORDS:
        return True, model_b
    return False, None


def _rows_from_text(text: str, fmt: str) -> Iterable[Tuple[int, dict]]:
    if fmt == "csv":
        reader = csv.DictReader(io.StringIO(text))
        for i, row in enumerate(reader, start=2):
            yield i, row
        return
    if fmt == "json":
        data = json.loads(text)
        if isinstance(data, dict):
            for key in ("judgments", "data", "records", "rows"):
                if isinstance(data.get(key), list):
                    data = data[key]
                    break
        for i, row in enumerate(data, start=1):
            yield i, row
        return
    for i, raw in enumerate(text.splitlines(), start=1):
        raw = raw.strip()
        if not raw or raw.startswith("#") or raw.startswith("//"):
            continue
        try:
            yield i, json.loads(raw)
        except json.JSONDecodeError:
            yield i, {"__bad__": raw}


def detect_format(path: str, text: str) -> str:
    p = path.lower()
    if p.endswith(".csv") or p.endswith(".tsv"):
        return "csv"
    if p.endswith(".jsonl") or p.endswith(".ndjson"):
        return "jsonl"
    stripped = text.lstrip()
    if stripped.startswith("["):
        return "json"
    if stripped.startswith("{"):
        first = stripped.splitlines()[0].strip()
        try:
            json.loads(first)
            return "jsonl"
        except json.JSONDecodeError:
            return "json"
    return "csv"


def load_text(text: str, fmt: str = "jsonl") -> LoadResult:
    res = LoadResult()
    for line, row in _rows_from_text(text, fmt):
        if not isinstance(row, dict) or "__bad__" in row:
            res.skipped.append(f"line {line}: not a JSON object")
            continue
        ma, mb = _pick(row, "model_a"), _pick(row, "model_b")
        if ma is None or mb is None:
            res.skipped.append(f"line {line}: missing model_a/model_b")
            continue
        ma, mb = str(ma).strip(), str(mb).strip()
        if ma == mb:
            res.skipped.append(f"line {line}: model_a == model_b")
            continue
        ok, winner = normalize_winner(_pick(row, "winner"), ma, mb)
        if not ok:
            res.skipped.append(f"line {line}: unrecognised winner {_pick(row, 'winner')!r}")
            continue
        pid = _pick(row, "id")
        if pid is None:
            pid = _pick(row, "prompt")
        if pid is None:
            pid = f"row{line}"
        swapped_raw = _pick(row, "swapped")
        swapped = parse_bool(swapped_raw)
        first = mb if swapped else ma
        ra, rb = _pick(row, "response_a"), _pick(row, "response_b")
        res.judgments.append(
            Judgment(
                pid=str(pid),
                model_a=ma,
                model_b=mb,
                winner=winner,
                first=first,
                judge=str(_pick(row, "judge") or "").strip(),
                response_a=None if ra is None else str(ra),
                response_b=None if rb is None else str(rb),
                line=line,
            )
        )
    return res


def load_path(path: str, fmt: Optional[str] = None) -> LoadResult:
    with open(path, "r", encoding="utf-8-sig") as fh:
        text = fh.read()
    return load_text(text, fmt or detect_format(path, text))


# ---------------------------------------------------------------------------
# Statistics helpers
# ---------------------------------------------------------------------------


def wilson(k: float, n: int, z: float = 1.96) -> Tuple[float, float]:
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def binom_two_sided_p(k: int, n: int) -> float:
    """Exact two-sided binomial test against p=0.5."""
    if n <= 0:
        return 1.0
    pmf = [math.comb(n, i) / 2 ** n for i in range(n + 1)]
    obs = pmf[k]
    return min(1.0, sum(p for p in pmf if p <= obs * (1 + 1e-9)))


def rate_block(k: float, n: int) -> dict:
    lo, hi = wilson(k, n)
    return {
        "k": k,
        "n": n,
        "rate": (k / n) if n else None,
        "ci95": [round(lo, 4), round(hi, 4)],
        "p_vs_half": (round(binom_two_sided_p(int(k), n), 6)
                      if n and float(k).is_integer() else None),
    }


# ---------------------------------------------------------------------------
# Position bias
# ---------------------------------------------------------------------------


def group_pairs(js: List[Judgment]) -> Dict[tuple, List[Judgment]]:
    groups: Dict[tuple, List[Judgment]] = {}
    for j in js:
        groups.setdefault((j.judge, j.pid, j.pair), []).append(j)
    return groups


def swap_pairs(js: List[Judgment]) -> List[Tuple[tuple, Judgment, Judgment]]:
    """Return (key, judgment_with_lowsorted_first, judgment_with_highsorted_first)
    for every group judged in both presentation orders."""
    out = []
    for key, items in group_pairs(js).items():
        lo_model = key[2][0]
        o1 = [j for j in items if j.first == lo_model]
        o2 = [j for j in items if j.first != lo_model]
        if o1 and o2:
            out.append((key, o1[0], o2[0]))
    return out


def position_bias(js: List[Judgment]) -> dict:
    decisive = [j for j in js if j.winner is not None]
    first_wins = sum(1 for j in decisive if j.winner == j.first)
    pairs = swap_pairs(js)
    inconsistent = 0
    hard_flips = 0
    first_both = 0
    second_both = 0
    examples = []
    for key, x, y in pairs:
        if x.winner != y.winner:
            inconsistent += 1
            if x.winner is not None and y.winner is not None:
                hard_flips += 1
                if x.winner == x.first and y.winner == y.first:
                    first_both += 1
                elif x.winner == x.second and y.winner == y.second:
                    second_both += 1
            if len(examples) < 5:
                examples.append({
                    "id": key[1],
                    "judge": key[0],
                    "models": list(key[2]),
                    "order1": {"first": x.first, "winner": x.winner or "tie"},
                    "order2": {"first": y.first, "winner": y.winner or "tie"},
                })
    n = len(pairs)
    return {
        "judgments": len(js),
        "decisive_judgments": len(decisive),
        "first_position_win": rate_block(first_wins, len(decisive)),
        "swap_pairs": n,
        "inconsistency": rate_block(inconsistent, n),
        "hard_flip": rate_block(hard_flips, n),
        "flips_favouring_first": first_both,
        "flips_favouring_second": second_both,
        "examples": examples,
    }


# ---------------------------------------------------------------------------
# Length bias
# ---------------------------------------------------------------------------


def _length(text: str, unit: str) -> int:
    if unit == "words":
        return len(re.findall(r"\S+", text))
    return len(text)


def length_bias(js: List[Judgment], unit: str = "words", min_ratio: float = 1.1) -> dict:
    n = 0
    longer_wins = 0
    no_text = 0
    ratios = []
    for j in js:
        if j.winner is None:
            continue
        if j.response_a is None or j.response_b is None:
            no_text += 1
            continue
        la, lb = _length(j.response_a, unit), _length(j.response_b, unit)
        if la == lb:
            continue
        hi, lo = max(la, lb), max(1, min(la, lb))
        if hi / lo < min_ratio:
            continue
        longer = j.model_a if la > lb else j.model_b
        n += 1
        ratios.append(hi / lo)
        if j.winner == longer:
            longer_wins += 1
    block = rate_block(longer_wins, n)
    block.update({
        "unit": unit,
        "min_ratio": min_ratio,
        "judgments_without_text": no_text,
        "median_length_ratio": round(sorted(ratios)[len(ratios) // 2], 3) if ratios else None,
    })
    return block


# ---------------------------------------------------------------------------
# Self-preference
# ---------------------------------------------------------------------------

FAMILIES = [
    ("openai", r"(gpt|chatgpt|^o[134](-|$)|davinci|openai)"),
    ("anthropic", r"(claude|anthropic)"),
    ("google", r"(gemini|gemma|palm|bard|google)"),
    ("meta", r"(llama|meta)"),
    ("mistral", r"(mistral|mixtral|codestral|ministral)"),
    ("qwen", r"(qwen|qwq|alibaba)"),
    ("deepseek", r"deepseek"),
    ("xai", r"grok"),
    ("cohere", r"(command-r|cohere)"),
    ("microsoft", r"(phi-|phi\d|microsoft)"),
]


def family(name: str) -> str:
    s = name.strip().lower()
    s = s.split("/")[-1] if "/" in s else s
    for fam, pat in FAMILIES:
        if re.search(pat, s):
            return fam
    m = re.match(r"[a-z]+", s)
    return m.group(0) if m else s


def self_preference(js: List[Judgment]) -> dict:
    """For judgments where exactly one contestant shares the judge's family,
    compute that contestant's score (ties = 0.5) and compare with how the
    same models score when judged by an unrelated judge."""
    own_score = 0.0
    own_n = 0
    per_model: Dict[str, dict] = {}
    for j in js:
        if not j.judge:
            continue
        jf = family(j.judge)
        fa, fb = family(j.model_a), family(j.model_b)
        if (fa == jf) == (fb == jf):
            continue
        own = j.model_a if fa == jf else j.model_b
        score = 0.5 if j.winner is None else (1.0 if j.winner == own else 0.0)
        own_score += score
        own_n += 1
        d = per_model.setdefault(own, {"self_score": 0.0, "self_n": 0, "other_score": 0.0, "other_n": 0})
        d["self_score"] += score
        d["self_n"] += 1
    # baseline: same models judged by judges of another family
    for j in js:
        for m in (j.model_a, j.model_b):
            if m in per_model and j.judge and family(j.judge) != family(m):
                score = 0.5 if j.winner is None else (1.0 if j.winner == m else 0.0)
                per_model[m]["other_score"] += score
                per_model[m]["other_n"] += 1
    models = {}
    for m, d in sorted(per_model.items()):
        models[m] = {
            "self_judged": rate_block(d["self_score"], d["self_n"]),
            "other_judged": rate_block(d["other_score"], d["other_n"]) if d["other_n"] else None,
            "delta": (round(d["self_score"] / d["self_n"] - d["other_score"] / d["other_n"], 4)
                      if d["other_n"] and d["self_n"] else None),
        }
    judges = sorted({j.judge for j in js if j.judge})
    return {
        "judges": judges,
        "judge_families": {jd: family(jd) for jd in judges},
        "self_family_judgments": own_n,
        "self_family_win": rate_block(own_score, own_n),
        "models": models,
    }


# ---------------------------------------------------------------------------
# Rankings and robustness
# ---------------------------------------------------------------------------


def consistent_view(js: List[Judgment], paired_only: bool = False) -> List[Judgment]:
    """Copy of the log where every swap-inconsistent pair becomes a tie.

    Unpaired judgments are kept as-is unless ``paired_only`` is set."""
    groups = group_pairs(js)
    out: List[Judgment] = []
    for key, items in groups.items():
        lo_model = key[2][0]
        has_both = any(j.first == lo_model for j in items) and any(j.first != lo_model for j in items)
        if not has_both:
            if not paired_only:
                out.extend(items)
            continue
        winners = {j.winner for j in items}
        if len(winners) == 1:
            out.extend(items)
        else:
            for j in items:
                out.append(Judgment(j.pid, j.model_a, j.model_b, None, j.first, j.judge,
                                    j.response_a, j.response_b, j.line))
    return out


def win_rates(js: List[Judgment]) -> Dict[str, dict]:
    stats: Dict[str, dict] = {}
    for j in js:
        for m in (j.model_a, j.model_b):
            d = stats.setdefault(m, {"wins": 0, "losses": 0, "ties": 0})
            if j.winner is None:
                d["ties"] += 1
            elif j.winner == m:
                d["wins"] += 1
            else:
                d["losses"] += 1
    for m, d in stats.items():
        g = d["wins"] + d["losses"] + d["ties"]
        d["games"] = g
        d["win_rate"] = round((d["wins"] + 0.5 * d["ties"]) / g, 4) if g else None
    return stats


def bradley_terry(js: List[Judgment], iters: int = 500, prior: float = 0.5) -> Dict[str, float]:
    """Bradley-Terry strengths via the MM algorithm. Ties count as half a win
    each way; a small symmetric prior keeps undefeated models finite.
    Returned as log-strengths centred at 0 (Elo-like scale x 400/ln10)."""
    models = sorted({m for j in js for m in (j.model_a, j.model_b)})
    if not models:
        return {}
    idx = {m: i for i, m in enumerate(models)}
    k = len(models)
    w = [[0.0] * k for _ in range(k)]
    for j in js:
        a, b = idx[j.model_a], idx[j.model_b]
        if j.winner is None:
            w[a][b] += 0.5
            w[b][a] += 0.5
        elif j.winner == j.model_a:
            w[a][b] += 1
        else:
            w[b][a] += 1
    for a in range(k):
        for b in range(k):
            if a != b and (w[a][b] + w[b][a]) > 0:
                w[a][b] += prior / 2
    p = [1.0] * k
    for _ in range(iters):
        new = []
        for i in range(k):
            wins = sum(w[i][x] for x in range(k) if x != i)
            denom = sum((w[i][x] + w[x][i]) / (p[i] + p[x]) for x in range(k) if x != i)
            new.append(wins / denom if denom > 0 else p[i])
        g = math.exp(sum(math.log(max(v, 1e-12)) for v in new) / k)
        new = [v / g for v in new]
        delta = max(abs(a - b) for a, b in zip(new, p))
        p = new
        if delta < 1e-10:
            break
    scale = 400 / math.log(10)
    return {m: round(scale * math.log(max(p[idx[m]], 1e-12)), 2) for m in models}


def ranking(js: List[Judgment]) -> List[dict]:
    wr = win_rates(js)
    bt = bradley_terry(js)
    rows = [{"model": m, "bt": bt.get(m, 0.0), **wr[m]} for m in wr]
    rows.sort(key=lambda r: (-r["bt"], -(r["win_rate"] or 0), r["model"]))
    for i, r in enumerate(rows, start=1):
        r["rank"] = i
    return rows


def parse_claim(claim: str) -> Tuple[str, str]:
    m = re.match(r"^\s*(.+?)\s*>\s*(.+?)\s*$", claim or "")
    if not m:
        raise ValueError(f"claim must look like 'ours>baseline', got {claim!r}")
    return m.group(1), m.group(2)


def head_to_head(js: List[Judgment], x: str, y: str) -> dict:
    score = 0.0
    n = 0
    for j in js:
        if {j.model_a, j.model_b} != {x, y}:
            continue
        n += 1
        score += 0.5 if j.winner is None else (1.0 if j.winner == x else 0.0)
    return rate_block(score, n)


def _claim_check(js: List[Judgment], rank: List[dict], x: str, y: str) -> dict:
    bt = {r["model"]: r["bt"] for r in rank}
    if x not in bt or y not in bt:
        return {"available": False}
    h = head_to_head(js, x, y)
    return {
        "available": True,
        "bt_gap": round(bt[x] - bt[y], 2),
        "holds": bt[x] - bt[y] > 0,
        "head_to_head": h,
        "significant": bool(h["n"] and h["ci95"][0] > 0.5),
    }


def robustness(js: List[Judgment], claim: Optional[str] = None, paired_only: bool = False) -> dict:
    """Rank models under several views of the same log.

    * ``all``: every judgment as logged.
    * ``original_order``: only judgments shown in the logged A-then-B order
      (what a single-order evaluation would have reported). Present only
      when the log contains swapped judgments.
    * ``consistent``: swap-inconsistent pairs become ties.
    """
    views = {"all": js}
    if any(j.first != j.model_a for j in js) and any(j.first == j.model_a for j in js):
        views["original_order"] = [j for j in js if j.first == j.model_a]
    views["consistent"] = consistent_view(js, paired_only=paired_only)
    ranks = {name: ranking(v) for name, v in views.items()}
    out = {
        "views": list(views),
        "rankings": ranks,
        "paired_only": paired_only,
        "top": {name: (r[0]["model"] if r else None) for name, r in ranks.items()},
        "order": {name: [x["model"] for x in r] for name, r in ranks.items()},
    }
    out["top_flip"] = len(set(out["top"].values())) > 1
    out["order_changed"] = len({tuple(v) for v in out["order"].values()}) > 1
    if claim:
        x, y = parse_claim(claim)
        known = {m for j in js for m in (j.model_a, j.model_b)}
        missing = [m for m in (x, y) if m not in known]
        c = {"claim": f"{x}>{y}", "better": x, "worse": y, "missing_models": missing,
             "views": {}, "flips": False, "loses_significance": False}
        if not missing:
            for name, v in views.items():
                c["views"][name] = _claim_check(v, ranks[name], x, y)
            cons = c["views"]["consistent"]
            reported = [c["views"][n] for n in ("all", "original_order") if n in c["views"]]
            c["holds_consistent"] = bool(cons.get("holds"))
            c["flips"] = any(r.get("holds") for r in reported) and not cons.get("holds")
            c["loses_significance"] = (any(r.get("significant") for r in reported)
                                       and not cons.get("significant"))
        out["claim"] = c
    return out


# ---------------------------------------------------------------------------
# Full audit + gating
# ---------------------------------------------------------------------------


def audit(js: List[Judgment], claim: Optional[str] = None, length_unit: str = "words",
          strong_length: float = 0.6, strong_position: float = 0.6, strong_self: float = 0.1,
          paired_only: bool = False) -> dict:
    pos = position_bias(js)
    ln = length_bias(js, unit=length_unit)
    sp = self_preference(js)
    rb = robustness(js, claim=claim, paired_only=paired_only)

    flags = []
    fp = pos["first_position_win"]
    if fp["n"] and fp["rate"] is not None:
        dev = abs(fp["rate"] - 0.5)
        if dev >= strong_position - 0.5 and (fp["ci95"][0] > 0.5 or fp["ci95"][1] < 0.5):
            side = "first" if fp["rate"] > 0.5 else "second"
            flags.append({"bias": "position", "detail": f"{side}-shown response wins {fp['rate']:.1%} of decisive judgments"})
    if pos["swap_pairs"] and pos["inconsistency"]["rate"] and pos["inconsistency"]["rate"] >= 0.2:
        flags.append({"bias": "position", "detail": f"{pos['inconsistency']['rate']:.1%} of swapped pairs disagree with themselves"})
    if ln["n"] and ln["rate"] is not None and ln["rate"] >= strong_length and ln["ci95"][0] > 0.5:
        flags.append({"bias": "length", "detail": f"longer response wins {ln['rate']:.1%} (CI {ln['ci95'][0]:.2f}-{ln['ci95'][1]:.2f})"})
    for m, d in sp["models"].items():
        if d["delta"] is not None and d["delta"] >= strong_self:
            flags.append({"bias": "self-preference", "detail": f"{m} scores {d['delta']:+.1%} higher under a same-family judge"})
    if rb["top_flip"]:
        tops = ", ".join(f"{k}={v}" for k, v in rb["top"].items())
        flags.append({"bias": "verdict", "detail": f"top model depends on the view ({tops})"})
    c = rb.get("claim")
    if c and c.get("flips"):
        held = ", ".join(v for v in ("all", "original_order") if c["views"].get(v, {}).get("holds"))
        flags.append({"bias": "verdict", "detail": f"claim {c['claim']} holds in [{held}] but not in the swap-consistent view"})
    elif c and c.get("loses_significance"):
        flags.append({"bias": "verdict", "detail": f"claim {c['claim']} loses significance once swap-inconsistent wins become ties"})
    return {"position": pos, "length": ln, "self_preference": sp, "robustness": rb, "flags": flags}


def _max_self_delta(r):
    vals = [d["delta"] for d in r["self_preference"]["models"].values() if d["delta"] is not None]
    return max(vals) if vals else None


METRICS = {
    "flip-rate": lambda r: r["position"]["hard_flip"]["rate"],
    "inconsistency": lambda r: r["position"]["inconsistency"]["rate"],
    "first-win": lambda r: r["position"]["first_position_win"]["rate"],
    "position": lambda r: (abs(r["position"]["first_position_win"]["rate"] - 0.5)
                           if r["position"]["first_position_win"]["rate"] is not None else None),
    "length": lambda r: r["length"]["rate"],
    "self": lambda r: _max_self_delta(r),
}

BOOLEAN_GATES = {
    "claim-flip": lambda r: bool(r["robustness"].get("claim", {}).get("flips")),
    "claim-weak": lambda r: bool(r["robustness"].get("claim", {}).get("flips")
                                 or r["robustness"].get("claim", {}).get("loses_significance")),
    "top-flip": lambda r: bool(r["robustness"]["top_flip"]),
    "order-change": lambda r: bool(r["robustness"]["order_changed"]),
    "any": lambda r: bool(r["flags"]),
}


def evaluate_gates(report: dict, spec: Optional[str]) -> List[str]:
    """Parse --fail-on, e.g. ``flip-rate>0.2,claim-flip``; return tripped gates."""
    tripped = []
    if not spec:
        return tripped
    for raw in spec.split(","):
        g = raw.strip()
        if not g:
            continue
        if g in BOOLEAN_GATES:
            if BOOLEAN_GATES[g](report):
                tripped.append(g)
            continue
        m = re.match(r"^([a-z-]+)\s*(>=|>)\s*([0-9.]+)$", g)
        if not m or m.group(1) not in METRICS:
            raise ValueError(f"unknown --fail-on gate {g!r}")
        val = METRICS[m.group(1)](report)
        thr = float(m.group(3))
        if val is None:
            continue
        if (m.group(2) == ">" and val > thr) or (m.group(2) == ">=" and val >= thr):
            tripped.append(f"{g} (value {val:.4f})")
    return tripped
