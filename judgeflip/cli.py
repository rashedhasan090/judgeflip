"""Command line interface for judgeflip."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from . import __version__
from .core import audit, evaluate_gates, load_path


def _pct(v) -> str:
    return "n/a" if v is None else f"{v:.1%}"


def _ci(b) -> str:
    return f"[{b['ci95'][0]:.3f}, {b['ci95'][1]:.3f}]"


def _rate_line(label: str, b: dict) -> str:
    if not b["n"]:
        return f"{label}: n/a (no data)"
    p = b.get("p_vs_half")
    ptxt = "" if p is None else (", p<0.001 vs 50%" if p < 0.001 else f", p={p:.3g} vs 50%")
    k = b["k"]
    ktxt = f"{k:g}" if isinstance(k, float) else str(k)
    return f"{label}: {_pct(b['rate'])} ({ktxt}/{b['n']}) 95% CI {_ci(b)}{ptxt}"


def render_text(r: dict, meta: dict) -> str:
    out: List[str] = []
    out.append(f"judgeflip {__version__}  file={meta['file']}  judgments={meta['loaded']}  skipped={meta['skipped']}")
    out.append("")
    pos = r["position"]
    out.append("== Position bias ==")
    out.append(_rate_line("first-shown wins", pos["first_position_win"]))
    out.append(f"swap pairs (same prompt, both orders): {pos['swap_pairs']}")
    if pos["swap_pairs"]:
        out.append(_rate_line("swap-inconsistent", pos["inconsistency"]))
        out.append(_rate_line("hard flips (winner reverses)", pos["hard_flip"]))
        out.append(f"hard flips favouring first slot: {pos['flips_favouring_first']}, second slot: {pos['flips_favouring_second']}")
        for e in pos["examples"][:3]:
            out.append(f"  e.g. id={e['id']} {e['order1']['first']} first -> {e['order1']['winner']}; "
                       f"{e['order2']['first']} first -> {e['order2']['winner']}")
    out.append("")
    ln = r["length"]
    out.append(f"== Length bias ({ln['unit']}, length ratio >= {ln['min_ratio']}) ==")
    out.append(_rate_line("longer response wins", ln))
    if ln["median_length_ratio"]:
        out.append(f"median longer/shorter ratio: {ln['median_length_ratio']}")
    if ln["judgments_without_text"]:
        out.append(f"decisive judgments without response text: {ln['judgments_without_text']}")
    out.append("")
    sp = r["self_preference"]
    out.append("== Self-preference ==")
    out.append("judges: " + (", ".join(f"{j} ({f})" for j, f in sp["judge_families"].items()) or "none recorded"))
    if not sp["models"]:
        out.append("no judgments where the judge shares a family with exactly one contestant")
    for m, d in sp["models"].items():
        out.append(_rate_line(f"{m} under same-family judge", d["self_judged"]))
        if d["other_judged"]:
            out.append(_rate_line(f"{m} under other judges", d["other_judged"]))
            out.append(f"  self-preference delta: {d['delta']:+.1%}")
    out.append("")
    rb = r["robustness"]
    out.append("== Verdict robustness ==")
    out.append("views: all = every judgment; original_order = logged A-first only; "
               "consistent = swap-inconsistent pairs as ties")
    views = rb["views"]
    hdr = f"{'model':<20}" + "".join(f"{('BT ' + v)[:18]:>19}{'WR':>7}" for v in views)
    out.append(hdr)
    lookup = {v: {x["model"]: x for x in rb["rankings"][v]} for v in views}
    for x in rb["rankings"]["all"]:
        line = f"{x['model']:<20}"
        for v in views:
            y = lookup[v].get(x["model"], {})
            line += f"{y.get('bt', 0):>19.1f}{_pct(y.get('win_rate')):>7}"
        out.append(line)
    for v in views:
        out.append(f"ranking ({v}): {' > '.join(rb['order'][v])}")
    out.append(f"top model flips across views: {'YES' if rb['top_flip'] else 'no'}")
    c = rb.get("claim")
    if c:
        if c["missing_models"]:
            out.append(f"claim {c['claim']}: model(s) not found: {', '.join(c['missing_models'])}")
        else:
            out.append(f"claim {c['claim']}:")
            for v, cv in c["views"].items():
                h = cv["head_to_head"]
                out.append(f"  {v:<15} BT gap {cv['bt_gap']:+7.1f}  "
                           + _rate_line("head-to-head", h)
                           + ("  significant" if cv["significant"] else ""))
            verdict = "FLIPS" if c["flips"] else ("LOSES SIGNIFICANCE" if c["loses_significance"] else
                                                   ("holds" if c["holds_consistent"] else "does not hold"))
            out.append(f"  claim verdict: {verdict}")
    out.append("")
    out.append("== Flags ==")
    if not r["flags"]:
        out.append("none")
    for f in r["flags"]:
        out.append(f"[{f['bias']}] {f['detail']}")
    return "\n".join(out)


def render_md(r: dict, meta: dict) -> str:
    out: List[str] = [f"# judgeflip report", "", f"`{meta['file']}`: {meta['loaded']} judgments, {meta['skipped']} skipped", ""]
    pos, ln, sp, rb = r["position"], r["length"], r["self_preference"], r["robustness"]
    out += ["## Bias summary", "", "| check | rate | n | 95% CI |", "|---|---|---|---|"]

    def row(name, b):
        out.append(f"| {name} | {_pct(b['rate'])} | {b['n']} | {_ci(b) if b['n'] else 'n/a'} |")

    row("first-shown wins", pos["first_position_win"])
    row("swap-inconsistent pairs", pos["inconsistency"])
    row("hard flips", pos["hard_flip"])
    row("longer response wins", ln)
    for m, d in sp["models"].items():
        row(f"{m} (same-family judge)", d["self_judged"])
        if d["other_judged"]:
            row(f"{m} (other judges)", d["other_judged"])
    views = rb["views"]
    out += ["", "## Rankings", "", "| model | " + " | ".join(f"BT {v} | WR {v}" for v in views) + " |",
            "|---|" + "---|---|" * len(views)]
    lookup = {v: {x["model"]: x for x in rb["rankings"][v]} for v in views}
    for x in rb["rankings"]["all"]:
        cells = []
        for v in views:
            y = lookup[v].get(x["model"], {})
            cells += [f"{y.get('bt', 0):.1f}", _pct(y.get("win_rate"))]
        out.append(f"| {x['model']} | " + " | ".join(cells) + " |")
    out += ["", f"Top model flips across views: **{'yes' if rb['top_flip'] else 'no'}**"]
    c = rb.get("claim")
    if c and not c["missing_models"]:
        gaps = ", ".join(f"{v} {cv['bt_gap']:+.1f}" for v, cv in c["views"].items())
        out.append(f"Claim `{c['claim']}` BT gap: {gaps}. Flips: **{'yes' if c['flips'] else 'no'}**, "
                   f"loses significance: **{'yes' if c['loses_significance'] else 'no'}**")
    out += ["", "## Flags", ""]
    out += [f"- **{f['bias']}**: {f['detail']}" for f in r["flags"]] or ["- none"]
    return "\n".join(out)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="judgeflip",
        description="Audit LLM-as-judge pairwise logs for position, length and self-preference "
                    "bias, and check whether the reported winner survives swap-consistency.")
    p.add_argument("path", help="JSONL, JSON or CSV file of pairwise judgments")
    p.add_argument("--format", choices=["text", "json", "md"], default="text", help="report format")
    p.add_argument("--input-format", choices=["jsonl", "json", "csv"], default=None, help="override input detection")
    p.add_argument("--claim", help="claim to stress test, e.g. 'ours>baseline'")
    p.add_argument("--judge", help="only audit judgments from this judge")
    p.add_argument("--length-unit", choices=["words", "chars"], default="words")
    p.add_argument("--paired-only", action="store_true",
                   help="consistent view keeps only prompts judged in both orders")
    p.add_argument("--fail-on", help="comma list: flip-rate>X, inconsistency>X, first-win>X, position>X, "
                                     "length>X, self>X, claim-flip, claim-weak, top-flip, order-change, any")
    p.add_argument("-o", "--output", help="write report to file instead of stdout")
    p.add_argument("--version", action="version", version=f"judgeflip {__version__}")
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        loaded = load_path(args.path, args.input_format)
    except (OSError, ValueError) as exc:
        print(f"judgeflip: cannot read {args.path}: {exc}", file=sys.stderr)
        return 2
    js = loaded.judgments
    if args.judge:
        js = [j for j in js if j.judge == args.judge]
    if not js:
        print("judgeflip: no usable judgments found", file=sys.stderr)
        for s in loaded.skipped[:5]:
            print(f"  skipped {s}", file=sys.stderr)
        return 2
    try:
        report = audit(js, claim=args.claim, length_unit=args.length_unit, paired_only=args.paired_only)
        tripped = evaluate_gates(report, args.fail_on)
    except ValueError as exc:
        print(f"judgeflip: {exc}", file=sys.stderr)
        return 2
    meta = {"file": args.path, "loaded": len(js), "skipped": len(loaded.skipped)}
    if args.format == "json":
        text = json.dumps({"meta": {**meta, "skipped_reasons": loaded.skipped[:50]}, **report,
                           "gates_tripped": tripped}, indent=2)
    elif args.format == "md":
        text = render_md(report, meta)
    else:
        text = render_text(report, meta)
    if tripped and args.format != "json":
        text += "\n\nFAIL: " + "; ".join(tripped)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as fh:
            fh.write(text + "\n")
    else:
        print(text)
    return 1 if tripped else 0


if __name__ == "__main__":
    sys.exit(main())
