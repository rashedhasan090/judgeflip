import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from judgeflip import core  # noqa: E402
from judgeflip.cli import main  # noqa: E402

EXAMPLE = os.path.join(ROOT, "examples", "judgments.jsonl")


def jl(rows):
    return "\n".join(json.dumps(r) for r in rows)


def row(pid, a, b, winner, swapped=False, judge="", ra=None, rb=None):
    r = {"id": pid, "model_a": a, "model_b": b, "winner": winner, "swapped": swapped}
    if judge:
        r["judge"] = judge
    if ra is not None:
        r["response_a"], r["response_b"] = ra, rb
    return r


def load(rows):
    return core.load_text(jl(rows), "jsonl").judgments


class TestLoading(unittest.TestCase):
    def test_aliases_and_winner_forms(self):
        text = jl([
            {"prompt_id": "1", "system_a": "x", "system_b": "y", "verdict": "A"},
            {"question_id": "2", "model_1": "x", "model_2": "y", "preference": "y"},
            {"qid": "3", "model_a": "x", "model_b": "y", "winner": "tie (bothbad)"},
            {"qid": "4", "model_a": "x", "model_b": "y", "winner": "[[B]]"},
        ])
        js = core.load_text(text, "jsonl").judgments
        self.assertEqual([j.winner for j in js], ["x", "y", None, "y"])

    def test_bad_rows_are_skipped(self):
        text = "not json\n" + jl([{"model_a": "x", "model_b": "x", "winner": "A"},
                                  {"model_a": "x", "model_b": "y", "winner": "maybe"},
                                  {"model_b": "y", "winner": "A"}])
        res = core.load_text(text, "jsonl")
        self.assertEqual(res.judgments, [])
        self.assertEqual(len(res.skipped), 4)

    def test_csv_input_and_order_flag(self):
        text = "id,model_a,model_b,winner,order\n1,x,y,A,AB\n1,x,y,B,BA\n"
        js = core.load_text(text, "csv").judgments
        self.assertEqual([j.first for j in js], ["x", "y"])
        self.assertEqual([j.winner for j in js], ["x", "y"])

    def test_detect_format(self):
        self.assertEqual(core.detect_format("a.csv", "id,x"), "csv")
        self.assertEqual(core.detect_format("a.txt", '{"a": 1}\n{"a": 2}'), "jsonl")
        self.assertEqual(core.detect_format("a.txt", '[{"a": 1}]'), "json")

    def test_json_array_wrapper(self):
        text = json.dumps({"judgments": [row("1", "x", "y", "A")]})
        self.assertEqual(len(core.load_text(text, "json").judgments), 1)


class TestStats(unittest.TestCase):
    def test_wilson_bounds(self):
        lo, hi = core.wilson(50, 100)
        self.assertAlmostEqual(lo, 0.4038, places=3)
        self.assertAlmostEqual(hi, 0.5962, places=3)
        self.assertEqual(core.wilson(0, 0), (0.0, 1.0))

    def test_binomial_p(self):
        self.assertAlmostEqual(core.binom_two_sided_p(5, 10), 1.0)
        self.assertLess(core.binom_two_sided_p(10, 10), 0.002)


class TestPosition(unittest.TestCase):
    def test_flip_and_inconsistency(self):
        js = load([
            row("1", "x", "y", "A"), row("1", "x", "y", "B", swapped=True),  # first wins both: hard flip
            row("2", "x", "y", "A"), row("2", "x", "y", "A", swapped=True),  # consistent x
            row("3", "x", "y", "A"), row("3", "x", "y", "tie", swapped=True),  # soft inconsistency
        ])
        pos = core.position_bias(js)
        self.assertEqual(pos["swap_pairs"], 3)
        self.assertEqual(pos["inconsistency"]["k"], 2)
        self.assertEqual(pos["hard_flip"]["k"], 1)
        self.assertEqual(pos["flips_favouring_first"], 1)

    def test_first_position_rate(self):
        js = load([row(str(i), "x", "y", "A") for i in range(8)] +
                  [row(str(i), "x", "y", "B", swapped=True) for i in range(8)])
        pos = core.position_bias(js)
        self.assertEqual(pos["first_position_win"]["rate"], 1.0)
        self.assertGreater(pos["first_position_win"]["ci95"][0], 0.5)

    def test_pairs_separated_by_judge(self):
        js = load([row("1", "x", "y", "A", judge="j1"), row("1", "x", "y", "A", swapped=True, judge="j2")])
        self.assertEqual(core.position_bias(js)["swap_pairs"], 0)


class TestLength(unittest.TestCase):
    def test_longer_wins(self):
        js = load([row(str(i), "x", "y", "A", ra="word " * 50, rb="word " * 10) for i in range(10)])
        ln = core.length_bias(js)
        self.assertEqual(ln["rate"], 1.0)
        self.assertEqual(ln["n"], 10)

    def test_ignores_ties_equal_and_missing(self):
        js = load([row("1", "x", "y", "tie", ra="a b", rb="a"),
                   row("2", "x", "y", "A", ra="a b", rb="c d"),
                   row("3", "x", "y", "A")])
        ln = core.length_bias(js)
        self.assertEqual(ln["n"], 0)
        self.assertEqual(ln["judgments_without_text"], 1)


class TestSelfPreference(unittest.TestCase):
    def test_family(self):
        self.assertEqual(core.family("gpt-4o-mini"), "openai")
        self.assertEqual(core.family("anthropic/claude-3-opus"), "anthropic")
        self.assertEqual(core.family("meta-llama/Llama-3-70b"), "meta")
        self.assertEqual(core.family("o3-mini"), "openai")
        self.assertEqual(core.family("foobar-7b"), "foobar")

    def test_self_delta(self):
        rows = [row(str(i), "gpt-4o-mini", "llama-3", "A", judge="gpt-4o") for i in range(10)]
        rows += [row(str(i), "gpt-4o-mini", "llama-3", "B", judge="claude-3") for i in range(10)]
        sp = core.self_preference(load(rows))
        d = sp["models"]["gpt-4o-mini"]
        self.assertEqual(d["self_judged"]["rate"], 1.0)
        self.assertEqual(d["other_judged"]["rate"], 0.0)
        self.assertEqual(d["delta"], 1.0)


class TestRobustness(unittest.TestCase):
    def test_consistent_view_turns_flips_into_ties(self):
        js = load([row("1", "x", "y", "A"), row("1", "x", "y", "B", swapped=True),
                   row("2", "x", "y", "A"), row("2", "x", "y", "A", swapped=True),
                   row("3", "x", "y", "B")])
        cons = core.consistent_view(js)
        self.assertEqual([j.winner for j in cons if j.pid == "1"], [None, None])
        self.assertEqual(len(cons), 5)
        self.assertEqual(len(core.consistent_view(js, paired_only=True)), 4)

    def test_bradley_terry_orders(self):
        rows = [row(str(i), "x", "y", "A") for i in range(8)] + [row(str(i), "x", "y", "B") for i in range(2)]
        rows += [row(str(i), "y", "z", "A") for i in range(8)] + [row(str(i), "y", "z", "B") for i in range(2)]
        bt = core.bradley_terry(load(rows))
        self.assertGreater(bt["x"], bt["y"])
        self.assertGreater(bt["y"], bt["z"])
        self.assertAlmostEqual(sum(bt.values()), 0.0, places=4)

    def test_claim_flip(self):
        # ours always shown first in the original run and the judge always picks slot one,
        # plus ties when baseline is shown first
        rows = []
        for i in range(20):
            rows.append(row(str(i), "ours", "baseline", "A"))
            rows.append(row(str(i), "ours", "baseline", "tie", swapped=True))
        rep = core.robustness(load(rows), claim="ours>baseline")
        c = rep["claim"]
        self.assertTrue(c["views"]["original_order"]["holds"])
        self.assertTrue(c["views"]["original_order"]["significant"])
        self.assertFalse(c["views"]["consistent"]["holds"])
        self.assertTrue(c["flips"])

    def test_claim_parse_and_missing(self):
        self.assertEqual(core.parse_claim(" a > b "), ("a", "b"))
        with self.assertRaises(ValueError):
            core.parse_claim("a<b")
        rep = core.robustness(load([row("1", "x", "y", "A")]), claim="ours>y")
        self.assertEqual(rep["claim"]["missing_models"], ["ours"])
        self.assertFalse(rep["claim"]["flips"])

    def test_gates(self):
        rows = []
        for i in range(20):
            rows.append(row(str(i), "ours", "baseline", "A"))
            rows.append(row(str(i), "ours", "baseline", "tie", swapped=True))
        rep = core.audit(load(rows), claim="ours>baseline")
        tripped = core.evaluate_gates(rep, "inconsistency>0.5,claim-flip,flip-rate>0.5")
        self.assertEqual(len(tripped), 2)
        self.assertTrue(tripped[0].startswith("inconsistency>0.5"))
        with self.assertRaises(ValueError):
            core.evaluate_gates(rep, "bogus>1")


class TestCLI(unittest.TestCase):
    def run_cli(self, *args):
        buf = io.StringIO()
        with redirect_stdout(buf):
            code = main(list(args))
        return code, buf.getvalue()

    def test_example_text_and_fail_on(self):
        code, out = self.run_cli(EXAMPLE, "--claim", "ours>baseline", "--fail-on", "claim-flip")
        self.assertEqual(code, 1)
        self.assertIn("claim verdict: FLIPS", out)
        self.assertIn("FAIL: claim-flip", out)

    def test_example_json_and_md(self):
        code, out = self.run_cli(EXAMPLE, "--format", "json")
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["meta"]["loaded"], 480)
        self.assertGreater(data["position"]["first_position_win"]["rate"], 0.6)
        code, out = self.run_cli(EXAMPLE, "--format", "md", "--claim", "ours>baseline")
        self.assertIn("| model |", out)

    def test_judge_filter_and_output_file(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "r.json")
            code, _ = self.run_cli(EXAMPLE, "--judge", "claude-3-5-sonnet", "--format", "json", "-o", path)
            self.assertEqual(code, 0)
            with open(path) as fh:
                data = json.load(fh)
            self.assertEqual(data["self_preference"]["judges"], ["claude-3-5-sonnet"])

    def test_empty_input_exit_2(self):
        with tempfile.NamedTemporaryFile("w", suffix=".jsonl", delete=False) as fh:
            fh.write("\n")
        try:
            self.assertEqual(main([fh.name]), 2)
        finally:
            os.unlink(fh.name)

    def test_module_entrypoint(self):
        p = subprocess.run([sys.executable, "-m", "judgeflip", "--version"], cwd=ROOT,
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0)
        self.assertIn("judgeflip", p.stdout)


if __name__ == "__main__":
    unittest.main()
