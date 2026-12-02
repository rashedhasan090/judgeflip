# judgeflip

Audit LLM-as-judge pairwise evaluation logs for the judge biases that can flip a reported result.

`judgeflip` reads the judgments you already logged (JSONL, JSON or CSV), measures position bias,
length bias and self-preference with confidence intervals, and then re-ranks your models under
several views of the same log to tell you whether the headline claim ("ours beats baseline")
survives once swap-inconsistent verdicts are neutralised. It is offline, stdlib-only Python, and
has a `--fail-on` gate so a biased eval can fail CI.

## Why this is different

Existing tooling sits on either side of this problem:

* Judge frameworks (MT-Bench / FastChat `llm_judge`, AlpacaEval, Arena-Hard, OpenAI evals,
  promptfoo, DeepEval, Ragas) *produce* judgments, and some run a swap or apply length control
  inside their own pipeline. They do not audit an arbitrary log you already have.
* Leaderboard code (Chatbot Arena Elo / Bradley-Terry notebooks) *ranks* models from judgments,
  but assumes the judgments are trustworthy.
* Bias papers (position bias, verbosity bias, self-enhancement) describe the effects but ship
  experiment scripts, not a reusable checker.

`judgeflip` is the missing post-hoc audit step: it takes any pairwise log with flexible field
names, quantifies each bias with Wilson intervals and exact binomial tests, and answers the
question reviewers actually care about. Does the ranking, or a specific named claim, still hold
in the swap-consistent view? It also reports the *original order only* view, which is what a
single-order evaluation would have published, so you can see how much of a win came from the
slot your model happened to be shown in.

## Install

```bash
pip install git+https://github.com/rashedhasan090/judgeflip
```

No dependencies. Python 3.8+. You can also run it from a checkout with `python -m judgeflip`.

## Usage

```bash
judgeflip judgments.jsonl                                   # text report
judgeflip judgments.jsonl --claim "ours>baseline"           # stress test a claim
judgeflip judgments.csv --format md -o report.md            # markdown report
judgeflip judgments.jsonl --format json                     # machine readable
judgeflip judgments.jsonl --judge gpt-4o                    # one judge only
judgeflip judgments.jsonl --claim "ours>baseline" \
    --fail-on "flip-rate>0.1,inconsistency>0.3,claim-flip"  # exit 1 in CI
```

### Input fields

One judgment per row. Field names are matched case-insensitively against these aliases:

| meaning | accepted names |
|---|---|
| prompt id | `id`, `prompt_id`, `question_id`, `qid`, `item_id`, `example_id`, `sample_id`, `task_id` (falls back to `prompt`/`question`) |
| contestants | `model_a`/`model_b`, `system_a`/`system_b`, `model_1`/`model_2`, `left_model`/`right_model` |
| responses (optional, for length bias) | `response_a`/`response_b`, `answer_*`, `output_*`, `completion_*` |
| verdict | `winner`, `verdict`, `preference`, `label`, `choice`, `judgment`. Values `A`, `B`, `tie`, `[[A]]`, `model_a`, `1`/`2`, `tie (bothbad)`, or a model name |
| presentation order (optional) | `swapped`, `swap`, `is_swapped`, `reversed`, `order`. Truthy, `BA` or `reversed` means model_b was shown first |
| judge (optional) | `judge`, `judge_model`, `evaluator`, `grader`, `annotator` |

`model_a`/`model_b` are the logged identities. The order flag says which one the judge saw first,
so a swapped re-run can keep the same `model_a`/`model_b` labels.

### What it computes

1. **Position bias.** First-shown win rate over decisive judgments (Wilson 95% CI, exact binomial
   p vs 50%). For every (judge, prompt, model pair) judged in both orders it reports the
   swap-inconsistency rate (any disagreement, including win vs tie) and the hard flip rate (the
   winner reverses), and how many hard flips favoured the first or second slot.
2. **Length bias.** How often the longer response wins among decisive judgments where the length
   ratio is at least 1.1 (words by default, `--length-unit chars`).
3. **Self-preference.** Judge and contestant names are mapped to families (gpt/o-series to openai,
   claude to anthropic, gemini/gemma to google, llama to meta, mistral, qwen, deepseek, grok, ...).
   When exactly one contestant shares the judge's family, its score (ties count half) is compared
   with the same model's score under judges of another family.
4. **Verdict robustness.** Win rate and Bradley-Terry strength (MM algorithm, Elo-like scale) under
   three views: `all` judgments, `original_order` (only judgments shown in logged A-then-B order,
   present when the log has swaps), and `consistent` (swap-inconsistent pairs turned into ties;
   `--paired-only` also drops prompts never swapped). It reports whether the top model or order
   changes, and for `--claim X>Y` the BT gap, head-to-head rate and CI per view. A claim **flips**
   when it holds in `all` or `original_order` but not in `consistent`, and **loses significance**
   when its head-to-head CI clears 50% in a reported view but not in the consistent one.

### `--fail-on` gates

Comma separated. Thresholds: `flip-rate>X`, `inconsistency>X`, `first-win>X`, `position>X`
(absolute distance of first-win rate from 0.5), `length>X`, `self>X` (largest self-preference
delta); `>=` also works. Booleans: `claim-flip`, `claim-weak` (flip or lost significance),
`top-flip`, `order-change`, `any` (any flag raised). Exit codes: 0 clean, 1 gate tripped, 2 bad
input.

## Demo

`examples/judgments.jsonl` is a synthetic arena of 480 judgments (40 prompts, 3 contestants, 2
judges, every prompt judged in both orders), generated by `examples/make_example.py`. In it the
`ours` model has slightly *lower* latent quality than `baseline`, was always logged as `model_a`,
and the `gpt-4o` judge favours whichever answer it sees first and anything from its own family.

```bash
judgeflip examples/judgments.jsonl --claim "ours>baseline" --fail-on "inconsistency>0.3,claim-flip"
```

Actual output (exit code 1):

```text
judgeflip 0.1.0  file=examples/judgments.jsonl  judgments=480  skipped=0

== Position bias ==
first-shown wins: 74.2% (219/295) 95% CI [0.690, 0.789], p<0.001 vs 50%
swap pairs (same prompt, both orders): 240
swap-inconsistent: 61.7% (148/240) 95% CI [0.554, 0.676], p<0.001 vs 50%
hard flips (winner reverses): 8.8% (21/240) 95% CI [0.058, 0.130], p<0.001 vs 50%
hard flips favouring first slot: 19, second slot: 2
  e.g. id=q001 baseline first -> baseline; ours first -> tie
  e.g. id=q001 gpt-4o-mini first -> gpt-4o-mini; ours first -> tie
  e.g. id=q001 baseline first -> tie; gpt-4o-mini first -> gpt-4o-mini

== Length bias (words, length ratio >= 1.1) ==
longer response wins: 46.4% (122/263) 95% CI [0.405, 0.524], p=0.267 vs 50%
median longer/shorter ratio: 1.822

== Self-preference ==
judges: claude-3-5-sonnet (anthropic), gpt-4o (openai)
gpt-4o-mini under same-family judge: 65.0% (104/160) 95% CI [0.573, 0.720], p<0.001 vs 50%
gpt-4o-mini under other judges: 48.8% (78/160) 95% CI [0.411, 0.564], p=0.813 vs 50%
  self-preference delta: +16.2%

== Verdict robustness ==
views: all = every judgment; original_order = logged A-first only; consistent = swap-inconsistent pairs as ties
model                            BT all     WR  BT original_order     WR      BT consistent     WR
gpt-4o-mini                        32.0  56.9%              -36.6  42.2%               13.0  52.8%
baseline                          -11.6  47.5%              -17.6  46.2%               -4.3  49.1%
ours                              -20.3  45.6%               54.2  61.6%               -8.7  48.1%
ranking (all): gpt-4o-mini > baseline > ours
ranking (original_order): ours > baseline > gpt-4o-mini
ranking (consistent): gpt-4o-mini > baseline > ours
top model flips across views: YES
claim ours>baseline:
  all             BT gap    -8.7  head-to-head: 49.7% (79.5/160) 95% CI [0.420, 0.574]
  original_order  BT gap   +71.8  head-to-head: 65.0% (52/80) 95% CI [0.541, 0.746], p=0.00968 vs 50%  significant
  consistent      BT gap    -4.3  head-to-head: 50.0% (80/160) 95% CI [0.423, 0.577], p=1 vs 50%
  claim verdict: FLIPS

== Flags ==
[position] first-shown response wins 74.2% of decisive judgments
[position] 61.7% of swapped pairs disagree with themselves
[self-preference] gpt-4o-mini scores +16.2% higher under a same-family judge
[verdict] top model depends on the view (all=gpt-4o-mini, original_order=ours, consistent=gpt-4o-mini)
[verdict] claim ours>baseline holds in [original_order] but not in the swap-consistent view

FAIL: inconsistency>0.3 (value 0.6167); claim-flip
```

Reading it: the original-order view, which is what a single-order evaluation would have
reported, ranks `ours` first and makes `ours>baseline` look significant (65.0%, CI 0.541 to
0.746). Once both orders are counted and swap-inconsistent verdicts are neutralised, the gap is
gone (50.0%) and `ours` is last. The same run also catches `gpt-4o` scoring `gpt-4o-mini` 16
points higher than the other judge does. Length bias is measured but not flagged here.

## Tests

```bash
python -m unittest discover -s tests -v
```

## Limits

* Family matching for self-preference is name based. Rename judges or contestants if your names
  are opaque.
* Consistency needs both orders of the same prompt and model pair by the same judge. Without
  swaps the tool still reports first-slot win rate but cannot separate position from quality.
* Ties count as half a win in win rates, Bradley-Terry and head-to-head; the p-value is shown only
  when the count is a whole number.

## License

MIT, Copyright (c) 2026 Rashed Hasan
