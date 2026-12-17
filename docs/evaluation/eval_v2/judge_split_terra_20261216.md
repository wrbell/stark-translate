# Judge split between Gemini and Terra, 2026-12-16

This report gives the calibration of the codex model `gpt-6.1-terra` ("Terra"),
a comparison with the two Gemini judges on real outputs, and the split of the
judge load between the two families. Code: `evals/judge_common.py`,
`evals/judge_pairwise.py` (`run_pairwise_split`), `evals/judge_mqm.py`
(`run_mqm_split`), `evals/run.py`. It adds to `judge_calibration_20261216.md`
and `DESIGN.md`; it does not change them.

## Terra aliases

- `terra`: codex, `-m gpt-6.1-terra`, reasoning effort `medium`.
- `terra-high`: same model, effort `high`.
- The `codex` alias is unchanged (no model, no effort).
- Token count: `codex exec --json` gives a `turn.completed` event with
  `input_tokens` and `output_tokens`. The log now stores their sum. Before, it
  stored 0. The count includes the cached input.
- One tiny JSON call: 4.4 s, 13.4 k tokens. Most of the tokens are the fixed
  codex system prompt.

## Terra calibration

Same fixture and rules as the Gemini judges (191 items, 15 per error type).
The fixture was written and checked by Gemini models. Terra is the first judge
outside that family to see it, so a pass here is also a small check for shared
bias in the fixture.

| Judge | Pass | False alarm | Weak spot | Time | Tokens |
| --- | --- | --- | --- | --- | --- |
| hydrogen (Medium) | yes | 0/86 | term swap severity 0.93 | 68 s | 747 k |
| neon-high | yes | 0/86 | term swap severity 0.87 | 188 s | 243 k |
| terra (medium) | yes | 0/86 | term swap 0.93 and register 0.93 sensitivity | 58 s | 196 k |
| terra-high | yes | 0/86 | term swap severity 0.87 | 73 s | 198 k |

Terra Medium passes, so `terra-high` is not needed. Both are in
`evals/calibration/calibration.json`. Sensitivity is 1.00 on negation,
omission, wrong name, number change and untranslated. The weak spot is the same
as for the Gemini judges: the severity of a doctrine-term swap. Terra also
missed one term swap and one register error that the Gemini judges found.
15 items per type is a small sample; the limits in the first report apply.

## Real data: Terra against the Gemini judges

Data: the rebaseline pairwise comparisons on `mt_sermon_en_es` dev
(`$STARK_EVAL_DATA/runs/rebaseline_20261216/`), 200 segments, both orders,
each against `control_e4b_q4km_b9022`. Hydrogen and neon-high results come from
the cache of the rebaseline lane. Terra (medium) judged the same prompts.
Two comparisons: `e4b_q4km_v120` (167 of 200 segments tied: little signal) and
`e4b_q4km_spike_v120` (153 not tied: more signal).

Win rate of the system, 95 % CI (cluster bootstrap):

| Arm | hydrogen | neon-high | terra |
| --- | --- | --- | --- |
| e4b_q4km_v120 | 0.496 [0.470, 0.522] | 0.503 [0.465, 0.542] | 0.498 [0.476, 0.522] |
| e4b_q4km_spike_v120 | 0.526 [0.490, 0.571] | 0.559 [0.510, 0.621] | 0.510 [0.470, 0.554] |

Segment level agreement (label: system wins, ties, loses; n = 200):

| Arm | Pair | Agreement | Cohen kappa | Spearman | Disagree, not tie |
| --- | --- | --- | --- | --- | --- |
| v120 | hydrogen, neon-high | 0.960 | 0.86 | 0.79 | 2 |
| v120 | hydrogen, terra | 0.945 | 0.80 | 0.64 | 4 |
| v120 | neon-high, terra | 0.930 | 0.74 | 0.64 | 3 |
| spike | hydrogen, neon-high | 0.860 | 0.78 | 0.83 | 8 |
| spike | hydrogen, terra | 0.770 | 0.65 | 0.73 | 11 |
| spike | neon-high, terra | 0.775 | 0.66 | 0.73 | 12 |

Findings:

- The two Gemini judges agree with each other more than Terra agrees with
  either (kappa 0.78 against 0.65 on the spike arm). The gap is real but small.
- Terra and the Gemini judges never disagree in direction on a win rate. The
  CIs overlap on both arms. No arm gets a different verdict.
- Terra ties more (26 % of the verdicts against 17 to 20 % on the spike arm),
  so its win rate is closer to 0.5. It is the most conservative judge. On the
  spike arm, neon-high is the only judge with a CI wholly above 0.5.
- Position bias: all three judges choose A less than half of the time. Terra
  flip rate is 0.08 (hydrogen 0.055, neon-high 0.07). No judge shows a large
  position bias.
- Limit: these are two comparisons of one system pair family on one set. They
  do not show that Terra is right, only how it differs from the Gemini judges.

## Cost and speed per judge

For the 200 segments of one comparison (20 calls of 20 rows). "Call seconds"
is the sum of the CLI call durations (4 calls run in parallel). It comes from
`/mnt/e/logs/llm_judge.jsonl`. The Gemini numbers can include a repeated call,
so read them as an upper bound.

| Judge | Call seconds per segment | Tokens per segment | Wall time, 200 segments |
| --- | --- | --- | --- |
| hydrogen | 1.6 to 3.1 | 1.8 k to 2.2 k | about 2 to 3 min |
| neon-high | 5.0 to 9.8 | 2.1 k to 2.6 k | about 8 to 10 min |
| terra (medium) | 1.4 to 1.7 | 1.7 k | 73 to 90 s |

Terra is the fastest and uses the fewest tokens. Neon-high is the slowest.
For MQM calibration Terra took 58 s against 68 s (hydrogen) and 188 s
(neon-high). Tokens are not on one scale: codex counts include cached input and
the system prompt, and agy counts include reasoning.

## The split

- Each segment goes to one family by `sha256("family:" + id)`: `gemini`
  (hydrogen and neon-high both judge it) or `terra`. Default share: 50/50.
- `--judge-overlap` (default 0.2) of the segments, chosen by a second hash
  (`"overlap:" + id`), go to both families.
- Report: per judge, per family, combined (each segment counts with its own
  family), and a cross-family block on the overlap: agreement, kappa on the
  winner (pairwise) or on the major-error flag (MQM), Spearman, position bias
  per family, win-rate delta with a bootstrap CI, and the agreement of every
  judge pair.
- Verdict rules:
  - `incomplete` when a judge of a used family has no passing calibration;
  - `incomplete` when the family CIs on the overlap do not overlap, or when the
    overlap has fewer than 10 segments;
  - otherwise `fail` when the combined CI low is under 0.45 or a family is
    significantly worse than the control (pairwise), or when the MQM upper bound
    is over the margin; else `pass`.
  - `gate_verdict` treats `incomplete` as a missing input, never as a pass.
- Replay on the two comparisons above (real data, cache only for Gemini,
  Terra from the run): both give `pass`, with 110 segments to the Gemini
  family and 90 to Terra, an overlap of 34, and win-rate deltas of -0.007
  (v120) and +0.015 (spike) with CIs that include 0. Overlap kappa: 0.37 (v120,
  few non-tied segments) and 0.70 (spike).

## Recommendation

- Terra passes calibration. Make the split the default for screens
  (`DEFAULT_SPLIT = ["gemini", "terra"]` in `evals/run.py`). The codex 20 %
  sample of the DESIGN bias guard is replaced by the overlap: the overlap is a
  full non-Google judgment of 20 % of the segments, and it can block a verdict.
  `--judge-split none` restores the old setup.
- The split cuts Gemini calls by about 35 % (about 130 of 200 segments: 110 own plus the
  overlap share) and removes most of the slow neon-high time from each screen.
- Keep 20 % overlap. With 200 segments it gives about 40 overlap segments, which
  is enough to find a reversal but not a small bias. Raise it for a release
  decision.
- Treat Terra as the conservative judge: it ties more. Do not read a lower win
  rate from Terra than from Gemini as a regression.
- Re-run calibration when a judge model changes, and re-check the family
  agreement on the next large rebaseline.
