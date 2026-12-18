# Judge calibration after the agy model rename (2026-12-18)

State: evidence only. This file adds to
[judge_calibration_20261216.md](judge_calibration_20261216.md). Method, fixture
and pass rule are the same (191 items; on term swap, severity calibration must
be at least 0.80).

## What changed

On 2026-12-18 `agy` dropped the "4" from its Gemini model ids. It now refuses
the old ids (for example `Gemini 4 Hydrogen (Medium)`). The last judge call
under an old id was at 14:29 UTC (`/mnt/e/logs/llm_judge.jsonl`). We cannot
tell whether the renamed models are the same models. So:

- `evals/llm.py` uses the new ids (`Gemini Hydrogen (Medium)`, and so on).
- `judge_calibration.check_judges` now refuses a calibration that was recorded
  under a different model id than the one the judge runs as.
- hydrogen, neon and neon-high were calibrated again under the new ids.
  neon-xhigh (`Gemini Neon (XHigh)`) was calibrated for the first time.

## Results (`evals/calibration/calibration.json`)

| judge | model id | term swap severity | false alarm | result | tokens |
|---|---|---|---|---|---|
| hydrogen | Gemini Hydrogen (Medium) | 15/15 (1.00) | 0.012 | pass | 218,203 |
| neon | Gemini Neon (Medium) | 11/15 (0.73) | 0.000 | fail | 201,013 |
| neon-high | Gemini Neon (High) | 11/15 (0.73) | 0.000 | fail | 252,296 |
| neon-xhigh | Gemini Neon (XHigh) | 11/15 (0.73) | 0.000 | fail | 416,696 |

Before the rename (2026-12-16): hydrogen 14/15 (pass), neon 11/15 (fail),
neon-high 13/15 (pass). Every other type is 15/15 sensitivity for every judge
in this run.

## Effect

The gate's Gemini family is hydrogen and neon-high (`evals/judge_common.py`).
neon-high now fails calibration, so every gate that needs the Gemini judges is
`incomplete` until one of these happens (a decision for Willem):

- a different second Gemini judge passes calibration, or
- the term-swap severity rule changes (it is 2 items of 15 away), or
- neon-high is used with its failure recorded.

hydrogen-high, terra and terra-high keep their older entries. hydrogen-high
is refused as calibrated under the old id until it is calibrated again.
