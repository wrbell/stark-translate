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

## Addendum 2026-12-18 (night): which term-swap items neon rates minor

Source: the judge cache `/mnt/e/cache/llm_judge/` (the result files that hold
`:term_swap` ids, written 15:02–15:17). Each file is assigned to a run by its
time window in `/mnt/e/logs/judge_recal_20261218.log` and
`judge_recal_xhigh_20261218.log`.

- In all three neon runs (Medium, High, XHigh), the 4 items below major are
  the same: c020, c021, c022 and c023. Every other term-swap item gets major
  or critical.
- Those 4 items are one perturbation: `Jacobo` → `Santiago` for James the son
  of Zebedee ("Jesus called James and his brother John", "Herod put James to
  death with the sword"). The fixture has 8 of its 15 term-swap items from the
  `Jacobo`/`Santiago` pair (`evals/judge_calibration.py` `_TERMS`, first 15 by
  id). The reverse swap (`Santiago` → `Jacobo` for the epistle, c024–c027) is
  rated major by neon.
- The MQM prompt (`evals/judge_mqm.py`, `build_prompt`) defines minor as "a
  small flaw, the meaning is kept". "Santiago" is a common Spanish name for
  this apostle. The listener still knows which person is meant, so a minor
  rating agrees with the prompt. The calibration requires major for every
  term-swap item (`MIN_SEVERITY`).
- So the neon failure comes from a conflict between the fixture and the
  rubric, not from missed errors. Neon flags all 15 items (sensitivity 1.00).

No calibration result changes here. The choice of the second Gemini judge is
still open for Willem.
