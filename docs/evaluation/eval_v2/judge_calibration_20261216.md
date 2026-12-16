# Judge calibration, 2026-12-16

This report gives the first calibration of the LLM judges. It replaces human
calibration (DESIGN.md, rule 9). Code: `evals/judge_calibration.py`. Data:
`evals/calibration/calibration.json`.

## Method

- Fixture: 86 EN→ES sermon-style pairs, `evals/fixtures/calibration_en_es.jsonl`.
  Hydrogen wrote them. Neon checked them and flagged 2 of 80 pairs; those two
  were dropped. Then 8 more number pairs were added with the same check.
- Each pair is a control (no change). Rules then inject one error per copy, at
  most 15 copies per type. Types: negation flip, clause omission, wrong name,
  term swap (Jacobo/Santiago, pacto/alianza to contrato, doctrine terms), number
  change, register (usted for tú), untranslated English span.
- Each judge annotates all 191 items with the MQM prompt (`evals/judge_mqm.py`).
- Pass rule, per judge: on each critical type (negation, omission, wrong name,
  term swap) sensitivity is at least 0.90 and severity calibration is at least
  0.80; the false-alarm rate on controls is at most 0.10.
- Sensitivity: the judge lists at least one error. Severity calibration: the
  judge lists an error at the expected level or higher (major for critical
  types, number change; minor for register and untranslated). False alarm: a
  major or critical error on an unchanged control.

## Results

n = 15 per type. The Wilson 95 % lower bound for 15 of 15 is 0.80.

| Judge | Pass | False alarm | Weak spot | Time | Tokens |
| --- | --- | --- | --- | --- | --- |
| hydrogen (Medium) | yes | 0/86 | term swap severity 0.93 | 68 s | 747 k |
| neon (Medium) | **no** | 0/86 | term swap severity 0.73 (4 of 15 rated minor); register sensitivity 0.93 | 125 s | 203 k |
| hydrogen (High) | yes | 0/86 | term swap severity 0.80 | 104 s | 239 k |
| neon (High) | yes | 0/86 | term swap severity 0.87 | 188 s | 243 k |

Sensitivity is 1.00 for every type and judge, except neon Medium on register.
The hydrogen Medium token count is high because of its reasoning use.

Mean penalty per injected item (hydrogen Medium): negation 10.0, wrong name
10.0, term swap 6.8, number change 5.3, untranslated 5.3, omission 5.0,
register 1.0. Controls: 0.

## Decision

- `evals/run.py` uses `hydrogen` and `neon-high` as the gate judges
  (`GATE_JUDGES`). `neon` (Medium) is refused by `check_judges`.
- The weakest area for all judges is the severity of a doctrine-term swap
  (pacto to contrato): judges often say "major" for it, sometimes "minor".
  Treat term-swap severity as the most uncertain MQM signal.

## Limits

- The test is easy: one clear error per item, 15 per type. It shows that a judge
  is not blind. It does not show that the judge is right on subtle cases.
- The fixture is Gemini-written and Gemini-checked, so shared bias is possible.
  The codex cross-check in the pairwise judge is the only check for this.
- 15 items per type give a wide interval. Re-run when a judge model changes
  (`python -m evals.judge_calibration`).
