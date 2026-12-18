# Scripture dev MT gates (2026-12-18)

State: evidence only. No default changes. This file adds to
[dev_v2_gates_20261218.md](dev_v2_gates_20261218.md). The older files are not
edited.

## Inputs

- Set: `/mnt/e/data/eval_v2/mt_scripture/dev.jsonl`, 200 verses, en-es only,
  21 chapter groups for the bootstrap, 6 book-genre strata.
- References: RVR1909 (Ref 1) and Platense (Ref 2), both public domain
  ([sft_v3_e2b_scripture_20261217.md](sft_v3_e2b_scripture_20261217.md)).
  The congregation's Bible is not known. Use these scores to compare arms with
  each other only. They do not show the quality of a verse for the audience.
- Outputs: GPU queue job 67 (11,254 s) wrote `<arm>/scripture.jsonl` for 14
  arms in `/mnt/e/data/eval_v2/runs/dev_v2_20261217/` and scored them
  (`scores/<arm>__scripture.json`). Every arm: 200 rows, 0 errors, 0 empty.
- Gates: `gates_scripture_r1/<arm>__vs__<control>.json`, from
  `evals.rebaseline regate --set scripture` on `main` at `49c152c`, CPU,
  hardware tier heavy (16 GB VRAM budget). No term report and no judges, so
  every verdict is `incomplete`. This board reads the metric rows and the
  monitors only.
- Deltas are oriented so that a positive delta is better (MetricX: lower raw
  score is better).

## Results

| arm | control | MetricX-ref Δ [95% CI] | XCOMET Δ [95% CI] | chrF++ Δ | arm chrF++ | failing guardrails |
|---|---|---|---|---|---|---|
| e2b_q4km_v120 | b9022 control | -0.259 [-0.493, -0.019] | -0.010 [-0.021, +0.000] | -3.06 | 54.1 | xcomet-xl, metricx-xl-ref |
| e2b_qat_v120 | b9022 control | -0.302 [-0.595, -0.015] | -0.012 [-0.020, -0.004] | -4.31 | 52.8 | xcomet-xl, metricx-xl-ref |
| e2b_qat_v120 | e2b_q4km_v120 | -0.044 [-0.181, +0.088] | -0.001 [-0.009, +0.005] | -1.25 | 52.8 | - |
| e2b_sft_v3 | b9022 control | -0.749 [-1.107, -0.391] | -0.041 [-0.057, -0.025] | -2.92 | 54.2 | xcomet-xl, metricx-xl-ref, 4-bit monitor: repeated, 4-bit monitor: overlong |
| e2b_sft_v3 | e2b_q4km_v120 | -0.490 [-0.900, -0.145] | -0.030 [-0.049, -0.013] | +0.14 | 54.2 | xcomet-xl, metricx-xl-ref, 4-bit monitor: repeated, 4-bit monitor: overlong |
| e4b_q4km_imatrix_v120 | b9022 control | +0.208 [+0.036, +0.414] | +0.011 [+0.004, +0.019] | -0.36 | 56.8 | - |
| e4b_q4km_spike_v120 | b9022 control | +0.009 [-0.212, +0.221] | -0.009 [-0.020, +0.001] | -1.24 | 55.9 | xcomet-xl |
| e4b_q4km_v120 | b9022 control | -0.018 [-0.137, +0.077] | -0.003 [-0.007, -0.001] | +0.10 | 57.2 | - |
| e4b_q4km_v120_gloss2 | b9022 control | -0.019 [-0.146, +0.099] | -0.006 [-0.011, -0.001] | +0.00 | 57.1 | - |
| e4b_q4km_v120_gloss2 | e4b_q4km_v120 | -0.001 [-0.051, +0.053] | -0.003 [-0.006, +0.001] | -0.10 | 57.1 | - |
| e4b_qat_v120 | b9022 control | +0.021 [-0.176, +0.220] | +0.009 [+0.001, +0.017] | -1.32 | 55.8 | - |
| e4b_qat_v120 | e4b_q4km_v120 | +0.039 [-0.156, +0.231] | +0.012 [+0.005, +0.020] | -1.42 | 55.8 | - |
| e4b_qat_v120_gloss2 | b9022 control | +0.009 [-0.178, +0.209] | +0.007 [-0.001, +0.015] | -1.43 | 55.7 | - |
| e4b_qat_v120_gloss2 | e4b_qat_v120 | -0.012 [-0.039, +0.022] | -0.002 [-0.005, +0.002] | -0.11 | 55.7 | - |
| e4b_sft_v3 | b9022 control | -0.492 [-0.767, -0.235] | -0.029 [-0.042, -0.015] | -0.23 | 56.9 | xcomet-xl, metricx-xl-ref, 4-bit monitor: repeated |
| e4b_sft_v3 | e4b_q4km_v120 | -0.474 [-0.758, -0.215] | -0.025 [-0.038, -0.013] | -0.33 | 56.9 | xcomet-xl, metricx-xl-ref, 4-bit monitor: repeated |
| riva4b_q4km_us | b9022 control | +0.403 [+0.148, +0.678] | +0.029 [+0.019, +0.040] | -1.79 | 55.3 | - |
| riva4b_q4km_us_gloss | b9022 control | +0.374 [+0.106, +0.663] | +0.028 [+0.018, +0.041] | -1.71 | 55.4 | - |
| riva4b_q4km_us_gloss | riva4b_q4km_us | -0.030 [-0.077, +0.010] | -0.001 [-0.003, +0.001] | +0.08 | 55.4 | - |
| riva4b_q8_0_es | b9022 control | +0.479 [+0.263, +0.701] | +0.032 [+0.022, +0.045] | -1.95 | 55.2 | - |

## Findings

1. Riva-Translate 4B gains on scripture on both reference metrics and on both
   QE metrics. Q8_0 against the b9022 control: MetricX +0.479, XCOMET +0.032;
   both 95 % CIs exclude 0. Both QE metrics (MetricX-QE, CometKiwi) also gain
   for both Riva arms, with CIs above 0. Its chrF++ is lower (−1.95): its
   wording is further from the two reference texts. On `sermon_en_es` it fails the
   `sacrament` and `other` term classes, so this gain promotes nothing.
2. E4B imatrix gains on scripture: MetricX +0.208, XCOMET +0.011; both CIs
   exclude 0. On `sermon_en_es` it fails the `sacrament` margin on a tie
   (dev_v2 board, finding 6).
3. SFT v3 loses on scripture again: E4B −0.474 MetricX against its base, E2B
   −0.490. Repetition loops rise: E4B 4.0 % against 2.0 %, E2B 3.5 % against
   1.0 %. This agrees with
   [sft_v3_e2b_scripture_20261217.md](sft_v3_e2b_scripture_20261217.md).
4. E2B (Q4_K_M and QAT) loses to the E4B control on MetricX and XCOMET.
5. The glossary arms do not change scripture against their bases. All CIs
   include 0.
6. E4B QAT gains on XCOMET against E4B Q4_K_M (+0.012, CI +0.005..+0.020).
   MetricX does not move (CI includes 0), so there is no claim.

## Latency and VRAM (scripture, from `meta.json` `sets.scripture`)

| arm | p95 ms | VRAM GB |
|---|---|---|
| control_e4b_q4km_b9022 | 1411 | 3.511 |
| e4b_q4km_v120 | 1383 | 3.073 |
| e4b_qat_v120 | 1228 | 2.907 |
| e2b_q4km_v120 | 741 | 1.603 |
| e2b_qat_v120 | 708 | 1.526 |
| riva4b_q4km_us | 1986 | 2.815 |
| riva4b_q8_0_es | 1723 | 4.388 |

VRAM is the GPU memory peak minus the baseline (`evals/gen_mt.py`), for the
MT server alone.

## Reproduce

```bash
R=/mnt/e/data/eval_v2/runs/dev_v2_20261217
python -m evals.rebaseline regate --root $R --arm riva4b_q8_0_es \
  --control control_e4b_q4km_b9022 --set scripture --scores-root $R \
  --device cpu --out /tmp/riva_scripture.json
```
