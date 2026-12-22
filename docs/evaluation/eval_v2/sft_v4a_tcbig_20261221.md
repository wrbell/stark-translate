# SFT v4a, opus-mt-tc-big, and the Marian reconversion check (jobs 177-181) (2026-12-21)

State: evidence only. No judges ran (agy quota). No gate completed. No default
changed.

This board records GPU-queue jobs 177 to 181 of 2026-12-21. It continues
[mt_baselines_20261221.md](mt_baselines_20261221.md) and
[dev_v2_gates_20261218.md](dev_v2_gates_20261218.md). The older files are not
edited. Each number comes from the file named next to it.

Rules for this board:

- Every term report here is unjudged (`terms_judge` false in each report).
  Items that the matcher cannot decide count as not correct
  (`unsure_no_judge`). The term numbers are not on the scale of the judged
  dev_v2 gates.
- In every paired table a positive Δ means the arm is better (MetricX is sign
  flipped). Bootstrap clustered by sermon, 2,000 resamples, 95 % CI, Holm over
  the 6 metrics of one comparison.
- The scores of `dev_v2_20261217` (`e4b_q4km_v120`, `e4b_sft_v3`) are legacy.
  They carry no binding (see
  [mt_baselines_20261221.md](mt_baselines_20261221.md) §4). They are not gate
  inputs. Comparisons against them are labeled "legacy".
- The declarations are in `/mnt/e/logs/reviews/STATE.md`. Each was written
  before the result was read. Two later lines add to them: the "DECLARATION
  APPEND" of 19:03:33 and the "RULE FREEZE" of 17:27:24.

## 1. Inputs

| Job | Script (`/mnt/e/tmp/gpu_queue/`) | Code (`main`) | Start | End |
| --- | --- | --- | --- | --- |
| 177 | `sftv3_b10883_load.sh` | `0ca0545` (#387) | 15:28:08 | 15:28:49 (41 s), FAILED, exit 2 |
| 178 | `sftv3_b10883_load.sh` | `a906d7c` (#388) | 15:30:06 | 15:31:50 (104 s), done |
| 179 | `sft_v4a.sh` | `b5ba6a0` (#390) | 15:34:03 | 19:02:51 (12,528 s), done |
| 180 | `scripts/cuda/screen_opus_mt_tc_big.sh` | `b921d4e` (#392) | 19:02:53 | 20:45:13 (6,140 s), done |
| 181 | `marian_reconv.sh` | `b921d4e` (#392) | 20:48:04 | 20:59:26 (682 s), done |

Times: `/mnt/e/logs/gpu_queue/runner.log`. Logs:
`/mnt/e/logs/gpu_queue/<job>.log`. Each job ran in a detached worktree of
`origin/main` (`qrun.sh`).

## 2. Jobs 177 and 178: SFT v3 load on b10883

Declared (STATE.md 15:27:53): a compatibility smoke, not an arm, no claim.
b10883 serves the v1.2.0-exported SFT v3 E4B GGUF on 20 sermon rows. PASS =
generation rc 0, 20 rows, 0 empty, 0 errors. On FAIL, v4a would generate on
v1.2.0 against `e4b_q4km_v120`. Reason: a review question (15:11, F5) whether
the product build can serve the SFT GGUF.

Job 177 (`177.log`): FAILED, exit 2, 41 s, no GPU load. The generation
preflight printed "a llama-server is running". None was running. The check
matched the job's own `timeout` argv, which contains the path
`.../llama-server`. This is a harness fault. The job made no output
(`sermon_en_es.jsonl` was not found). It is not a result on the model.

Job 178 (`178.log`): the same declaration, with the script fixed (the server
path goes in through an exported variable). `gen rc=0`, `rows 20 empty 0
errors 0`; sermon_en_es p50 717.69 ms, p95 1,363.999 ms. PASS.

Read-out: b10883 loads and serves the SFT GGUF. v4a generates on the product
build. 178 re-ran a run that made no output, so it is not a repeat of a
read-out.

## 3. Job 179: `e4b_sft_v4a`

Question: the SFT v3 loss on scripture (see
[dev_v2_gates_20261218.md](dev_v2_gates_20261218.md), Finding 4): does it come
from the verse rows in the training mix? Arm `e4b_sft_v4a` = the SFT v3
recipe without verse rows (#390). It is the only change.

Declared (STATE.md 15:33:54, with 15:36:57 and the 19:03:33 append (a)):

- R1 (scripture, primary): "verse removal cures the scripture loss" if v4a
  shows no significant loss (95 % CI not wholly below 0) on both
  MetricX-XL-ref and XCOMET-XL against both `e4b_q4km_v120` (stock) and
  `control_e4b_q4km_b10883`. "Not cured" if either metric is a significant
  loss against either.
- R2 (sermon): "sermon gain kept" if MetricX-XL-ref and XCOMET-XL are both
  significant gains against `control_e4b_q4km_b10883` on sermon_en_es.
  "Significant" is the same as in R1: the 95 % CI lies wholly on the gain
  side of 0.
- R3 (terms, unjudged): report `other`, `sacrament`, `name`, `book` against
  the b10883 control and against SFT v3. Pre-registered expectation (review
  15:11, F1): `other` and `sacrament` do not recover.
- Build confound for the SFT v3 comparison (v1.2.0 against b10883) is named,
  not removed. Job 174 found no metric difference between b10883 and v1.2.0.
- Rule freeze (17:27:24): the read-out uses the term rule of
  `evals/terms.py:503-509` unchanged. A later rule change applies only to
  screens declared after it.
- No re-run on any outcome.

Training and export (`/mnt/d/Data/sft_runs/20261221_e4b_sft_v4a/`):

| Item | Value | File |
| --- | --- | --- |
| Base | `google/gemma-4-E4B-it` at `4ecc2ba6...` | `summary.json` |
| Config | lr 0.0002, 2 epochs, LoRA r 8, alpha 8, seed 42 | `summary.json` |
| Train step | 3,849 s (`train_runtime` 3,462 s), `train_loss` 1.108 | `steps.tsv`, `logs/train.log` |
| Export step | 884 s, `model-q4_k_m.gguf`, 5,302,281,824 bytes | `summary.json` |
| GGUF sha256 | `19b93ed6...` | `e4b_sft_v4a/meta.json` |

Generation on b10883 (`0.4.0-dev (build 10883, commit 91f6a6cf3)`,
`e4b_sft_v4a/meta.json`): 0 errors and 0 empty rows in all 4 sets.

| Set | n | p50 ms | p95 ms |
| --- | --- | --- | --- |
| sermon_en_es | 866 | 606.51 | 1,364.79 |
| terms_full | 2,194 | 598.17 | 899.857 |
| scripture | 200 | 719.31 | 1,395.449 |
| sermon_es_en | 200 | 592.76 | 1,300.527 |

VRAM peak 3.01 GB (`meta.json`). It is a lower bound: the sampler
`nvidia-smi` child hung from about 16:56 to about 18:50 (STATE.md 17:27:24,
18:57:37), so the peak does not cover the whole run.

### 3.1 Result (`scores/paired_e4b_sft_v4a.json`)

Sermon_en_es, n 866, 25 clusters. Control `control_e4b_q4km_b10883`, 90 / 866
identical hypotheses:

| Metric | v4a | Control | Δ (95 % CI) | p (Holm) |
| --- | --- | --- | --- | --- |
| chrF++ | 78.7587 | 74.6695 | +4.0892 (+3.3524, +4.7789) | 0.006 |
| COMET-22 | 0.8584 | 0.8412 | +0.0172 (+0.0136, +0.0205) | 0.006 |
| XCOMET-XL | 0.8897 | 0.8710 | +0.0188 (+0.0138, +0.0237) | 0.006 |
| MetricX-XL ref (lower is better) | 2.7944 | 3.1913 | +0.3968 (+0.2764, +0.5241) | 0.006 |
| MetricX-XL QE (lower is better) | 3.1723 | 3.3693 | +0.1971 (+0.0896, +0.3156) | 0.006 |
| CometKiwi | 0.7176 | 0.7154 | +0.0022 (-0.0038, +0.0080) | 0.485 |

Scripture, n 200, 21 clusters. Against `control_e4b_q4km_b10883` (8 / 200
identical) and against the legacy `e4b_q4km_v120` (8 / 200 identical):

| Metric | Δ vs b10883 (95 % CI) | p (Holm) | Δ vs v120, legacy (95 % CI) | p (Holm) |
| --- | --- | --- | --- | --- |
| chrF++ | -1.5867 (-2.8523, -0.4701) | 0.010 | -1.5985 (-2.9837, -0.3853) | 0.024 |
| COMET-22 | -0.0075 (-0.0125, -0.0022) | 0.024 | -0.0077 (-0.0124, -0.0027) | 0.016 |
| XCOMET-XL | -0.0225 (-0.0351, -0.0079) | 0.010 | -0.0218 (-0.0344, -0.0076) | 0.010 |
| MetricX-XL ref | -0.2876 (-0.5637, -0.0069) | 0.096 | -0.2810 (-0.5441, -0.0057) | 0.098 |
| MetricX-XL QE | -0.2054 (-0.4223, +0.0250) | 0.096 | -0.1842 (-0.4001, +0.0411) | 0.104 |
| CometKiwi | -0.0237 (-0.0330, -0.0146) | 0.006 | -0.0227 (-0.0310, -0.0142) | 0.006 |

Against legacy SFT v3 (4 / 200 identical on scripture, 245 / 866 on
sermon_en_es), no scripture metric is a significant gain or loss on
MetricX-XL ref (+0.1933 (-0.0739, +0.4891)) or XCOMET-XL (+0.0034 (-0.0091,
+0.0170)). On sermon_en_es against SFT v3: MetricX-XL ref +0.1336 (+0.0285,
+0.2565), p (Holm) 0.084; XCOMET-XL +0.0068 (+0.0015, +0.0126), p (Holm)
0.075. The SFT v3 outputs ran on v1.2.0, so the build confound applies.

Sermon_es_en (diagnostic, never gates): against the b10883 control chrF++
+1.9746 (+0.8384, +3.4776); the other five metrics have CIs that contain 0.

Terms, unjudged (`e4b_sft_v4a/terms_full_report.json`, 2,194 items):
1,986 correct against 1,947 for the b10883 control. `unsure_no_judge`:
174 for v4a, 209 for the control. Flags under the frozen rule:

| Row | n | Δ | One-sided bound | Flag |
| --- | --- | --- | --- | --- |
| en-es:other | 376 | -6.12 pp | upper -3.54 pp | regression |
| en-es:sacrament | 98 | -29.59 pp | upper -20.62 pp | regression |
| other (pooled) | 745 | -2.95 pp | lower -4.56 pp | regression |
| sacrament (pooled) | 192 | -6.25 pp | lower -12.31 pp | regression |
| name (pooled) | 390 | +6.15 pp | lower +3.20 pp | improvement |
| book (pooled) | 222 | +12.61 pp | lower +8.68 pp | improvement |
| en-es:all | 1,104 | -1.36 pp | upper +0.34 pp | not flagged |

Against SFT v3 (`terms_vs_sft_v3.json`, 1,986 against 1,971 correct): two
rows are flagged, `sacrament` (-6.25 pp, lower -11.64 pp) and
`en-es:sacrament` (-20.41 pp, upper -12.12 pp). `other` (+0.94 pp), `name`
(+0.51 pp) and `book` (+1.80 pp) are not flagged.

### 3.2 Read-out against the declaration

- R1: NOT CURED. Against the b10883 control, MetricX-XL ref and XCOMET-XL
  have CIs wholly below 0. The same holds against legacy v120. Removing the
  verse rows did not remove the scripture loss.
- R2: SERMON GAIN KEPT. MetricX-XL ref and XCOMET-XL are both gains with
  CIs wholly above 0.
- R3: `other` and `sacrament` are flagged, as pre-registered. `name` and
  `book` gain.
- Outcome: v4a is not a candidate (R1 fails and 2 pooled term classes are
  flagged). No judges ran, so no gate completed. No default changed. No
  re-run.

## 4. Job 180: opus-mt-tc-big EN→ES screen

Question: the Marian CT2 preview model is `opus-mt-en-es`. Does the larger
`Helsinki-NLP/opus-mt-tc-big-en-es` (pin `8f4d4924`, `models.lock.json`
entry `marian-tcbig-en-es`) translate the dev_v2 sets better? The run is
EN→ES only: no es-en tc-big repository exists. Evidence only.

Declared (STATE.md 18:06:03, with the 19:03:33 append (b)-(e)):

- Arms: `marian_ct2_base` (control, the production adapter) and
  `marian_ct2_tcbig`, in one root, `preview_tcbig_20261221`. Sets:
  sermon_en_es (866), scripture (200), terms (1,104 en-es items).
- Validity (b): the run is invalid (harness fault, re-queue, not a re-run) if
  the script fails, if errors + empty exceed 0.5 % of rows in any set of
  either arm, or if the tc-big conversion canary is 2/8 or lower.
- T1: per metric of the 6, "gain" or "loss" if p (Holm) < 0.05 with the 95 %
  CI excluding 0, else "tie". The headline is MetricX-XL ref and XCOMET-XL on
  sermon_en_es.
- T1b (c): guardrails without Holm on sermon_en_es and scripture: MetricX-XL
  ref one-sided 95 % bound of Δ within 0.3 of 0 and XCOMET-XL lower bound
  >= -0.01. Otherwise "guardrail fail". In the sign-flipped tables here the
  MetricX bound is `lower_1s` >= -0.3.
- T2: terms (unjudged, rule of `terms.py` unchanged): `en-es:all` and pooled
  flags, tc-big against base.
- T3: per-segment CT2 p50 and p95 of both arms, no pass or fail.
- T4: conversion canary k/8, logged, not a gate.
- Consequence (d): a headline gain leads only to a CPU latency screen and a
  partial-input screen, never to a default change. A tie or a loss leads to a
  closed registry row.
- Confound (e): the base CT2 model was exported on 2026-05-04 with an
  unrecorded toolchain. tc-big is converted with ct2 4.9.3. A base
  reconversion arm is queued only if (d) gives a gain. (Job 181 below.)

### 4.1 Result

Validity (`180.log`, `*/meta.json`): the script ran to the end. Errors and
empty rows are 0 in all 6 arm-sets. The conversion canary is 6 / 8
(`export_manifest.json`; misses: "Jacobo", "partimiento"). The run is valid.
Conversion (`export_manifest.json`): int8_float16, `model.bin` sha256
`9332e2dd...`, 239,895,288 bytes, `source_revision` `8f4d4924...`.

Paired scores (`scores/paired_tcbig.json`; control = base):

Sermon_en_es, n 866, 25 clusters, 133 / 866 identical:

| Metric | tc-big | Base | Δ (95 % CI) | p (Holm) | T1 |
| --- | --- | --- | --- | --- | --- |
| chrF++ | 72.6534 | 71.9311 | +0.7223 (+0.0237, +1.3565) | 0.092 | tie |
| COMET-22 | 0.8294 | 0.8229 | +0.0065 (+0.0020, +0.0111) | 0.030 | gain |
| XCOMET-XL | 0.8613 | 0.8445 | +0.0168 (+0.0097, +0.0243) | 0.006 | gain |
| MetricX-XL ref | 3.4675 | 3.8042 | +0.3367 (+0.2086, +0.4726) | 0.006 | gain |
| MetricX-XL QE | 3.6934 | 3.9473 | +0.2539 (+0.1224, +0.3998) | 0.006 | gain |
| CometKiwi | 0.6898 | 0.6876 | +0.0021 (-0.0057, +0.0101) | 0.586 | tie |

Scripture, n 200, 21 clusters, 9 / 200 identical:

| Metric | tc-big | Base | Δ (95 % CI) | p (Holm) | T1 |
| --- | --- | --- | --- | --- | --- |
| chrF++ | 61.7177 | 63.5723 | -1.8546 (-2.7918, -0.8350) | 0.006 | loss |
| COMET-22 | 0.7792 | 0.7762 | +0.0030 (-0.0047, +0.0101) | 0.484 | tie |
| XCOMET-XL | 0.8099 | 0.7932 | +0.0167 (+0.0062, +0.0269) | 0.006 | gain |
| MetricX-XL ref | 3.9229 | 4.1370 | +0.2141 (+0.0214, +0.4152) | 0.062 | tie |
| MetricX-XL QE | 3.5999 | 3.8795 | +0.2796 (+0.1225, +0.4403) | 0.006 | gain |
| CometKiwi | 0.6879 | 0.6710 | +0.0169 (+0.0086, +0.0264) | 0.006 | gain |

T1b guardrails (`lower_1s`, no Holm): sermon_en_es MetricX-XL ref +0.2320
(pass), XCOMET-XL +0.0108 (pass); scripture MetricX-XL ref +0.0573 (pass),
XCOMET-XL +0.0080 (pass).

T2 terms, unjudged (`marian_ct2_tcbig/terms_vs_base.json`, 1,104 en-es
items): tc-big 943 correct, base 970; 29 items only right in tc-big, 56 only
right in base.

| Row | n | Only tc-big | Only base | Δ | One-sided bound | Flag |
| --- | --- | --- | --- | --- | --- | --- |
| en-es:all | 1,104 | 29 | 56 | -2.45 pp | upper -0.99 pp | regression (p Holm 0.063) |
| sacrament | 98 | 4 | 32 | -28.57 pp | lower -37.76 pp | regression |
| ambiguity_set | 857 | 24 | 48 | -2.80 pp | lower -4.43 pp | regression |
| book (pooled) | 111 | 5 | 7 | -1.80 pp | lower -7.34 pp | regression |
| doctrine (pooled) | 235 | 3 | 4 | -0.43 pp | lower -2.29 pp | regression |
| name | 193 | 2 | 1 | +0.52 pp | lower -1.04 pp | not flagged |
| other | 376 | 15 | 12 | +0.80 pp | lower -1.60 pp | not flagged |

T3 raw CUDA CT2 latency per segment (`scores/paired_tcbig.json`, `meta.json`
of each arm). Do not read these as a difference: section 5 shows run-to-run
p50 noise larger than these deltas.

| Set | Base p50 / p95 ms | tc-big p50 / p95 ms |
| --- | --- | --- |
| sermon_en_es | 78.385 / 204.6125 | 90.32 / 227.495 |
| terms_full | 69.06 / 123.0095 | 82.77 / 151.9985 |
| scripture | 79.63 / 176.873 | 96.6 / 208.5685 |

VRAM peak of tc-big 0.384 GB (`marian_ct2_tcbig/meta.json`). T4: canary
6 / 8.

### 4.2 Why `sacrament` fails: the vocabulary

The first read-out (STATE.md 20:47:34) said "much of" the sacrament loss
comes from a vocabulary defect. The correction (STATE.md 21:03:36) replaces
it. This section keeps the corrected text. Checks in the files:

- The pinned `vocab.json` has 55,027 entries (`shared_vocabulary.json`
  55,026). It has none of the pieces `Ú`, `ü`, `Ó`, `Í`, `Ñ`, `Ü`, with or
  without the word-start mark `▁`.
- `target.spm` does split "Última" into `▁`, `Ú`, `ltima`. The piece
  `<0xC3>` is not in `target.spm` (`piece_to_id` returns the unknown id 0), so
  there is no byte fallback. The model cannot write these letters. The
  conversion copied the upstream vocabulary unchanged.
- Over the same 2,170 hypotheses (866 + 1,104 + 200) the base writes `Ú` 30
  times and `ü` 11 times. tc-big writes `Ú` 0 times and `ü` 0 times. Neither
  arm writes `Ó`, `Í`, `Ñ` or `Ü` in these sets.
- tc-big writes "la ltima Cena" in 32 hypotheses of `terms_full.jsonl`. The
  base has none. The 32 lost `sacrament` items are the 32 synthetic "Last
  Supper" items (accepted: "última cena"; STATE.md 21:03:36, from
  `compare.by_class`: `sacrament` only-base 32, only-tc-big 4). Without
  those 32 items the net of `sacrament`, `en-es:all` and `ambiguity_set` is
  +4, +5 and +8 (reviewer arithmetic, STATE.md; not re-run here). The flags as
  computed stand, because the rule is frozen.
- The loss reaches sermon text too: "vergenza" for "vergüenza"
  (`marian_ct2_tcbig/sermon_en_es.jsonl`, ids `Dh-8SLl2J2Q-0188` and
  `SIu2YkzwV1o-0153`, "avergenza").
- The flags on `book` and `doctrine` remain after this point. Their lower
  bounds are wide (book -7.34 pp on 111 items, doctrine -2.29 pp).

### 4.3 Read-out against the declaration

- Validity: valid.
- T1 headline: gain on both MetricX-XL ref and XCOMET-XL on sermon_en_es.
  T1b passes. By (d) this allows only a CPU latency screen and a
  partial-input screen, never a default change.
- Scripture: mixed (chrF++ loss; XCOMET-XL, MetricX-XL QE and CometKiwi gain;
  MetricX-XL ref a tie).
- T2: flags on `en-es:all`, `sacrament`, `ambiguity_set`, `book`,
  `doctrine`.
- Outcome: the follow-ups of (d) are held. tc-big as published cannot write
  `Ú`, `Ó`, `Í`, `Ñ`, `ü`, `Ü`. A repaired vocabulary (or a byte repair)
  would be a new arm, declared on its own. No judges, no gate, no default
  change.

## 5. Job 181: base reconversion and A/A

Declared (STATE.md 20:48:02), an identity check, not an arm, no claim on
quality: re-convert `Helsinki-NLP/opus-mt-en-es` (pin `5bc4493`) with ct2
4.9.3 (int8_float16) into `marian_ct2_base_reconv`, then run the screen script
with `CT2_BASE=reconv` and `SCORE=0`.

- I1: "toolchain-identical" only if the reconverted base gives 100 %
  identical hypotheses on all three sets against the production base, and
  `model.bin` sha256 is compared. Otherwise the job 180 comparison carries a
  toolchain confound of that size.
- I2: tc-big A/A identical per set. Less than 100 % = CT2 nondeterminism.

Result (`181.log`, `preview_reconv_20261221/`): the reconverted
`model.bin` has sha256
`fb9a36e5e0f60a921e36525e8df789bb32df9d9975a80b6b2cc8943c74f21d5c`, equal to
`adapters/marian_ct2/en-es/active/model.bin`. Identity lines:

| Arm | sermon_en_es | terms_full | scripture |
| --- | --- | --- | --- |
| reconverted base vs production base | 866 / 866 | 1,104 / 1,104 | 200 / 200 |
| tc-big, second run vs job 180 | 866 / 866 | 1,104 / 1,104 | 200 / 200 |

The reconversion canary is 6 / 8 (the same two misses).

Read-out: I1 toolchain-identical. Confound (e) is void: job 180 compared
tc-big against exactly the production base. I2: CT2 generation is
deterministic.

Latency noise (raw `meta.json` values, same outputs): base scripture p50
79.63 ms in job 180 against 109.23 ms in job 181; base sermon_en_es p50
78.385 ms against 78.19 ms; tc-big scripture p50 96.6 ms against 101.105 ms.
Per-run p50 noise on this box is larger than the tc-big against base deltas
of job 180. No latency claim stands.

## 6. Findings

1. Removing the verse rows (v4a) did not cure the scripture loss. Against the
   b10883 control, scripture XCOMET-XL is -0.0225 (-0.0351, -0.0079) and
   MetricX-XL ref -0.2876 (-0.5637, -0.0069). The sermon gain stays
   (MetricX-XL ref +0.3968, XCOMET-XL +0.0188).
2. v4a is flagged on `other` and `sacrament`, as pre-registered, under the
   unjudged scorer. It is not a candidate. The next lever for scripture and
   sacrament named in STATE.md is Phase 3 CPO, which needs judges.
3. tc-big gains on sermon MetricX-XL ref and XCOMET-XL, but the published
   model has no `Ú`, `Ó`, `Í`, `Ñ`, `ü`, `Ü` pieces and no byte fallback. It
   writes "ltima Cena" and "vergenza". As published it is closed.
4. The production base `model.bin` is byte-identical to a fresh ct2 4.9.3
   conversion of the pin. The job 180 comparison has no toolchain confound.
5. CT2 generation (base and tc-big) is deterministic from run to run. CUDA
   latency per run is not stable enough for these deltas.
6. The legacy `dev_v2_20261217` scores are unbound. They are not gate inputs;
   every comparison against `e4b_q4km_v120` or `e4b_sft_v3` here is labeled
   legacy.

## 7. Open items

- A judged term re-run when agy returns (quota resets about 2026-12-23
  13:47, STATE.md). Until then no gate can complete.
- Term rule (Willem): STATE.md 21:03:36 adds that synthetic items should be
  clustered by template (the sacrament class is 3 synthetic templates x 32
  plus 2 real items) for screens declared after his ruling. Nothing changes
  for jobs 174, 176, 179 and 180.
- The SFT v3 comparison carries the v1.2.0 against b10883 build confound
  (named, not removed).
- A repaired-vocabulary tc-big would be a new arm. Not declared.
