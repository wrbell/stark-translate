# STT live control and uniform re-gate (2026-12-19)

This board records one control screen and one re-gate. It changes no default.
The numbers come from the report and summary files named under each table.
Sign rule: WER delta is control minus system, in percentage points (pp). A
positive delta means the system has fewer errors.

## 1. Live STT control (job 100)

The live control `w16-ct2-live` is the W16 CT2 model with the live settings:
greedy decoding (beam 1) and the sermon prompt. It is compared with `w16-ct2`
(beam 5, no prompt). Log: `/mnt/e/logs/gpu_queue/100.log`.
Reports: `/mnt/e/data/stt_screen/w16live_20261219/scores/w16-ct2-live__<set>/report.json`.
Summaries: `.../w16-ct2-live/w16-ct2-live__<set>.summary.json` (live) and
`/mnt/e/data/stt_screen/w16fa_20261219/w16-ct2/w16-ct2__<set>.summary.json` (beam 5).

| Set | Verdict | WER live % | WER beam 5 % | Delta pp (95 % CI) | p Holm | Claims holding | b1 p50 / p95 ms live | b1 p50 / p95 ms beam 5 | VRAM delta MiB live (schema) | VRAM delta MiB beam 5 (schema) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev_fresh_dev (EN) | pass | 3.69 | 3.81 | 0.13 (-0.03 to 0.26) | 0.248 | latency/memory gain | 462 / 580 | 663 / 1014 | 1127 (5) | 1127 (4) |
| stt_es_fleurs_dev | pass | 4.49 | 4.81 | 0.32 (0.06 to 0.59) | 0.013 | WER gain, latency/memory gain | 373 / 500 | 459 / 685 | 1127 (5) | 1127 (4) |
| stt_es_common_voice_dev | no-promotion | 4.60 | 4.45 | -0.15 (-0.38 to 0.08) | 0.219 | none | 315 / 354 | 347 / 393 | 1127 (5) | 1127 (4) |

No guardrail failed on any set. The live control is faster than beam 5 on
all three sets. It is a WER tie on EN and ES Common Voice. It has a small
significant WER gain on ES FLEURS only. The live control is the control for
section 2.

## 2. Uniform re-gate against the live control (jobs 105, 108)

Candidates: cohere (2B), cohere-nano, parakeet-v3, canary-v2. The control side
is `w16-ct2-live` with VRAM schema 5. Both sides use schema 5 unless the row says
otherwise.

Sources:

- Job 105, all four candidates, three sets:
  `/mnt/e/data/stt_screen/w16live_20261219/regate_live2/<candidate>__<set>/report.json`.
  Log: `/mnt/e/logs/gpu_queue/105.log`.
- Job 108, ES sets for nano, parakeet and canary:
  `/mnt/e/data/stt_screen/w16live_20261219/regate_live3_es/<candidate>__<set>/report.json`.
  Their summaries (schema 5) are in `/mnt/e/data/stt_screen/b1vram5es_20261219/`.
  Log: `/mnt/e/logs/gpu_queue/108.log`.
- Cohere 2B schema-5 summaries: `/mnt/e/data/stt_screen/b1vram5_20261219/cohere/`.
- Control rows: the `w16-ct2-live` summaries from section 1.

In job 105, the ES verdicts for nano (FLEURS), parakeet and canary were
`incomplete`. The cause was a mixed VRAM schema (schema 4 on the system side,
schema 5 on the control side). Job 108 repeated those six gates with schema 5 on
both sides. The table uses the job 108 verdicts for them. The `incomplete`
verdicts are listed in the Verdict column. For the three EN rows of nano,
parakeet and canary, the system summary is still schema 4. Their verdicts are
`fail` from the WER and term guardrails, which do not use VRAM. Their VRAM
values are not comparable and are left out.

| Candidate | Set | Verdict | WER system vs control % | Claims holding | Failed guardrails | b1 p50 / p95 ms | VRAM delta MiB |
| --- | --- | --- | --- | --- | --- | --- | --- |
| live control | EN | - | 3.69 | - | - | 462 / 580 | 1127 |
| live control | ES FLEURS | - | 4.49 | - | - | 373 / 500 | 1127 |
| live control | ES CV | - | 4.60 | - | - | 315 / 354 | 1127 |
| cohere | EN | pass | 2.67 vs 3.69 | WER gain, term gain | none | 1415 / 2201 | 4719 |
| cohere | ES FLEURS | pass | 2.77 vs 4.49 | WER gain | none | 855 / 1513 | 4736 |
| cohere | ES CV | pass | 1.82 vs 4.60 | WER gain | none | 517 / 772 | 4586 |
| cohere-nano | EN | fail | 3.96 vs 3.69 | term gain | wer | 763 / 1319 | schema 4 |
| cohere-nano | ES FLEURS | pass (job 105: incomplete) | 3.45 vs 4.49 | WER gain | none | 454 / 881 | 1271 |
| cohere-nano | ES CV | fail | 3.05 vs 4.60 | WER gain | term accuracy: all, other | 267 / 432 | 1123 |
| parakeet-v3 | EN | fail | 5.07 vs 3.69 | term gain | wer, term accuracy: all, doctrine, name, other | 398 / 578 | schema 4 |
| parakeet-v3 | ES FLEURS | pass (job 105: incomplete) | 4.36 vs 4.49 | latency/memory gain only | none | 227 / 370 | 2981 |
| parakeet-v3 | ES CV | pass (job 105: incomplete) | 3.13 vs 4.60 | WER gain, latency/memory gain | none | 165 / 211 | 2787 |
| canary-v2 | EN | fail | 7.40 vs 3.69 | none | wer, term accuracy: all, doctrine, name, other | 1163 / 1765 | schema 4 |
| canary-v2 | ES FLEURS | pass (job 105: incomplete) | 4.02 vs 4.49 | WER gain | none | 648 / 1323 | 6709 |
| canary-v2 | ES CV | pass (job 105: incomplete) | 3.63 vs 4.60 | WER gain | none | 355 / 544 | 6569 |

Ratios to the live control (computed from the b1 p95 and VRAM columns above):

| Candidate | Set | b1 p95 ratio | VRAM ratio |
| --- | --- | --- | --- |
| cohere | EN / ES FLEURS / ES CV | 3.80 / 3.02 / 2.18 | 4.19 / 4.20 / 4.07 |
| parakeet-v3 | ES FLEURS / ES CV | 0.74 / 0.60 | 2.65 / 2.47 |
| canary-v2 | ES FLEURS / ES CV | 2.64 / 1.54 | 5.95 / 5.83 |
| cohere-nano | ES FLEURS / ES CV | 1.76 / 1.22 | 1.13 / 1.00 |

## 3. Reading

- **A pass does not check latency.** `evals/tiers.py` sets `latency_p95_ms` to
  None (report-only). Cohere 2B passes on WER, but its b1 p95 is 2.18 to 3.80
  times the live control (EN 3.80, ES FLEURS 3.02, ES CV 2.18). Its VRAM delta
  is about 4.1 to 4.2 times the control.
- **The gate has no memory guard on latency claims.** Parakeet ES FLEURS passes
  on the latency claim only (no WER gain, p Holm 0.598), at 2.65 times the
  control's VRAM delta. Canary ES passes at 5.8 to 6.0 times the control's VRAM.
- **Open decisions for Willem:** the tier latency budget and the memory
  tolerance. No default changed.
- **Silver EN references.** `docs/evaluation/eval_v2/stt_sets_20261216.md` says:
  "Treat silver WER differences below about 3 % as noise." The EN cohere delta
  is 1.02 pp (p Holm 0.002). It is significant by the paired bootstrap. It is
  inside the stated silver noise floor.
- **`cpu_restore`.** The job 108 canary and parakeet summaries record
  `cpu_restore: True`. The transcripts were made with older code that had no
  such option. The option (`evals/stt_candidates/nemo.py`) changes only where the
  weights load (CPU first, then GPU). Output identity between the two code
  versions was not measured. The cohere-nano summaries have no `cpu_restore`
  field, because that candidate is not a NeMo candidate.

## 4. Cascade diagnostic (job 104), not a gate

Fixed STT: the `w16-ct2-live` transcripts, filled into `dev_v2_cascade2.jsonl`
as `src_asr`. Four MT arms. n = 848 per arm, 0 errors, 0 empty.
Sources: `/mnt/e/data/eval_v2/runs/cascade_v3_20261219/scores/<arm>__sermon_en_es.json`
(mean of the 848 `values`) and `<arm>/meta.json` in the same directory.
Log: `/mnt/e/logs/gpu_queue/104.log`. Higher is better, except MetricX (lower is
better).

| Arm | chrF | COMET-22 | XCOMET-XL | MetricX-XL ref | MetricX-XL QE | CometKiwi | p50 / p95 ms |
| --- | --- | --- | --- | --- | --- | --- | --- |
| control_e4b_q4km_b9022 | 73.38 | 0.8403 | 0.8645 | 3.3455 | 3.5456 | 0.7023 | 554 / 1250 |
| e4b_q4km_v120 | 73.38 | 0.8407 | 0.8643 | 3.3299 | 3.5321 | 0.7026 | 588 / 1763 |
| e4b_qat_v120 | 73.38 | 0.8430 | 0.8720 | 3.2970 | 3.4610 | 0.7100 | 493 / 1120 |
| riva4b_q4km_us | 72.63 | 0.8545 | 0.8926 | 2.8336 | 2.9807 | 0.7317 | 490 / 4313 |

Caveats:

- No term scores (`SKIP_TERMS=1`), no confidence intervals, no judges. The MT
  gates wait for Willem's judge decisions.
- All `dev_v2` sermons are in the Whisper training data. The STT side is not
  clean.
- llama-server v1.2.0 stalled for more than 1 s between `slot select` and
  `launch_slot_`. Counted from the `server.log` of each arm: e4b_q4km_v120
  43 of 851 requests, riva4b_q4km_us 106 of 851, e4b_qat_v120 0 of 851. The
  longest gaps are 5.19 s and 11.90 s. The cause is unknown. The control log
  (build 9022) has a different line format and was not parsed.
- The e2e cascade jobs 106 and 107 were cancelled before they started. The
  `dev_v2` audio is Whisper-seen, and PR #340 makes the driver refuse such
  sermons.
