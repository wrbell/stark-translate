# Cohere 2B buckets, LoRA, and re-gates with the term fix (2026-12-20)

This board records GPU-queue jobs 117 to 127. It changes no default. The
numbers come from the files named under each section. WER delta is control
minus system, in percentage points (pp); a positive delta means the system has
fewer errors. Latency is batch 1 (b1), in ms. It continues
[cohere_speed_endpoint_20261219.md](cohere_speed_endpoint_20261219.md) and
[stt_live_regate_20261219.md](stt_live_regate_20261219.md). Job logs:
`/mnt/e/logs/gpu_queue/<job>.log`; scripts: `/mnt/e/tmp/gpu_queue/`. Screen
output: `/mnt/e/data/stt_screen/<folder>/`.

## 1. Padded 1 s buckets and warm-up (job 117)

Arm: static cache + compile (reduce-overhead) + `pad_bucket_s=1.0` +
`warmup_buckets=true` (#346). Each clip is padded to a 1 s bucket. The 30
buckets are captured at load. Padding changes the model input, so this is a
new arm. Full dev sets at b1 (folder `cohere_bk_20261219`), then a fresh
process per set, latency only, 300 clips (folder `cohere_bk_cold_20261219`).
Code: `0d89688`.

Quality (in-process pass, same process as the offline pass). Controls:
`vs_live` is `w16-ct2-live`; `vs_default` is Cohere 2B without options. Both
gates passed on all three sets (the CPU gates are repeated in section 5).

| Set | WER % | Hyps that differ from job 112 (unpadded compile) | b1 p50 / p95 / max | Offline max | b1 VRAM delta MiB (job 112) | Warm-up s |
| --- | --- | --- | --- | --- | --- | --- |
| dev_fresh_dev (EN) | 2.69 | 335 of 1,695 | 410 / 663 / 866 | 1,073 | 8,482 (8,832) | 54.6 |
| stt_es_fleurs_dev | 2.79 | 20 of 408 | 258 / 380 / 457 | 538 | 5,568 (5,648) | 43.8 |
| stt_es_common_voice_dev | 1.80 | 21 of 1,000 | 205 / 251 / 309 | 493 | 5,148 (6,513) | 36.3 |

WER of the unpadded compile arm (job 112): 2.66, 2.79, 1.83. The padding
changes 20 % of the EN hyps and 2 to 5 % of the ES hyps. The WER stays within
0.02 pp of Cohere default on all three sets (EN 2.69 against 2.67; FLEURS 2.79
against 2.77; CV 1.80 against 1.82).

Stalls. No clip took more than 1.5 s in the offline pass or the b1 pass. Job 112
had offline stalls up to 9,095 ms (EN), 3,802 ms (CV) and 3,835 ms (FLEURS).

Cold start (fresh process, 300 clips, summaries `cohere_bk_cold_20261219`):

| Set | p50 | p95 | max | Clips > 1.5 s | b1 VRAM delta MiB | Warm-up s |
| --- | --- | --- | --- | --- | --- | --- |
| dev_fresh_dev (EN) | 377 | 528 | 764 | 0 | 5,348 | 38.5 |
| stt_es_fleurs_dev | 265 | 385 | 484 | 0 | 5,205 | 36.6 |
| stt_es_common_voice_dev | 240 | 327 | 367 | 0 | 4,938 | 37.4 |

Compare job 116 (unpadded compile, cold): max 3,325 to 4,164 ms and one stall
per set; VRAM delta 5,147 to 5,272 MiB. The cold stall is gone. The cold VRAM
delta is about the same. The in-process VRAM delta is lower than job 112 on all
three sets, but it is still 8,482 MiB on EN (section 6).

## 2. Cohere 2B decoder LoRA r16e1 (jobs 118 to 121)

Arm: LoRA on the decoder, rank 16, alpha 32, learning rate 1e-4, one epoch
(2,125 steps of batch 4 x 8 accumulation = 32 clips). Training text comes from
Deepgram segments of the registry train sermons (305 sermons, 67,993 clips,
204.28 h; 1 sermon excluded; 2,278 validation clips from 9 validation
sermons). Manifest and log:
`/mnt/e/data/train_runs/cohere_lora_r16e1_20261219/{manifest.json,train_log.jsonl}`.

| Job | What | Result |
| --- | --- | --- |
| 118 | Smoke, code `51ac775` (#348) | FAIL. `model.train()` fetched hub kernels (`kernels-community/rotary`) and Hugging Face returned 429 (1000 requests per 5 minutes). |
| 119 | Smoke, code `5b419ef` (#349, recipe turns off hub kernels) | 50 steps, 4.1 s per step, 5.29 GiB peak reserved, val loss 0.20899 at step 50. A stride-20 screen (85 clips) ran. Not a screen result. |
| 120 | Training, `5b419ef`, then the 3 dev sets at batch 8 | 2,125 steps, 5.6 GiB peak reserved. Val loss 0.1216 (step 250) down to 0.10364 (step 2125). The final step is the adapter. No checkpoint was picked on dev. |
| 121 | `34f7ac5` (#350: cohere adapter has no hub kernels); b1 pass; identity | b1 p50 / p95: EN 1,279 / 1,754; FLEURS 831 / 1,610; CV 446 / 703 (no compile; Cohere default 1,415 / 2,201; 855 / 1,513; 517 / 772). Identity is in section 4. |

### Verdict

The verdict comes from the current re-gate (job 126, folder
`regate_termfix2_20261220`, rows `default__cohere-lora__*` and
`live__cohere-lora__*`). Control for the default rows is Cohere 2B default.

| Set | WER lora / default % | Delta pp (95 % CI) | Verdict vs default | Verdict vs live |
| --- | --- | --- | --- | --- |
| dev_fresh_dev (EN) | 2.84 / 2.67 | -0.18 (-0.27 to -0.07) | pass | pass |
| stt_es_fleurs_dev | 3.03 / 2.77 | -0.27 (-0.68 to 0.07) | fail | pass |
| stt_es_common_voice_dev | 1.91 / 1.82 | -0.09 (-0.21 to 0.03) | no-promotion | pass |

The LoRA arm is REJECTED against Cohere default. It fails the WER guardrail on
ES FLEURS (bound +0.0060, limit +0.0050). On EN, WER is worse than default (-0.18
pp, significant) but inside the guardrail. It has no claim against default on
any set. EN differences below about 3 % are inside the silver-reference noise
([stt_sets_20261216.md](stt_sets_20261216.md)), so no EN WER gain or loss here
is a claim of quality. The LoRA arm still passes against the weaker live
control, as Cohere default does.

Correction. The jobs 120 and 121 gates (EN: `term accuracy: book` failed, bound
-0.0715) were an artifact of the key-only term metric. The metric counted
"first Peter" as a miss for "1 Peter". See
[DESIGN.md](DESIGN.md), "Correction 2026-12-20" and "Correction 2026-12-20 (2)"
(#351, #353). With the fixed metric, that failure is gone (job 126). The
files of jobs 120 and 121 are not edited. The rejection stands on the FLEURS
WER guardrail, not on terms.

Recipe defects to fix before any next STT training (from
`training/train_cohere_lora.py`, read on `main`):

1. `build_segments` drops low-confidence Deepgram segments (`min_conf` 0.85)
   BEFORE it merges neighbours. A merged clip can then hold speech that has
   no label.
2. Validation uses `val_rows[:200]` (`--val-max`). The rows are in sermon order,
   so the 200 rows probably come from one sermon (assumption: not checked in
   the log). The val loss is a weak signal.
3. There are no step checkpoints. Each evaluation overwrites `adapter/`.

## 3. compile_mode=default, no CUDA graphs (job 122)

Arm: static cache + compile with `compile_mode=default`, no padding. Code
`34f7ac5`. EN in one process (folder `cohere_cdef_20261219`); ES cold, 300
clips (folder `cohere_cdef_cold_20261219`). Not a gate.

| Set | Pass | p50 / p95 / max | Clips > 1.5 s | b1 VRAM delta MiB |
| --- | --- | --- | --- | --- |
| dev_fresh_dev (EN) | in process, b1 n=100 | 635 / 927 / 1,231 | 0 | 4,720 |
| dev_fresh_dev (EN) | offline, 1,695 clips | max 13,435 | 2 | run delta 4,816 |
| stt_es_fleurs_dev | cold | 384 / 620 / 3,570 | 1 | 4,887 |
| stt_es_common_voice_dev | cold | 294 / 427 / 3,252 | 1 | 4,599 |

Memory is flat (4,599 to 4,887 MiB, about the same as the default arm in job 116). The
price: p95 on ES is 1.3 to 1.6 times that of reduce-overhead cold (FLEURS and
CV: job 116 437 and 313 ms; job 117 385 and 327 ms) and there are first-compile stalls (up to
13.4 s offline on EN). Identity against job 112 (reduce-overhead): 0 of 1,695
hyps differ. `compile_mode` changes speed and memory only.

## 4. A/A control for #350 (job 123)

#350 turns hub kernels off in the Cohere adapter (`use_kernels` off). Check: the
code before #350 (`5b419ef`), same 85 rows (stride 20), batch 8.

| Pair | Hyps that differ |
| --- | --- |
| before #350 (job 123) against after #350 (job 121) | 0 of 85 |
| before #350 against `fair_20261217` | 2 of 85 |
| after #350 against `fair_20261217` | 2 of 85 |

#350 is output-identical on these rows. The 2 differences against
`fair_20261217` are the same size on both sides. The reference run used stride
1 (all rows), so batch 8 had different neighbours; this is probably a batch
composition effect (assumption: not tested at stride 1).

## 5. STT re-gates with the term-metric fixes (jobs 124 and 126)

Job 124 (folder `regate_termfix_20261220`) used the #351 rule. That rule
credited translation synonyms (for example, "fellowship" counted for
"communion"). It is SUPERSEDED. It differed from job 126 on one gate only: EN
`cohere-bk` failed on `term accuracy: sacrament` in job 124, and passes in job 126.

Job 126 (folder `regate_termfix2_20261220`, #353) is the current result. Each
term counts on its own. Only orthographic variants of a term count. Same hyps as
the first gates, except that the compile arms use their cold summaries. Control
`live` is `w16-ct2-live`; control `cohere-default` is Cohere 2B at batch 8
(`fair_20261217`). `cohere` is Cohere 2B default. `cohere-sc` is static cache +
compile (job 112 hyps). `cohere-bk` is the bucket arm (job 117).

| System | Set | Control | Verdict | WER system / control % | Claims holding |
| --- | --- | --- | --- | --- | --- |
| cohere | EN | live | pass | 2.67 / 3.69 | WER gain; term gain (all, doctrine) |
| cohere-nano | EN | live | fail | 3.96 / 3.69 | none |
| parakeet-v3 | EN | live | fail | 5.07 / 3.69 | none |
| canary-v2 | EN | live | fail | 7.4 / 3.69 | none |
| cohere-sc | EN | live | pass | 2.66 / 3.69 | WER gain; term gain (all, doctrine) |
| cohere-bk | EN | live | pass | 2.69 / 3.69 | WER gain; term gain (all) |
| cohere-lora | EN | live | pass | 2.84 / 3.69 | WER gain; term gain (all, doctrine) |
| cohere-sc | EN | cohere-default | pass | 2.66 / 2.67 | latency p95 gain 75% (report-only) |
| cohere-bk | EN | cohere-default | pass | 2.69 / 2.67 | latency p95 gain 76% (report-only) |
| cohere-lora | EN | cohere-default | pass | 2.84 / 2.67 | latency p95 gain 20% (report-only) |
| cohere | ES FLEURS | live | pass | 2.77 / 4.49 | WER gain |
| cohere-nano | ES FLEURS | live | pass | 3.45 / 4.49 | WER gain |
| parakeet-v3 | ES FLEURS | live | pass | 4.36 / 4.49 | latency p95 gain 26% (report-only) |
| canary-v2 | ES FLEURS | live | pass | 4.02 / 4.49 | WER gain |
| cohere-sc | ES FLEURS | live | pass | 2.79 / 4.49 | WER gain |
| cohere-bk | ES FLEURS | live | pass | 2.79 / 4.49 | WER gain; latency p95 gain 23% (report-only) |
| cohere-lora | ES FLEURS | live | pass | 3.03 / 4.49 | WER gain |
| cohere-sc | ES FLEURS | cohere-default | pass | 2.79 / 2.77 | latency p95 gain 71% (report-only) |
| cohere-bk | ES FLEURS | cohere-default | pass | 2.79 / 2.77 | latency p95 gain 75% (report-only) |
| cohere-lora | ES FLEURS | cohere-default | fail | 3.03 / 2.77 | none |
| cohere | ES CV | live | pass | 1.82 / 4.6 | WER gain |
| cohere-nano | ES CV | live | fail | 3.05 / 4.6 | WER gain |
| parakeet-v3 | ES CV | live | pass | 3.13 / 4.6 | WER gain; latency p95 gain 40% (report-only) |
| canary-v2 | ES CV | live | pass | 3.63 / 4.6 | WER gain |
| cohere-sc | ES CV | live | pass | 1.83 / 4.6 | WER gain |
| cohere-bk | ES CV | live | pass | 1.8 / 4.6 | WER gain |
| cohere-lora | ES CV | live | pass | 1.91 / 4.6 | WER gain |
| cohere-sc | ES CV | cohere-default | pass | 1.83 / 1.82 | latency p95 gain 59% (report-only) |
| cohere-bk | ES CV | cohere-default | pass | 1.8 / 1.82 | latency p95 gain 58% (report-only) |
| cohere-lora | ES CV | cohere-default | no-promotion | 1.91 / 1.82 | none |

Failed guardrails:

- cohere-nano EN (live): `wer` bound +0.0084, limit +0.0050.
- parakeet-v3 EN (live): `wer` +0.0174; `term accuracy: all` -0.0415 and `doctrine` -0.0399 (limit -0.0200).
- canary-v2 EN (live): `wer` +0.0478; `term accuracy: all` -0.0551 and `book` -0.0314.
- cohere-nano ES CV (live): `term accuracy: all` -0.0667 and `other` -0.3750.
- cohere-lora ES FLEURS (default): `wer` +0.0060, limit +0.0050.

Reading:

- The EN WER differences for Cohere against live (1.0 pp) are inside the silver-reference
  noise rule of [stt_sets_20261216.md](stt_sets_20261216.md): EN WER differences under
  about 3 % are noise. Do not present an EN WER gain as a claim of quality.
- The `cohere-sc`, `cohere-bk` and `cohere-lora` rows against `cohere-default`
  show no WER claim, only a report-only latency claim.
- Caveat on latency: cold system summaries (`cohere-sc`, `cohere-bk`) use
  n=300 clips. The live and Cohere default control summaries use n=100. The
  `cohere-lora` summary is the b1 pass of job 121 (n=100, no compile). So the
  p95 percentages are not like for like. Latency claims are report-only until
  the gate policy is decided (`evals/tiers.py` has no latency budget).

## 6. reuse_cache (jobs 125 and 127)

Arm: bucket arm + `reuse_cache=true` (#352). One static cache per input shape,
reset between calls. Question: do CUDA-graph re-captures and the VRAM growth
go away? Diagnostic, not a gate.

Job 125 (code `1e47f10`) FAILED. The cache reset ran outside inference mode
("Inplace update to inference tensor outside InferenceMode"), in the latency
pass for EN and for both ES cold runs. No results. The failed folders keep the
suffix `_failed_inferencemode`. #354 fixes it.

Job 127 (code `9f88c6c`, #354). EN in one process with
`TORCH_LOGS=cudagraphs` (folder `cohere_reuse_20261220`); ES cold, 300 clips
(folder `cohere_reuse_cold_20261220`).

- CUDA-graph recordings in `torch_logs.txt`: 30. This equals the 30 warm-up
  buckets, so there are no re-captures.
- Identity against `cohere_bk_20261219` (same padding): 0 of 1,695 hyps differ.

| Set | Pass | p50 / p95 / max | Clips > 1.5 s | b1 VRAM delta MiB | Same, job 117 |
| --- | --- | --- | --- | --- | --- |
| dev_fresh_dev (EN) | in process, b1 n=100 | 372 / 528 / 583 | 0 | 5,256 (run 5,356) | 8,482 (410 / 663 / 866) |
| dev_fresh_dev (EN) | offline | max 610 | 0 | - | max 1,073 |
| stt_es_fleurs_dev | cold | 283 / 418 / 570 | 0 | 5,423 | 5,205 (265 / 385 / 484) |
| stt_es_common_voice_dev | cold | 200 / 285 / 368 | 0 | 5,126 (run 5,150) | 4,938 (240 / 327 / 367) |

The in-process EN VRAM delta falls from 8,482 to 5,256 MiB, which is the same
range as the cold values. The memory growth with the number of clips is gone. The
cold ES values are not clearly different from job 117 (FLEURS is a little
slower, CV a little faster; one run each, no test). Warm-up is 37.1 s (EN) and
39.3 s (ES, both sets).

## 7. Open questions for Willem

1. STT latency budget and memory tolerance. The gate cannot fail or claim on
   latency or memory now. Cohere 2B with buckets and reuse_cache is about 5,126 to
   5,423 MiB of b1 VRAM delta against 1,127 MiB for the live control (stt_live_regate_20261219.md,
   section 1), with p95 285 to 528 ms. What budget and what memory tolerance
   decide a latency-only claim?
2. Do you want Cohere wired as an opt-in STT engine for a CUDA live replay? The
   screens are all offline and b1. No live-pipeline run has used it.

## Sources

- Jobs: `/mnt/e/logs/gpu_queue/{117..127}.log` and `.cmd`.
- Screens: `cohere_bk_20261219`, `cohere_bk_cold_20261219`, `cohere_cdef_20261219`,
  `cohere_cdef_cold_20261219`, `cohere_identity_pre350_20261219`,
  `cohere_identity_nokern_20261219`, `cohere_lora_r16e1_20261219`,
  `cohere_lora_r16e1_b1_20261219`, `cohere_reuse_20261220`,
  `cohere_reuse_cold_20261220`, `regate_termfix_20261220`,
  `regate_termfix2_20261220` (all under `/mnt/e/data/stt_screen/`).
- Training: `/mnt/e/data/train_runs/cohere_lora_r16e1_20261219/`.
