# STT: NeMo dev screen and corpus-WER re-gates (2026-12-18)

State: evidence only. No default changes. This file adds to
[stt_fair_rerun_20261217.md](stt_fair_rerun_20261217.md). The older files are
not edited.

## NeMo crash repro (queue jobs 69 and 70)

- Harness: `scripts/cuda/nemo_cudnn_repro.sh` (PRs #292, #294), one clip per
  run. Outputs: `/mnt/e/data/stt_screen/nemo_repro_20261218/<model>__<mode>.json`.
- Job 69: cuDNN on and cuDNN off, NeMo's own allocator setting
  (expandable segments on). All 4 runs: `status: error`.
- Job 70: cuDNN on, expandable segments off. Both runs: `status: ok`.
- Result: the "CUDA driver error: unknown error" comes from expandable segments
  on this WSL2 driver, not from cuDNN. PR #295 keeps expandable segments off for
  NeMo candidates on CUDA.

## NeMo dev screen (queue jobs 72, 74, 76)

- Harness: `scripts/cuda/run_stt_screens.sh`, batch 8 for quality, batch 1 on
  the same seeded 100 clips for latency. Control: W16 CT2 from
  [stt_fair_rerun_20261217.md](stt_fair_rerun_20261217.md)
  (`/mnt/e/data/stt_screen/fair_20261217/w16-ct2`).
- Job 72 wrote 5 of 6 runs to `/mnt/e/data/stt_screen/nemo_fair_20261218/`.
  Parakeet v3 on ES Common Voice stopped with "CUDA error: an illegal memory
  access was encountered". Job 74 (same settings) stopped with the same error.
- PR #300 turns off CUDA graphs in the NeMo decoder. Job 76 then completed
  Parakeet v3 on ES Common Voice (n = 1,000) in
  `/mnt/e/data/stt_screen/nemo_cv_retry2_20261218/` at `2718946`.
- Job 72 runs carry three code SHAs, because the main checkout was pulled while
  the job ran: canary-v2 at `07ce1cc`, parakeet-v3 EN at `58249c1`, parakeet-v3
  FLEURS at `e2bc124`. The commits between them change docs,
  `models.lock.json`, `ci_local.sh`, an MT script and the gate, not the NeMo
  candidate code. All three run with CUDA graphs on (before #300).

## Corpus-WER re-gates (queue job 78)

- `evals.run --tier screen --task stt` on `main` at `01ad52c` (after #300
  whole-run VRAM and #302 corpus WER with a ratio bootstrap, 2,000 resamples,
  grouped). CPU only. Outputs: `<run>/scores_corpus/<tag>/report.json`; the
  older `scores/` folders are kept.
- WER below is corpus normalized WER (errors / reference words). The CI is the
  95 % CI of control − candidate in percentage points: positive is better.
- The W16 numbers differ from the 2026-12-17 board (5.17 % EN), which used the
  mean of per-clip WER.

| Model | Set | n | WER | W16 WER | Δ [95 % CI] | Gate | Failing guardrails |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Cohere 2.0 | EN dev_fresh | 1,695 | 2.67 % | 3.81 % | +1.14 [+0.92, +1.40] | pass | - |
| Cohere 2.0 | ES FLEURS | 408 | 2.77 % | 4.81 % | +2.05 [+1.42, +2.73] | pass | - |
| Cohere 2.0 | ES Common Voice | 1,000 | 1.82 % | 4.45 % | +2.63 [+2.22, +3.04] | pass | - |
| Cohere Nano | EN dev_fresh | 1,695 | 3.96 % | 3.81 % | −0.15 [−0.82, +0.35] | fail | wer |
| Cohere Nano | ES FLEURS | 408 | 3.45 % | 4.81 % | +1.36 [+0.85, +1.97] | pass | - |
| Cohere Nano | ES Common Voice | 1,000 | 3.05 % | 4.45 % | +1.40 [+1.01, +1.79] | fail | term accuracy: all, other |
| Canary 1B v2 | EN dev_fresh | 1,695 | 7.40 % | 3.81 % | −3.59 [−4.97, −2.50] | fail | wer, term accuracy |
| Canary 1B v2 | ES FLEURS | 408 | 4.02 % | 4.81 % | +0.79 [+0.33, +1.25] | pass | - |
| Canary 1B v2 | ES Common Voice | 1,000 | 3.63 % | 4.45 % | +0.82 [+0.40, +1.24] | pass | - |
| Parakeet TDT v3 | EN dev_fresh | 1,695 | 5.07 % | 3.81 % | −1.26 [−1.76, −0.85] | fail | wer, term accuracy |
| Parakeet TDT v3 | ES FLEURS | 408 | 4.36 % | 4.81 % | +0.45 [−0.03, +0.93] | pass | - |
| Parakeet TDT v3 | ES Common Voice | 1,000 | 3.13 % | 4.45 % | +1.32 [+0.90, +1.77] | pass | - |

Every verdict is the same as under the per-clip mean. Parakeet v3 on FLEURS
passes on the one-sided WER claim; its two-sided CI touches zero.

## Latency and memory (batch 1, 100 clips)

| Model | Set | p50 | p95 | RTF | Peak VRAM (whole run) |
| --- | --- | --- | --- | --- | --- |
| W16 CT2 | EN dev_fresh | 673 ms | 1,047 ms | 0.032 | 1,385 MiB |
| Canary 1B v2 | EN dev_fresh | 1,153 ms | 1,861 ms | 0.052 | 12,922 MiB |
| Parakeet TDT v3 | EN dev_fresh | 259 ms | 341 ms | 0.014 | 8,297 MiB |
| W16 CT2 | ES FLEURS | 484 ms | 735 ms | 0.042 | 1,352 MiB |
| Canary 1B v2 | ES FLEURS | 636 ms | 1,106 ms | 0.057 | 14,304 MiB |
| Parakeet TDT v3 | ES FLEURS | 163 ms | 208 ms | 0.017 | 6,761 MiB |
| W16 CT2 | ES Common Voice | 361 ms | 424 ms | 0.057 | 1,384 MiB |
| Canary 1B v2 | ES Common Voice | 401 ms | 596 ms | 0.064 | 12,876 MiB |
| Parakeet TDT v3 | ES Common Voice | 191 ms | 238 ms | 0.030 | 7,895 MiB |

Cohere rows: see [stt_fair_rerun_20261217.md](stt_fair_rerun_20261217.md).
Peak VRAM includes the batch-8 quality pass for the candidates and is not the
batch-1 footprint (same limit as the 2026-12-17 correction).

## Reading

- Cohere 2.0 is still the only candidate that passes on the EN sermon dev set,
  now on corpus WER. Its cost is latency (EN p95 2,265 ms vs 1,047 ms) and
  memory.
- Parakeet v3 and Canary pass only on the two read-speech ES sets. Parakeet v3
  is the fastest model on every set.
- These are dev splits. A default change needs a declared screen on the test
  split, an engine backend in `engines/`, and a live replay with VAD chunking.

## Addendum 2026-12-18 (night): batch-1 VRAM and the `scores_b1` re-gate

Job 80 (`/mnt/e/logs/gpu_queue/80.log`, main at `f4e8543`, 5,129 s) ran a
batch-1 latency pass only (`--no-offline`, 100 clips, one sampler thread
after #310) for five models on the three dev sets. Summaries are in
`/mnt/e/data/stt_screen/b1vram2_20261218/<model>/`. Then it re-gated every pair
with `--system-summary` and `--control-summary` (#311) into
`<run>/scores_b1/<tag>/`. The quality inputs (transcripts) did not change.

### Batch-1 footprint and latency

VRAM is `latency_b1.vram.delta_mib`: the peak during the batch-1 pass minus
the pre-load baseline (#307). `batch1_valid` was true for all 15 summaries.

| Model | Set | p50 | p95 | VRAM delta | Samples |
| --- | --- | --- | --- | --- | --- |
| W16 CT2 | EN dev_fresh | 750 ms | 1,100 ms | 1,127 MiB | 231 |
| W16 CT2 | ES FLEURS | 508 ms | 759 ms | 1,127 MiB | 158 |
| W16 CT2 | ES Common Voice | 381 ms | 430 ms | 1,127 MiB | 112 |
| Cohere 2B | EN dev_fresh | 1,657 ms | 2,500 ms | 4,711 MiB | 463 |
| Cohere 2B | ES FLEURS | 884 ms | 1,756 ms | 4,737 MiB | 298 |
| Cohere 2B | ES Common Voice | 474 ms | 677 ms | 4,587 MiB | 147 |
| Cohere Nano | EN dev_fresh | 857 ms | 1,258 ms | 1,273 MiB | 256 |
| Cohere Nano | ES FLEURS | 517 ms | 940 ms | 1,271 MiB | 178 |
| Cohere Nano | ES Common Voice | 269 ms | 488 ms | 1,123 MiB | 95 |
| Canary 1B v2 | EN dev_fresh | 1,159 ms | 1,659 ms | 10,295 MiB | 180 |
| Canary 1B v2 | ES FLEURS | 651 ms | 1,166 ms | 10,293 MiB | 153 |
| Canary 1B v2 | ES Common Voice | 363 ms | 548 ms | 9,945 MiB | 99 |
| Parakeet TDT v3 | EN dev_fresh | 383 ms | 528 ms | 5,315 MiB | 11 |
| Parakeet TDT v3 | ES FLEURS | 240 ms | 366 ms | 5,405 MiB | 49 |
| Parakeet TDT v3 | ES Common Voice | 193 ms | 236 ms | 5,120 MiB | 64 |

### Gate verdicts

All 12 verdicts are the same as in `scores_corpus/` (table above). Two claim
changes, both from the Holm family (#305) and the batch-1 inputs:

- Parakeet v3, ES FLEURS: the WER claim does not hold after Holm
  (`p_family` 0.062). The pair still passes on the latency-or-memory claim.
- Cohere Nano, ES Common Voice: the latency-or-memory claim does not hold.
  The WER claim holds, so the pair still passes.

### Limits of this run

- **Parakeet sampler density.** At 0.2 s, a 100-clip pass of ~39 s (EN)
  must give about 190 samples. Parakeet EN has 11, FLEURS 49, CV 64. A
  failed or slow `nvidia-smi` poll is dropped with no count. The Parakeet
  peaks can be low. A fix lane (one `nvidia-smi -lms` child process, a
  count of failed polls, a density rule in `batch1_valid`) is open.
- **Mixed NeMo configuration.** The NeMo transcripts in
  `nemo_fair_20261218` came from job 72 with CUDA graphs on (the default
  before #300). Job 80 ran with CUDA graphs off. Parakeet p95 is 528 ms
  (EN) and 366 ms (FLEURS) here, against 341 ms and 208 ms in job 72. So
  the WER inputs and the latency/VRAM inputs of a NeMo gate come from two
  configurations. Only `nemo_cv_retry2_20261218` (Parakeet CV) has both
  with CUDA graphs off. A NeMo re-screen with CUDA graphs off is queued
  after the sampler fix.
- **Memory budget.** `peak_mem_mb` is checked against the whole 16 GB heavy
  budget for one component. Parakeet passes on a latency claim at about
  4.7x the W16 batch-1 footprint, and Canary passes at about 10 GB. A
  per-component budget is Willem's decision. Until then no STT default
  changes on these dev results.

## Correction 2026-12-18 (night)

The addendum above says that Cohere Nano on ES Common Voice "still passes"
in `scores_b1`. That is wrong. The verdict in
`/mnt/e/data/stt_screen/fair_20261217/scores_b1/cohere-nano__stt_es_common_voice_dev/report.json`
is `fail`, on the term guardrails `all` (bound −0.0667) and `other` (bound
−0.3750), the same as in `scores_corpus`. The WER claim holds and the
latency-or-memory claim does not, but a failed guardrail makes the verdict
fail. "All 12 verdicts are the same" is still correct. Found by the Carbon
review of 22:57.

## Correction 2026-12-19: NeMo batch-1 VRAM (queue jobs 84, 86, 88, 90)

The NeMo rows of the batch-1 table in the addendum above are too high. They
came from job 80 (`b1vram2_20261218`, VRAM_SCHEMA 3: a 0.2 s poll sampler
and batch-1 window marks keyed by time). Three later runs used VRAM_SCHEMA 4
(one `nvidia-smi -lms` child, a density rule, marks keyed by id; #316,
#322). All are `--latency-n 100` batch-1 passes on the dev sets.

| Model | Set | Job 80 (schema 3) | Schema 4 | Samples | Source |
| --- | --- | --- | --- | --- | --- |
| Parakeet TDT v3 | ES FLEURS | 5,405 MiB | 2,994 MiB | 162/178 | job 84 |
| Parakeet TDT v3 | ES FLEURS | 5,405 MiB | 2,980 MiB | 129/143 | job 88 (`--no-offline`) |
| Parakeet TDT v3 | ES Common Voice | 5,120 MiB | 2,802 MiB | 131/143 | job 84 |
| Parakeet TDT v3 | EN dev_fresh | 5,315 MiB | invalid (2,938) | 197/480 | job 84 |
| Canary 1B v2 | ES FLEURS | 10,293 MiB | 6,697 MiB | 588/645 | job 84 |
| Canary 1B v2 | ES FLEURS | 10,293 MiB | 6,706 MiB | 345/379 | job 88 (`--no-offline`) |
| Canary 1B v2 | ES Common Voice | 9,945 MiB | 6,570 MiB | 285/313 | job 84 |
| Canary 1B v2 | EN dev_fresh | 10,295 MiB | invalid (0 samples) | 0 | job 84 |
| Cohere 2B | EN / FLEURS / CV | 4,711 / 4,737 / 4,587 MiB | 4,710 / 4,736 / 4,586 MiB | dense | job 90 |
| Cohere Nano | EN / FLEURS / CV | 1,273 / 1,271 / 1,123 MiB | 1,272 / 1,270 / 1,122 MiB | dense | job 90 |
| W16 CT2 | EN / FLEURS / CV | 1,127 MiB | 1,126 MiB | 340/375, 247/272, 183/201 | job 86 |

Sources: `/mnt/e/data/stt_screen/nemo_nograph_20261218/*/*.summary.json`
(job 84, CUDA graphs off, batch-8 pass first), `b1iso_20261219` (job 88),
`b1vram4_20261219` (job 90), `b1vram3_20261218` (job 86); logs
`/mnt/e/logs/gpu_queue/{84,86,88,90}.log`.

- Jobs 84 and 88 agree within 15 MiB with and without the batch-8 pass. The
  NeMo batch-1 footprint is about 2.8–3.0 GB (Parakeet) and 6.6–6.7 GB
  (Canary), not 5.1–5.4 GB and 9.9–10.3 GB.
- Cohere and W16 values are the same under both schemas. Only the NeMo
  windows changed. The cause is not isolated. Job 80 Canary had 153
  samples on FLEURS, so sample density alone does not explain it; the
  time-keyed marks (replaced in #322) are the likely cause.
- In job 84, Canary EN had no samples (the driver did not answer
  `nvidia-smi` during the stall of 23:14–23:51) and Parakeet EN had 197 of
  480 expected samples. Both fail the density rule.
- Job 90 latency is not clean: the nightly test suite ran on the CPU at the
  same time. Use its VRAM values only.

### NeMo verdicts with CUDA graphs off (`nemo_nograph_20261218/scores_b1`)

Job 86 re-gated the job 84 pairs against the W16 schema-4 summary. The
verdicts are the same as in `scores_corpus` and `scores_b1`:

| Model | EN dev_fresh | ES FLEURS | ES Common Voice |
| --- | --- | --- | --- |
| Parakeet TDT v3 | fail (WER, terms `all`, `doctrine`, `name`, `other`) | pass (latency claim) | pass (WER and latency claims) |
| Canary 1B v2 | fail (WER, terms `all`, `doctrine`, `name`, `other`) | pass (WER claim) | pass (WER claim) |

- Now the WER inputs and the latency/VRAM inputs of each NeMo pair come
  from one configuration (CUDA graphs off). This closes the "mixed NeMo
  configuration" limit above.
- The two EN pairs were re-gated before #322. Their `peak_mem_mb` input is
  the whole-run value (Parakeet 10,734 MiB, Canary 14,263 MiB), because
  batch 1 was invalid. Under #322 they have no memory input. Their WER and
  term guardrails fail on any memory value.
- The "memory budget" limit above stays open. With the corrected values,
  Parakeet passes on ES at about 2.5–2.7x the W16 batch-1 footprint, and Canary
  at about 6x. No STT default changes on these dev results.

## Correction 2026-12-19 (morning): cause of the high NeMo batch-1 values

The correction above (#323) says the time-keyed marks are "the likely
cause" of the high NeMo values in job 80. The summaries show a different
cause. After the NeMo load, the PyTorch caching allocator holds memory
(`latency_b1.vram.reserved_before_mib`): 4,878 MiB (Parakeet) and
9,830 MiB (Canary) in jobs 80 and 88 (in job 84, after the batch-8 pass, 9,102 and 14,078 MiB). Cohere 2B holds 4,400 MiB, about
its batch-1 footprint.

| Job | Model | Set | `reserved_before_mib` | Batch-1 delta |
| --- | --- | --- | --- | --- |
| 80 | Parakeet TDT v3 | ES FLEURS | 4,878 | 5,405 MiB |
| 80 | Canary 1B v2 | ES FLEURS | 9,830 | 10,293 MiB |
| 88 | Parakeet TDT v3 | ES FLEURS | 4,878 | 2,980 MiB |
| 88 | Canary 1B v2 | ES FLEURS | 9,830 | 6,706 MiB |

- In job 80 the batch-1 window still held the load-time memory, so the
  delta is about the load reservation plus the working memory. In job 88,
  `gc.collect()` before `empty_cache()` (#322) released it. In job 84 the
  batch-8 pass ran first and its end released it.
- So the load needs about 4.9 GB (Parakeet) and 9.8 GB (Canary) of free
  VRAM for a short time, and the steady batch-1 footprint is about 3.0 and
  6.7 GB. Both numbers are real. The gate's `peak_mem_mb` input uses only
  the batch-1 window, so it does not show the load peak.
- The whole-run `vram.delta_mib` of job 88 (`--no-offline`: load and batch
  1 only) is 4,976 and 9,926 MiB.

Sources: `latency_b1.vram` and `vram` blocks of the summaries in
`/mnt/e/data/stt_screen/{b1vram2_20261218,b1iso_20261219,nemo_nograph_20261218,b1vram4_20261219}`.
Found by the Carbon review of 02:58.
