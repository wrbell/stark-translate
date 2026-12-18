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
