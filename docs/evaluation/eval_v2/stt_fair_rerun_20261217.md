# STT screen, fair rerun (2026-12-17)

This board replaces the speed claims of the 2026-12-16 STT screen. That screen
scored every 5th clip and measured candidate latency as batch time divided by
8, while the W16 control ran one clip at a time. The quality numbers of that
screen stay valid for their subset; its latency numbers must not be quoted.

## Method

- Harness: `scripts/cuda/rerun_stt_fair.sh` (PR #268), code at `a225bf6`.
  Queue job 44, `/mnt/e/logs/gpu_queue/44.log`, 14:21–16:00.
- Sets: the full dev sets. EN `dev_fresh` dev (1,695 clips), ES FLEURS dev
  (408), ES Common Voice dev (1,000).
- Control: W16 CT2 (`adapters/whisper_turbo_ct2/active`), int8_float16, beam 5.
  Candidates: Cohere Transcribe 2.0 and Cohere Transcribe 2.0 Nano (pinned in
  `models.lock.json`), greedy (beam 1).
- Quality pass: batch 8 for the candidates. Latency pass: batch 1, one clip at a
  time after two warm-up runs, on the same seeded 100 clips for every model.
- Gate: `evals/gate.py` after PRs #270 and #272. WER guardrail: the one-sided
  95 % upper bound of the normalized-WER delta ≤ +0.5 pp (DESIGN addendum
  2026-12-17). Term recall guardrail: lower bound ≥ −2 pp per class.
- Outputs: `/mnt/e/data/stt_screen/fair_20261217/` (`<model>/*.summary.json`,
  `*.latency_b1.jsonl`, `scores/<tag>/report.json`).

## Quality

Normalized WER; the bound is the one-sided 95 % upper bound of the delta
(candidate − control, percentage points).

| Model | Set | n | WER | W16 WER | Δ upper bound | Gate |
| --- | --- | --- | --- | --- | --- | --- |
| Cohere 2.0 | EN dev_fresh | 1,695 | 3.51 % | 5.17 % | −1.29 | pass |
| Cohere 2.0 | ES FLEURS | 408 | 3.05 % | 4.93 % | −1.31 | pass |
| Cohere 2.0 | ES Common Voice | 1,000 | 1.91 % | 4.70 % | −2.40 | pass |
| Cohere Nano | EN dev_fresh | 1,695 | 6.69 % | 5.17 % | +2.84 | fail (WER) |
| Cohere Nano | ES FLEURS | 408 | 3.78 % | 4.93 % | −0.71 | pass |
| Cohere Nano | ES Common Voice | 1,000 | 3.04 % | 4.70 % | −1.29 | fail (terms: other, all) |

Cohere 2.0 holds every term-recall class on EN (n = 1,183 term
occurrences; name class lower bound −1.07 pp, n = 292). The ES term
classes are small (n ≤ 17), so their bounds are wide.

## Latency and memory (batch 1, 100 clips)

| Model | Set | p50 | p95 | RTF | Peak VRAM |
| --- | --- | --- | --- | --- | --- |
| W16 CT2 | EN dev_fresh | 673 ms | 1,047 ms | 0.032 | 1,385 MiB |
| Cohere 2.0 | EN dev_fresh | 1,471 ms | 2,265 ms | 0.065 | 7,224 MiB |
| Cohere Nano | EN dev_fresh | 1,099 ms | 1,668 ms | 0.048 | 3,764 MiB |
| W16 CT2 | ES FLEURS | 484 ms | 735 ms | 0.042 | 1,352 MiB |
| Cohere 2.0 | ES FLEURS | 1,075 ms | 2,108 ms | 0.094 | 7,182 MiB |
| Cohere Nano | ES FLEURS | 514 ms | 953 ms | 0.044 | 3,768 MiB |
| W16 CT2 | ES Common Voice | 361 ms | 424 ms | 0.057 | 1,384 MiB |
| Cohere 2.0 | ES Common Voice | 453 ms | 662 ms | 0.073 | 6,020 MiB |
| Cohere Nano | ES Common Voice | 249 ms | 348 ms | 0.039 | 2,614 MiB |

Peak VRAM is the device peak sampled with nvidia-smi during the whole run.

## Reading

- Cohere 2.0 is the only candidate that passes the quality gate on all three
  sets. At batch 1 it is about 2× slower than W16 (EN p50 1,471 vs 673 ms) and
  needs about 5× the VRAM.
- The gate verdicts above are quality-only: no tier has a latency or memory
  budget in `evals/tiers.py` yet. No default changes on this board.
- Cohere Nano is not a W16 replacement on English.

Next: a live replay of Cohere 2.0 in the CUDA pipeline (final latency p95 with
VAD chunking, not isolated clips), and per-tier budgets for the gate.

## Correction 2026-12-17 (evening)

The peak VRAM column is the peak of the whole run. For Cohere 2.0 and Cohere Nano
that includes the batch-8 quality pass. W16 CT2 decodes one clip per call in
both passes. The column therefore does not show the batch-1 footprint, and the
"about 5× the VRAM" reading above compares unlike runs. The batch-1 VRAM was not
measured in this run; the latency and WER numbers are not affected.
