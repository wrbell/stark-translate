# Cohere 2B speed options and Silero endpointing (2026-12-19)

This board records the Cohere Transcribe 2B speed screens (jobs 109, 110, 112,
115, 116) and the Silero VAD endpointing screen (job 114). It changes no
default. The numbers come from the files named under each table. WER delta is
control minus system, in percentage points (pp); a positive delta means the
system has fewer errors. Latency is batch 1 (b1), in ms.

## 1. Speed options, identity check (jobs 109, 110)

Set: `dev_fresh_dev` (EN), stride 5, n = 339. Options from #341. Logs:
`/mnt/e/logs/gpu_queue/109.log`, `110.log`. Output:
`/mnt/e/data/stt_screen/cohere_speed_20261219/<arm>/`.

| Arm | b1 p50 | b1 p95 | Hyps that differ from default (of 339) |
| --- | --- | --- | --- |
| default (job 109) | 1,462 | 2,181 | - |
| attn sdpa | - | 1,925 | 0 |
| static cache | - | 2,021 | 8 |
| static cache + compile (reduce-overhead) | 355 | 573 | 10 |

Static cache + compile is not output-identical, so it is a new arm and got its
own quality screen (section 2).

## 2. Static cache + compile, full dev sets (job 112)

Batch 1, full dev sets. Output: `/mnt/e/data/stt_screen/cohere_sc_20261219/`.
Gates: `/mnt/e/data/stt_screen/w16live_20261219/regate_cohere_sc/{vs_live,vs_default}__<set>/report.json`.
Control for `vs_live`: `w16-ct2-live` (VRAM schema 5, board
`stt_live_regate_20261219.md`). Control for `vs_default`: Cohere 2B without
options (`fair_20261217/cohere`, summaries `b1vram5_20261219/cohere`).

| Set | WER % | WER live % | Delta vs live pp (95 % CI) | vs_live verdict | WER default % | vs_default verdict | b1 p50 / p95 | b1 VRAM delta MiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| dev_fresh_dev (EN) | 2.66 | 3.69 | 1.03 (0.81 to 1.32) | pass | 2.67 | pass | 391 / 610 | 8,832 |
| stt_es_fleurs_dev | 2.79 | 4.49 | 1.71 (1.15 to 2.35) | pass | 2.77 | pass | 269 / 409 | 5,648 |
| stt_es_common_voice_dev | 1.83 | 4.60 | 2.77 (2.33 to 3.22) | pass | 1.82 | pass | 214 / 300 | 6,513 |

Claims that hold against the live control: WER on all three sets; term
accuracy on EN (classes all, book, doctrine); latency p95 on FLEURS (18 %) and
Common Voice (15 %). The compile option costs no measurable WER against the
default (deltas -0.02 to 0.01 pp).

Caveats:

1. The b1 latency pass ran after the offline pass in the same process, so all
   input shapes were already compiled. Section 4 repeats it from a cold start.
2. The gate has no memory guard on a latency claim. The b1 VRAM delta is 5 to 8
   times the live control (1,127 MiB). The memory tolerance is an open
   question for Willem.
3. The offline pass had stalls over 1.5 s on clip 1 of each set (3.8 to 4.3 s)
   and on EN clips 636 and 725 (7.9 s and 9.1 s).

## 3. Recompile diagnostic (job 115)

Job 112's EN run again with `TORCH_LOGS=recompiles,cudagraphs`; not a gate.
Output: `/mnt/e/data/stt_screen/cohere_sc_diag_20261219/` (`torch_logs.txt`).

- One dynamo recompile: the cross-attention cache length changed (331 to 307);
  after it the function is dynamic.
- 248 CUDA-graph trees, one per encoder length (symint keys 126 to 376). This
  explains why VRAM grows with the number of clips: 8,276 MiB delta on this run.
- The 7.9 s and 9.1 s stalls did not occur again (clip 636: 318 ms, clip 725:
  520 ms). Only clip 1 stalled (4,153 ms).
- Hyps are identical to job 112 (0 of 1,695 differ).

## 4. Cold-start latency (job 116)

A fresh process per set, latency pass only (`--no-offline`): two untimed runs
of the first clip, then 300 clips (seed 0). Not a gate. Output:
`/mnt/e/data/stt_screen/cohere_cold_20261219/{compile,default}/`.

| Set | Arm | p50 | p95 | max | Clips > 1.5 s | b1 VRAM delta MiB |
| --- | --- | --- | --- | --- | --- | --- |
| dev_fresh_dev (EN) | compile | 387 | 557 | 4,164 | 1 | 5,271 |
| dev_fresh_dev (EN) | default | 1,325 | 2,141 | 2,803 | 100 | 4,809 |
| stt_es_fleurs_dev | compile | 289 | 437 | 4,155 | 1 | 5,272 |
| stt_es_fleurs_dev | default | 819 | 1,519 | 2,214 | 17 | 4,871 |
| stt_es_common_voice_dev | compile | 213 | 313 | 3,325 | 1 | 5,147 |
| stt_es_common_voice_dev | default | 475 | 759 | 900 | 0 | 4,610 |

The one compile stall is always the second timed clip (the recompile to
dynamic shapes). The speed-up holds from a cold start. The open problem is
graph memory that grows with each new input length. Job 117 screens a fix:
pad each clip to a 1 s bucket and capture the 30 buckets at load (#346). The
padding changes the model input, so job 117 is a new arm with its own quality
gates.

## 5. Silero VAD endpointing (job 114)

CPU screen (`evals/endpoint_screen.py`, #343 and #344) with the live end rule:
threshold, 0.5 s silence, 0.7 s minimum buffer, 8 s force cut, and VAD state
resets at start, silence end, short-silence discard and hard force cut. Music
hold, operator pause, capture error and early-clause cut are not modelled.
Truth: Deepgram word timings of the 14 dev sermons that have them. Paired
bootstrap by sermon against 6.2.1 at 0.3. Output:
`/mnt/e/data/eval_v2/runs/endpoint_v2_20261219/report.json`. Job 111 (before
the #344 fix) is superseded.

| Arm | Missed rate | Spurious / min | Extra / min | Early-end rate | On-time delay p50 / p95 s |
| --- | --- | --- | --- | --- | --- |
| 6.2.1 @ 0.3 (live) | 0.118 | 5.62 | 0.36 | 0.662 | 0.595 / 0.917 |
| 6.3 @ 0.3 | 0.122 | 5.90 | 2.22 | 0.683 | 0.582 / 0.959 |
| 6.2.1 @ 0.4 | 0.110 | 5.74 | 0.31 | 0.675 | 0.587 / 0.903 |
| 6.3 @ 0.4 | 0.109 | 6.07 | 2.20 | 0.697 | 0.574 / 0.921 |

Paired against 6.2.1 at 0.3: 6.3 at 0.3 has more spurious ends (+0.29 / min),
more extra ends (+1.50 / min) and more early ends (+1.9 pp), all significant;
its delay mean is 21 ms lower (significant), and its missed rate is not
significantly different. 6.2.1 at 0.4 misses 1.0 pp fewer pauses and has
0.12 / min more spurious ends (both significant). At a matched missed rate
(0.110 and 0.109), 6.3 gives about 7 times the extra ends of 6.2.1.

Result: Silero 6.3 is not adopted, and the lane is closed. The early-end rate
is not explained by force cuts (1,456 force cuts against 2,740 early ends for
6.2.1 at 0.3). A later endpoint run should report the quantiles of all delays,
not only the on-time ones.
