# CUDA fault soaks, b10883 soak and controls, confidence bands (jobs 151-158) (2026-12-20)

This board records GPU-queue jobs 151 to 158. It changes no default. The
numbers come from the files named under each section. Job logs:
`/mnt/e/logs/gpu_queue/<job>.log`; scripts: `/mnt/e/tmp/gpu_queue/`. It
continues [soak_cacheram_20261220.md](soak_cacheram_20261220.md). Rounding:
this board copies each number as the source prints it. Where a number is
rounded to 1 decimal place, the text says so.

## 1. Setup

| Job | Arm | What it runs | Output |
| --- | --- | --- | --- |
| 151 | conf bands | W16 CT2 live arm on 1,695 EN dev clips | `/mnt/e/data/stt_screen/conf_band_dev_20261220/` |
| 152 | K | 1 h soak, llama-server kill and display drop | `/mnt/e/data/soak_20261220_faults_K/` |
| 153 | S | 1 h soak, one slow display client | `/mnt/e/data/soak_20261220_faults_S/` |
| 154 | b10883 soak | 2 h soak, no fault | `/mnt/e/data/soak_20261220_en_2h_b10883/` |
| 155 | T1 | replay identity, branch `fix/translation-error-not-caption` | `/mnt/e/data/baseline_20261220_transerr_T1/` |
| 156 | K2 | arm K repeated on that branch | `/mnt/e/data/soak_20261220_faults_K2/` |
| 157 | B1 | replay identity of main on b10883 | `/mnt/e/data/baseline_20261220_b10883_B1/` |
| 158 | B2 | the same, repeated | `/mnt/e/data/baseline_20261220_b10883_B2/` |

Inputs (sidecars `/mnt/e/data/soak_inputs/*.wav.json`):

- Jobs 152, 153 and 156: `en_1peter1_1h.wav`, 3,600 s, from the train-split
  recording Bimonthly Bible Reading 1 Peter 1 (6,290.0303125 s long, 3,600 s
  used).
- Job 154: `en_1peter_2h.wav`, 7,200 s (`stack/audio_seconds.txt`). Its
  sources are in the previous board, section 1.

Stack (`<OUT>/stack/llama_server_version.txt`):

| Run | llama-server |
| --- | --- |
| K, S, K2, T1 | `version: 9022 (d8794eecd)` |
| 154 (2 h soak), B1, B2 | `version: 0.4.0-dev (build 10883, commit 91f6a6cf3)` |

Code commits (`stack/git_commit.txt`): job 154 `b6060f41...`; K
`e03f8b9b...`; K2 `6082e9b6...`.

Fault strings (`<OUT>/faults.jsonl`; scripts `soak_faults_1h.sh` and
`soak_faults_1h_transerr.sh`):

| Arm | `FAULTS` | Meaning |
| --- | --- | --- |
| K | `llama_kill@20:20;ws_clients=3,drop@40:30` | kill llama-server at 20 min, 3 display clients, drop at 40 min |
| S | `ws_clients=3,slow` | 3 display clients, one slow (2 s per message) |
| K2 | same as K | the same fault on the branch |
| 154 | none | no `faults.jsonl` |

Sampler: every 10 s (`SAMPLE_S=10`), telemetry every 60 s. Slopes start after
the first 10 min. The report states thresholds only as proposals; there is no
verdict in any report.

## 2. Job 151: STT confidence bands on the EN dev set

Source: `/mnt/e/logs/gpu_queue/151.log` (same text in
`.../conf_band_dev_20261220/conf_bands/report.md`). Code `80e5852`. Arm
`w16-ct2-live__dev`: 1,695 clips, rtf 0.0227 (0.022733243416907203), VRAM peak
1,687 MiB, delta 1,191 MiB. Clips without confidence: 0. The rule in the
report: drop when conf <= F and hyp words > 4.

| Band | n | hyp words mean | n words>4 | WER corpus | WER clip median | n WER>=1 | n live-suppressed |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.0 | 9 | 4.778 | 1 | 1.115 | 1.000 | 8 | 8 |
| (0,0.1] | 5 | 14.400 | 4 | 0.724 | 0.583 | 1 | 1 |
| (0.1,0.2] | 2 | 20.000 | 2 | 0.359 | 0.392 | 0 | 0 |
| (0.2,0.3] | 5 | 21.000 | 5 | 0.486 | 0.440 | 0 | 0 |
| (0.3,0.5] | 27 | 21.407 | 27 | 0.376 | 0.364 | 1 | 0 |
| (0.5,1.0] | 1647 | 54.769 | 1646 | 0.032 | 0.017 | 0 | 1 |

Floors (scope "all" and "not already suppressed" give the same numbers):

| F | n dropped | ref words lost | n WER>=1 | hyp words of WER>=1 | n WER<=0.2 |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 1 | 20 | 1 | 34 | 0 |
| 0.05 | 3 | 48 | 1 | 34 | 0 |
| 0.1 | 5 | 84 | 1 | 34 | 0 |
| 0.2 | 7 | 123 | 1 | 34 | 0 |

The live filter (`_should_suppress`) suppresses 10 clips: 2 by the phrase
`thank you` and 8 as ultra-short low confidence.

State: no floor is declared. These are offline dev clips of 10 to 30 s, not
live finals. The conclusion on a floor needs a measurement on live finals
aligned to a reference (job 159, not in this board).

## 3. Jobs 152 and 153: fault soaks K and S

Sources: `/mnt/e/data/soak_20261220_faults_{K,S}/report.md` and `report.json`;
client logs `ws_clients/client_*.jsonl`. Both runs last 59.8 min (K 360
samples, S 361).

Slopes after the first 10 min (MiB/h):

| Run | Python RSS | llama-server RSS | GPU used | p95 last/first (windows 1 to 3) | Last threads / fds |
| --- | --- | --- | --- | --- | --- |
| K | 5.2488 | 571.2513 | 361.4139 | 0.9957700540209968 | 44.0 / 29.0 |
| S | -26.3829 | 671.0855 | -36.8555 | 0.9428011851554262 | 36.0 / 23.0 |

e2e p95 per 15-min window (ms; n is the count of finals):

| Window | K p95 | K n | S p95 | S n |
| --- | --- | --- | --- | --- |
| 0 | 13,990.1 | 38 | 9,348.1 | 39 |
| 1 | 1,962.2 | 157 | 1,991.3 | 158 |
| 2 | 1,849.5 | 161 | 1,801.0 | 160 |
| 3 | 1,953.9 | 158 | 1,877.4 | 157 |

Window 0 has the start-up. Its p95 is high in both runs, and in S too, which
has no kill.

### Job 152 (K): kill and display drop

| Measure | Value |
| --- | --- |
| Down, kill to ready | 64.691 s |
| Restart to ready | 45.357 s |
| Recovery, ready to first translated final | 6.071 s |
| Finals in the gap | 13 |
| English only / error text / translated | 0 / 13 / 0 |
| Chunk ids absent | none (`[]`) |
| Pipeline alive at ready | True |
| `ERROR in chunk #` lines in the replay log | 0 |

The `error text` column holds 13 finals. The report counts them as error text.

Display clients (K): each of 3 clients got 13,800 messages, 2 connects, 1
reconnect, 67 connect fails (the connect fails come before the server is up).
Max gap: 459.505 s (client_0, client_1) and 459.503 s (client_2).

### Job 153 (S): one slow display client

| Client | slow s | messages | max gap s | connects | reconnects | connect fails |
| --- | --- | --- | --- | --- | --- | --- |
| client_0 | 0.0 | 14,129 | 459.263 | 1 | 0 | 74 |
| client_1 | 0.0 | 14,129 | 459.262 | 1 | 0 | 74 |
| client_2 | 2.0 | 1,574 | 459.26 | 1 | 0 | 57 |

Slow client_2, receive lag against the earliest receive of the same event id:
n 1,573 (unmatched 12,555), mean 1,222.843 s, p95 2,431.058 s, max 2,569.535
s. The slow client falls far behind but is not dropped (0 reconnects). The lag
of the fast clients is not measured.

### The 459 s gap

I read the `epoch` fields of `client_0.jsonl` and `client_2.jsonl` in K, S and
K2. In each file the one long silence starts about 62 to 65 s after the client
starts and ends about 517 to 525 s after it starts:

| Run | Gap s | Start after client start s | End s |
| --- | --- | --- | --- |
| K client_0 | 459.505 | 65.13 | 524.63 |
| S client_0 | 459.263 | 62.03 | 521.29 |
| K2 client_0 | 454.856 | 62.78 | 517.64 |

(Rounded to 2 decimal places.) The gap exists in S, which has no kill, and it
does not start at the K kill (20 min). So it is not a fault effect. It is
likely a quiet period of the input audio or a period with no final to send.
I did not check the audio for this. The reports do not give a cause.

## 4. Job 154: 2 h soak on llama.cpp b10883

Sources: `/mnt/e/data/soak_20261220_en_2h_b10883/report.md` and
`report.json`; comparison with job 144,
`/mnt/e/data/soak_20261220_en_2h/report.md` (llama.cpp 9022). b10883: 117.9
min, 712 samples. Job 144: 121.2 min, 714 samples.

Slopes after the first 10 min (MiB/h):

| Measure | Job 144 (9022) | Job 154 (b10883) |
| --- | --- | --- |
| Python RSS | 12.5883 | 5.7105 |
| llama-server RSS | 557.7188 | 827.8821 |
| GPU used | -10.9507 | -19.1075 |

Per window, job 154:

| Window | llama RSS MiB | e2e p95 ms | n |
| --- | --- | --- | --- |
| 0 | 3,260.6 | 2,160.6 | 36 |
| 1 | 3,548.88 | 1,947.9 | 158 |
| 2 | 3,809.72 | 1,831.3 | 161 |
| 3 | 4,034.01 | 1,863.5 | 160 |
| 4 | 4,255.81 | 1,935.4 | 167 |
| 5 | 4,452.7 | 1,949.1 | 162 |
| 6 | 4,640.5 | 2,227.2 | 116 |
| 7 | 4,726.9 | 1,955.0 | 80 |

Job 144 e2e p95 for windows 1 to 7 is in the previous board (1,919.6 to
1,965.6 ms; the b10883 range for the same windows is 1,831.3 to 2,227.2 ms).
Window 6 of b10883 (2,227.2 ms) is its high value.

p95 ratio. The b10883 report gives 1.0036449509728425 (last/first of windows
1 to 7, each with at least 50 finals). The report of job 144 gives
0.9875286781575386. The two ratios use different windows (job 144 used window
0 and window 8, n = 15), so they are not a like-for-like comparison.

Memory: llama-server RSS grows in b10883 at a higher slope than in job 144.
The b10883 server log has no `cache state` and no `prompt cache` line (0
matches in `replay/llama_server.log`). So this board does not attribute the
growth to the RAM prompt cache. The `--help` of
`/mnt/e/build/llama.cpp-b10883/build/bin/llama-server` shows these defaults:
`--cache-ram` 8192 MiB (env `LLAMA_ARG_CACHE_RAM`; 0 disables it) and
`--ctx-checkpoints` 32 (env `LLAMA_ARG_CTX_CHECKPOINTS`). The cap of 8192 MiB
is not reached in this run (RSS 4,726.9 MiB at the end). A plateau is not
measured; job 163 (6 h) is queued for that question.

## 5. Jobs 155 and 156: translation-error fix screen

Declared before the runs in `/mnt/e/logs/reviews/STATE.md` (13:29:54,
`DECLARED screen transerr`; branch `fix/translation-error-not-caption`
`6082e9b`). A correction came before either run (15:00:25, `CORRECTION`):

- Job 155 (T1), normal replay on the b9022 stack: (1) all EN finals and
  translations identical to A1 to A4 (the chunk 5 exception was narrowed in
  the correction), ES 22/22 identical; (2) mean `marian_similarity` EN >= 0.684
  and ES >= 0.610; (3) e2e p95 on matched rows within max(5 %, 100 ms) of each
  A run.
- Job 156 (K2), the K fault soak on the branch: zero rows with `spanish_a`
  starting with `(`; every final between the kill and the recovery has an empty
  `spanish_a` and `finish_reason_a` `translation_error`, or a real translation;
  `pipeline_alive` true.
- Pass both: merge.

Job 155 result. `python tools/replay_identity_compare.py <A> <T1>`, read-only:

| Pair | Lang | Rows | Finals same | Translations same | e2e p95 ms | Marian sim | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| A1 vs T1 | EN | 25/25 | 25/25 | 25/25 | 1752 -> 1954 | 0.704 -> 0.704 | FAIL |
| A1 vs T1 | ES | 22/22 | 22/22 | 22/22 | 1407 -> 1545 | 0.663 -> 0.668 | FAIL |
| A2 vs T1 | EN | 25/25 | 25/25 | 25/25 | 1732 -> 1954 | 0.704 -> 0.704 | FAIL |
| A2 vs T1 | ES | 22/22 | 22/22 | 22/22 | 1454 -> 1545 | 0.630 -> 0.668 | PASS |
| A3 vs T1 | EN | 25/25 | 25/25 | 25/25 | 1722 -> 1954 | 0.704 -> 0.704 | FAIL |
| A3 vs T1 | ES | 22/22 | 22/22 | 22/22 | 1493 -> 1545 | 0.638 -> 0.668 | PASS |
| A4 vs T1 | EN | 25/25 | 25/25 | 25/25 | 1738 -> 1954 | 0.704 -> 0.704 | FAIL |
| A4 vs T1 | ES | 22/22 | 22/22 | 22/22 | 1478 -> 1545 | 0.637 -> 0.668 | PASS |

A1 to A3 are `/mnt/e/data/baseline_20261220_looplag_{A1,A2,A3}`; A4 is
`/mnt/e/data/baseline_20261220_cacheram_A4`.

Result: T1 FAIL. Text and translations are identical and the Marian
criterion passes. The p95 clause fails: the EN p95 is 1954 ms against 1722 to
1752 ms (more than 100 ms in all four pairs), and the ES p95 is 1545 ms
against 1407 ms (A1).

Confound. `STATE.md` (16:58:11, `job 155 T1`) says CPU work by the
orchestrator overlapped part of the T1 replay: the EN replay ran 16:39:46 to
16:42:04, and a `ci_local` gate ran 16:41:25 to 16:44:54 on cores 10 and 11,
with git work just before. The same entry says EN rows before 16:41 were
already about 5 to 10 % slower, and that the controls A1 to A4 were run hours
before T1. The overlap does not change the declared result: T1 FAILS and the
branch does not merge on this screen. The overlap only means the p95 gap is
not a clean measure of the branch.

Job 156 result (`/mnt/e/data/soak_20261220_faults_K2/report.md`, and `STATE.md`
17:48:12, `job 156 K2`): PASS on all declared criteria. All 17 finals in the
kill-to-recovery span have empty `spanish_a` and `translation_error`; no
other row is in that span; no `spanish_a` starts with `(`; `pipeline_alive`
is True.

| Measure | K2 |
| --- | --- |
| Down, kill to ready | 85.176 s |
| Restart to ready | 66.161 s |
| Recovery, ready to first translated final | 0.807 s |
| Finals in the gap | 17 |
| English only / error text / translated | 0 / 17 / 0 |
| Chunk ids absent | none |
| Python RSS / llama RSS slope MiB/h | -10.5606 / 576.2498 |
| p95 last/first | 0.968177724407085 |
| Client max gap s | 454.856, 454.854, 454.854 |

(The `error text` column of the report counts `translation_error` finals; a
follow-up splits it, per `STATE.md`.) The report has no payload check on the
client side; K2 is judged on the server metrics.

Next step: a paired screen with adjacent main controls (job 162: M1, C1, M2,
C2 back to back, both sides on b10883, declared in `STATE.md` 17:01:47 and
18:05:58). The T1 FAIL stays on record. The merge condition in `STATE.md`
17:48:12 is K2 PASS and job 162 PASS.

## 6. Jobs 157 and 158: main A/A on b10883

Output: `/mnt/e/data/baseline_20261220_b10883_{B1,B2}/`, llama-server build
10883. Same compare tool. This section is descriptive: no criterion was
declared for it.

| Pair | Lang | Rows | Finals same | Translations same | e2e p95 ms | Marian sim | Tool verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B1 vs B2 | EN | 25/25 | 25/25 | 25/25 | 1898 -> 1824 | 0.705 -> 0.705 | PASS |
| B1 vs B2 | ES | 22/22 | 22/22 | 22/22 | 1514 -> 1567 | 0.661 -> 0.654 | PASS |
| A1 vs B1 | EN | 25/25 | 25/25 | 24/25 | 1752 -> 1898 | 0.704 -> 0.705 | FAIL |
| A1 vs B1 | ES | 22/22 | 22/22 | 20/22 | 1407 -> 1514 | 0.663 -> 0.661 | FAIL |
| A4 vs B1 | EN | 25/25 | 25/25 | 24/25 | 1738 -> 1898 | 0.704 -> 0.705 | FAIL |
| A4 vs B1 | ES | 22/22 | 22/22 | 20/22 | 1478 -> 1514 | 0.637 -> 0.661 | FAIL |

Reading:

- Two runs on b10883 are identical in finals and translations (EN 25/25, ES
  22/22) and the p95 values are close. This is one pair only.
- b10883 differs from b9022 in 1 of 25 EN translations and 2 of 22 ES
  translations. The finals are the same. The cause is a different
  llama-server build; it was not isolated further. The tool's FAIL for these
  pairs comes from the translation counts (and, for three pairs, the p95
  clause).
- The b10883 p95 values (1898 and 1824 EN) are above the b9022 EN values (1722
  to 1752) in this set. The runs were hours apart, so this is not a paired
  comparison. The paired screen is job 162.

## 7. Result

Decided:

- No default changes from jobs 151 to 158.
- No confidence floor is declared. Job 151 gives dev-clip evidence only.
- T1 (job 155) failed on the p95 clause. K2 (job 156) passed. The T1 FAIL
  stays on record.
- The fault soaks K, S and K2 completed. The kill recovered with the pipeline
  alive. The slow display client fell behind (mean lag 1,222.843 s) without
  being dropped.
- The 459 s client gap is not a fault effect: it also occurs in S.

Open:

- Memory plateau on b10883: job 154 shows llama-server RSS rising at 827.8821
  MiB/h over 2 h with no prompt-cache lines in the log. Job 163 (6 h) is
  queued. No limit is declared by Willem.
- The translation-error fix waits on the paired job 162.
- PR #248 (display keepalive and send timeout) waits on jobs 160 and 161 and
  on the attended browser and phone checks, which are Willem's.
