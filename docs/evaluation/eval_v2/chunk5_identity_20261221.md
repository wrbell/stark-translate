# Live confidence, paired screens, K3, and the chunk-5 investigation (jobs 159-172) (2026-12-21)

State: evidence only. No default changes.

This board records GPU-queue jobs 159 to 172. They ran from 2026-12-20 18:04
to 2026-12-21 07:58. No board covered them before. It continues
[soak_faults_20261220.md](soak_faults_20261220.md).

Rules for this board:

- Each number comes from the file named next to it.
- A number marked "STATE.md" comes only from the orchestrator log
  `/mnt/e/logs/reviews/STATE.md`. This board did not re-check it.
- Where two sources disagree, the text gives both and names the primary one.
- TBD means the source does not say.

## 1. Inputs

Job logs: `/mnt/e/logs/gpu_queue/<job>.log`. Start and end times:
`/mnt/e/logs/gpu_queue/runner.log`. Scripts: `/mnt/e/tmp/gpu_queue/`.

| Job | Script (from `<job>.cmd`) | Start | End | Result |
| --- | --- | --- | --- | --- |
| 159 | `live_conf_dev.sh` | 12-20 18:04:49 | 21:53:05 (13,696 s) | done |
| 160 | `ws_identity.sh W1` | 21:53:07 | 22:28:20 (2,113 s) | FAILED, exit 8 |
| 161 | `soak_faults_1h_ws.sh X` | 22:28:22 | 23:28:20 (3,598 s) | done |
| 162 | `paired_identity.sh transerr 979ee64 6082e9b _apply_translation_error` | 23:28:22 | 12-21 00:03:30 (2,108 s) | FAILED, exit 8 |
| 163 | `soak_6h_en_b10883.sh` | 00:03:32 | 05:47:49 (20,657 s) | done |
| 164 | `soak_faults_1h_transerr.sh K3` | 05:47:51 | 06:46:49 (3,538 s) | done |
| 165 | `soak_rss_split.sh C0` | 06:50:01 | 07:01:13 (672 s) | FAILED, exit 143 (stopped) |
| 166 | none (no `.cmd`, no `.log`) | not run | not run | cancelled |
| 167 | `chunk5_decode_repeat.sh 50` | 07:09:46 | 07:10:34 (48 s) | done |
| 168 | `chunk5_decode_history.sh 12` | 07:12:12 | 07:23:19 (667 s) | done |
| 169 | `chunk5_decode_prompt.sh 50` | 07:24:18 | 07:25:33 (75 s) | done |
| 170 | `chunk5_cotenant.sh` | 07:28:07 | 07:30:14 (127 s) | done |
| 171 | `chunk5_live_input.sh` | 07:43:14 | 07:45:41 (147 s) | done |
| 172 | `chunk5_stateful.sh` | 07:57:22 | 07:57:58 (36 s) | done |

A job marked FAILED with exit 8 is a screen that missed its declared
criteria (the compare step returned 1; see sections 3 and 5). It is not a
crash. Job 165 exit 143 is a stop by TERM (section 7).

The `.cmd` files give the job 162 branch pin `6082e9b` and main pin
`979ee64`. The ws jobs pin PR #248 at `e89643f`
(`160.log`: `C2 at e89643f fix(displays): buffer live captions until the
resync snapshot arrives`). STATE.md line 1240 says jobs 160 and 161 first
declared `dc2c7a6`; the logs show `e89643f`.

## 2. Job 159: STT confidence bands on the EN dev set (live path)

Declaration (STATE.md 14:51, not re-checked): evidence only, no floor. A floor
arm needs its own declared screen with judges.

Run: code `7c878d1` (`/mnt/e/data/live_conf_dev_20261220/stack/git_commit.txt`),
llama-server `version: 9022 (d8794eecd)` (`stack/llama_server_version.txt`).
Audio length 14038.0 s (`stack/audio_seconds.txt`). The job took 13,696 s
(`runner.log`). The sermon ids in STATE.md (7RKQg5nJK1A, XKQoA8Gp0oU,
8zsrY3l72Gc) were not re-checked.

Read-out (`/mnt/e/data/live_conf_dev_20261220/live_conf_align.txt`, also the
end of `159.log`): finals 1565, aligned 1565, excluded boundary 0 and gap 0,
no position 0, empty reference 81, pooled WER 0.122.

| Band | n | n > 4 words | WER pooled | WER clip median | n WER >= 1 |
| --- | --- | --- | --- | --- | --- |
| 0.0 | 14 | 14 | 4.229 | 1.000 | 12 |
| (0,0.1] | 16 | 16 | 3.175 | 1.000 | 11 |
| (0.1,0.2] | 13 | 13 | 5.179 | 1.000 | 11 |
| (0.2,0.3] | 16 | 16 | 1.904 | 1.000 | 10 |
| (0.3,0.5] | 84 | 67 | 1.120 | 0.500 | 30 |
| (0.5,1.0] | 1422 | 1278 | 0.072 | 0.034 | 25 |

Floor table (drop a final when confidence <= F and it has more than 4
words), same file:

| F | n dropped | ref words lost | n WER >= 1 | n WER <= 0.2 |
| --- | --- | --- | --- | --- |
| 0.0 | 14 | 35 | 12 | 0 |
| 0.05 | 23 | 57 | 19 | 0 |
| 0.1 | 30 | 92 | 23 | 0 |
| 0.2 | 43 | 120 | 34 | 0 |

Read-out: no dropped final has WER <= 0.2 at any F in the table. The table
does not declare a floor. STATE.md (00:59 correction) withdraws the idea that
a floor at 0.0 would remove the chunk-5 problem (section 9).

## 3. Job 160: paired ws-keepalive replay (PR #248)

Declaration (STATE.md 17:01, not re-checked): arms M1 (main `979ee64`), C1
(#248 `e89643f`), M2, C2, run back to back by `paired_identity.sh`. PASS
needs all of these, in EN and ES, for C1 vs M1, C1 vs M2 and C2 vs M2: STT
finals and translations identical by sample range, with no exception for
chunk 5; mean Marian similarity drop <= 2 pp; e2e p95 within max(5 %, 100
ms). Any failure fails the screen. No rerun.

Read-out (`160.log`, last lines):

| Pair | Lang | Finals same | Translations same | e2e p95 ms | Marian sim | Verdict |
| --- | --- | --- | --- | --- | --- | --- |
| C1 vs M1 | EN | 25/25 | 25/25 | 1832 -> 1826 | 0.705 -> 0.705 | PASS |
| C1 vs M1 | ES | 22/22 | 22/22 | 1592 -> 1608 | 0.649 -> 0.657 | PASS |
| C1 vs M2 | EN | 25/25 | 25/25 | 1853 -> 1826 | 0.705 -> 0.705 | PASS |
| C1 vs M2 | ES | 22/22 | 22/22 | 1561 -> 1608 | 0.653 -> 0.657 | PASS |
| C2 vs M2 | EN | 25/26 | 25/26 | 1853 -> 1861 | 0.705 -> 0.705 | FAIL |
| C2 vs M2 | ES | 22/22 | 22/22 | 1561 -> 1522 | 0.653 -> 0.662 | PASS |

The log ends `replays rc=0 compare rc=1`. The screen FAILS on one row. C2 has
one extra EN final (26 rows; M1, M2 and C1 have 25). The extra row is in
samples 921600-967680, `stt_confidence` 0.02, text "The Lord, the Word of
God." (`/mnt/e/data/paired_20261220_ws_C2/metrics/ab_metrics_baseline_20261216_en.csv`).
Main arms M1 and M2 and arm C1 do not have it. PR #248 stays unmerged. The
rule declared no exception for chunk 5, so the failure stands. Section 9
explains why this chunk differs.

## 4. Job 161: stall soak X (PR #248)

Declaration (STATE.md 14:54 and 16:45, not re-checked), 1 h of
`en_1peter1_1h`, `FAULTS=ws_clients=3,stall` (`161.log`). Criteria as
corrected at 16:45:

- X1: at least one "Send failed" line in the replay log and close code 1013
  in the stall client log.
- X2: client_0 and client_1 message counts equal and >= the server broadcast
  count.
- X3: broadcast max_ms <= 2500 and p99 <= 50 ms. The first declaration at
  14:54 said <= 5500. The 16:45 correction made it 2500.
- X4: e2e p95 of each window 1-3 <= 2190 ms.
- X5: the soak completes and the report is written.

Read-out (`/mnt/e/data/soak_20261220_faults_X/`, code `e89643f`, llama-server
b9022, 58.5 min per `report.md`):

| Criterion | Value | Source | Verdict |
| --- | --- | --- | --- |
| X1 | 1 "Send failed" line (`replay/replay_en.log:427`); stall client closes with code 1006 and no 1013 | `ws_clients/client_2.jsonl`, `report.md` | FAIL |
| X2 | client_0 and client_1: 14,076 each; broadcast count 14,075 | `report.md`, `metrics/diagnostics_*.jsonl` | PASS |
| X3 | broadcast max 2002.9996800003573 ms, p99 3.469446951953614 ms | `metrics/diagnostics_*.jsonl` | PASS |
| X4 | window e2e p95 2008.9, 1946.5, 1909.9 ms | `report.md` | PASS |
| X5 | report written; completed | `161.log` | PASS |

X1 fails. The stall client never reads, so it cannot receive a close frame
(`ws_clients/client_2.jsonl` ends `disconnect` code 1006 at stop). The
criterion as declared could not be met; it stands. Other numbers from
`report.md`: llama-server RSS slope 686.0006 MiB/h, python RSS slope
-10.8097 MiB/h, GPU used slope 15.0267 MiB/h, p95 last/first 0.9507192991189208,
`evictions in replay logs: 1`. Diagnostics show `ws_send_failures` 1,
`ws_total_connections` 3, `ws_total_disconnections` 1. PR #248 stays
unmerged. It also waits on attended checks that Willem runs.

## 5. Job 162: paired translation-error replay

Branch `fix/translation-error-not-caption` at `6082e9b` (C) against main
`979ee64` (M). Same declaration as job 160 (STATE.md 17:01). The function
under test is `_apply_translation_error` (`162.cmd`).

Read-out (`162.log`, last lines): ES PASS in all three pairs. EN FAIL in all
three pairs (C1 vs M1, C1 vs M2, C2 vs M2), each with finals 25/26 and
translations 25/26. The log ends `replays rc=0 compare rc=1`.

| Pair (EN) | e2e p95 ms | Marian sim |
| --- | --- | --- |
| C1 vs M1 | 1867 -> 1937 | 0.705 -> 0.705 |
| C1 vs M2 | 1932 -> 1937 | 0.705 -> 0.705 |
| C2 vs M2 | 1932 -> 1875 | 0.705 -> 0.705 |

Both candidate runs have one extra EN final in samples 921600-967680. The
texts differ between runs (`/mnt/e/data/paired_20261220_transerr_{C1,C2}/metrics/ab_metrics_baseline_20261216_en.csv`):

- C1: "And, I'll see you next time.", `stt_confidence` 0.0.
- C2: "So, I'll see you next time.", `stt_confidence` 0.0.
- Main arms M1 and M2: 25 rows, no extra final.

The screen FAILS and is not rerun. The branch stays unmerged. STATE.md says the branch was held for Willem's ruling before the screen
ran (not re-checked).

## 6. Jobs 163 and 164

### Job 163: 6 h b10883 memory soak

Not repeated here. The run folder is
`/mnt/e/data/soak_20261221_en_6h_b10883/` (`report.md`: duration 342.8 min,
2120 samples; llama-server RSS slope after 10 min 664.4805 MiB/h). The
earlier board [soak_faults_20261220.md](soak_faults_20261220.md) only says
the job was queued (its section 4 and "Open"). The plateau test declared at
21:04 (STATE.md: slope over the last 2 h <= 50 MiB/h or <= 10 % of the slope
over the first 2 h) is NOT MET. The orchestrator computed least-squares
slopes of `llama_rss_kib` from `samples.csv` (2,120 rows over 5.713 h, not
the full 6 h) and re-computed them for this board with the same values:
first 2 h 869.2 MiB/h (3,193 to 4,856 MiB), last 2 h 598.6 MiB/h (5,963 to
7,195 MiB), ratio 0.689. Hourly maxima: 4,168, 4,856, 5,600, 6,163, 6,754,
7,195 MiB. The growth slows but does not level off. Acceptance of this growth
is open for Willem.

### Job 164: K3, client caption fields on the fix branch

Declaration (STATE.md 21:04, not re-checked): branch
`fix/translation-error-not-caption` at `5f81e2c` (has #377 client caption
fields). Same faults as K2 (`llama_kill@20:20;ws_clients=3,drop@40:30`),
llama-server b9022. PASS needs all four:

1. Zero translation messages with `es_head` starting "(" in every client log.
2. Every final between kill and ready has `es_empty` true, or
   `translation_error` set, or a real translation.
3. The report faults section has `es_paren` 0.
4. `pipeline_alive` true.

Read-out (`/mnt/e/data/soak_20261220_faults_K3/`, `164.log`,
`ws_clients/client_*.jsonl`):

| Criterion | Value | Verdict |
| --- | --- | --- |
| 1 | each of 3 clients: 3733 translation messages, 0 with `es_head` starting "(" (counted from the JSONL for this board) | PASS |
| 2 | gap: 14 finals, all 14 marked error, English only, 0 translated, 0 error text | PASS |
| 3 | "Spanish starts with '(' 0"; "ERROR in chunk #" lines 0 | PASS |
| 4 | pipeline alive at ready: True | PASS |

All four criteria are met. This is evidence for Willem's ruling only. The
branch stays held. Other numbers from `164.log`: down 64.671 s (kill to
ready), restart to ready 46.486 s, recovery 7.162 s, llama-server RSS slope
598.4638 MiB/h, GPU used slope 317.8306 MiB/h, p95 last/first
0.9769567331064657, 57.7 min. The max message gap per client is 441.6 s
(441.605, 441.604, 441.603). Nobody examined it. The same type of gap (459 s
in S) is in the earlier board.

## 7. Jobs 165 and 166: a closed arm run again

This was an orchestrator error. The orchestrator already logged it
(STATE.md 07:01, line 1299). The facts:

- Declared 06:49 (STATE.md): job 165 = arm C0 (`--cache-ram 0`), job 166 =
  arm D (default flags, same-day control), b10883, main `3ea59e5`, 7800 s
  timeout. The hypothesis was that the host prompt cache causes the llama-server
  RSS growth.
- Cache-off was a closed arm. The registry
  `docs/latency_next_experiments.md` row 38 and the board
  [soak_cacheram_20261220.md](soak_cacheram_20261220.md) section 5 already
  hold it (STATE.md quotes job 148, b9022, cache off: llama RSS 1.33 MiB/h
  against job 144, cache on: 557.72 MiB/h; the numbers in the earlier board
  were not re-checked here). The orchestrator had not read that board.
- Job 166 was never started. It has no `.cmd` or `.log` file and no
  `runner.log` line. STATE.md says line 166 was commented CANCELLED at
  07:00:53.
- Job 165 was stopped at 07:01 by TERM. `runner.log`: FAILED (exit 143)
  after 672 s. `165.log` shows only 9.7 min, 62 samples and one window. The
  slopes print as `-`. `soak_report.py` found no slope.
- The data in `/mnt/e/data/soak_20261221_rss_C0{,.split}` is partial. It is
  void. There is no read-out.

No result from 165 or 166 supports any claim. Do not cite them.

## 8. Jobs 167 to 170: decode determinism, history, prompt, co-tenancy

Goal (STATE.md 07:09): find why chunk 5 (`clip_en.wav`, 16 kHz, samples
307200-322560) gives an extra EN final in some live replays. Each job was
measurement only. No product change follows. Output folders:
`/mnt/e/tmp/chunk5/out_*/summary.txt`. Declared read-outs are from STATE.md
(not re-checked). All numbers below are from `<job>.log`.

| Job | Arm | Setting | Text (count) | Final T | avg_logprob |
| --- | --- | --- | --- | --- | --- |
| 167 | U | default ladder, previous-text prompt, 50 | "And, um," 50 | 0.0 x50 | -0.985 |
| 167 | G | T=0 only, 50 | "And, um," 50 | 0.0 x50 | -0.985 |
| 167 | P0 | default ladder, no previous text, 50 | "And, um." 50 | 0.0 x50 | -0.946 |
| 168 | F | fresh process, no previous text, 12 | "And, um." 12 | 0.0 x12 | -0.946 |
| 168 | H | chunks 1-4 decoded first, 12 | "and" 12 | 1.0 x12 | -1.333 |
| 168 | H2 extra=1 / 3 | H plus extra chunk-4 decodes, 12 each | "and" 12 each | 1.0 | -1.333 |
| 168 | H2 extra=2 | same, 12 | "and" 11; "of, of, of, of, of, of, of, of, the Lord." 1 | 1.0 | -1.333 to -1.202 |
| 169 | NPG | prompt without period, T=0, 50 | "and" 50 | 0.0 x50 | -1.333 |
| 169 | NP | same, default ladder, 50 | "and" 49; "The Lord, the Word of God. is a very" 1 | 1.0 x50 | -1.333 to -1.282 |
| 169 | PG | prompt with period, T=0, 50 | "And, um," 50 | 0.0 x50 | -0.985 |
| 170 | Q | llama-server idle, T=0, 50 | "And, um," 50 | not printed | -0.9853 |
| 170 | L | llama-server busy, T=0, 50 | "And, um," 50 | not printed | -0.9853 |

Read-outs:

- Job 167: arm U has 0/50 outputs that pass the approximate live filter.
  Declared H1 (unseeded sampling lottery) needed >= 10/50. H1 is not
  supported in isolation. Chunk 5 is deterministic in a fresh process.
- Job 168: the declared "history moves the greedy logprob" test is met,
  because H crosses -1.0. It is confounded. The H prompt ends "is a very very
  simplistic" with no final period, but the job 167 prompt had the period
  (STATE.md). The same history gives the same sampled text in 12/12 fresh
  processes. Only extra=2 differs (1 of 12).
- Job 169: "the prompt alone moves chunk 5 across -1.0" is met (NPG -1.333 in
  50/50). PG equals job 167 G, so the control holds. The drop in job 168
  came from the prompt, not from process history. Chunk 5 is a knife-edge
  decode: greedy -0.985 against the fallback threshold -1.0.
- Job 170: 0/50 below -1.0 in both Q and L, and 68 llama requests timed
  during L. "No effect" is met. A busy llama-server does not move the
  chunk-5 greedy logprob.

## 9. Jobs 171 and 172: live input path, and the dated correction

Cause under test (STATE.md 07:33, not re-checked): the live replay feeds the
clip at 48 kHz (`resample_poly` by 3) and decimates it per 1536-sample block
with zero filter state (`dry_run_ab.py:2318-2331`). The live chunk therefore
differs from the plain slice that jobs 167-170 used.

### Job 171: live input arms (50 decodes per arm)

Declared: "the live input path is the cause" if L0 is < -1.0 in >= 45/50
while N0 = -0.985.

Read-out (`171.log`):

- Input check: rebuilt chunk sha256 `cef19ecf...fd12` equals the live sha
  (`sha_match: True`, 15360 samples each). The arm is valid.
- `rel_rms_diff live vs naive: 0.8700`, `max_abs_diff: 0.5846`.

| Arm | Input | Text | Final T | avg_logprob | Share < -1.0 |
| --- | --- | --- | --- | --- | --- |
| L0 | live-rebuilt audio, T=0 | "And, um," 50/50 | 0.0 | -1.1719 | 1.00 |
| N0 | plain slice, T=0 (control) | "And, um," 50/50 | 0.0 | -0.9853 | 0.00 |
| LD | live audio, default ladder | "And, um," 15; "And, um." 11; "Thank you." 6; "Um." 4; 14 others (the log prints the top 4; all 50 in `out_live_input_20261221_074314/LD.jsonl`) | 0.4: 2, 0.6: 5, 0.8: 3, 1.0: 40 | min -1.1719, median -1.1514, max -0.8641 | 0.80 |
| LC | live audio, T=0, concurrent partial-like decode | "And, um," 50/50 | 0.0 | -1.1719 | 1.00 |

The other 14 LD texts (`LD.jsonl`, counted for this board): "And, I'll see
you next time." 3, "And, let's see." 2, "And, I'll see you in the next one."
2, "The Word of God." 2, "So, let's see." 2, "The Lord, the Word of God." 1,
"Atonement, propitiation, the Lord, the Lord, the Lord." 1, "And I'll see you
in the next one." 1. Two of them are the extra finals of the paired screens
("The Lord, the Word of God." in job 160 C2, "And, I'll see you next time."
in job 162 C1).

The read-out is met. N0 equals the job 167 control. Concurrent decodes (LC)
do not matter. In LD, the final temperature is above 0 in 50/50 decodes. The
live chunk always falls back to unseeded temperature sampling, so the extra
chunk-5 final in jobs 160 and 162 is a sampling draw. STATE.md says the
reason main arms drew the short text 0/12 and the candidate arms 7/8 is not
shown (a hypothesis only, unverified: a fixed per-process sampler state and
timing-dependent RNG use).

### Job 172: stateful decimator (worktree `166d6b6`)

Declared (STATE.md): ST = chunk 5 through a stateful decimator from stream
start; OLD = per-block decimate. "Not enough" if ST < -1.0 in 50/50. ST must
match whole-signal decimate within 1e-5 or the arm is void.

Read-out (`172.log`): `st_vs_whole_maxabs` 0.0 (arm valid);
`old_vs_st_rel_rms` 0.06480381637811661.

| Arm | Text | avg_logprob | Below -1.0 |
| --- | --- | --- | --- |
| ST | "And, um." 50/50 | -1.1218 | 50/50 |
| OLD | "And, um," 50/50 | -1.1719 | 50/50 |

"Not enough" is met. The stateful decimator moves chunk 5 by about +0.05 and
the chunk stays in the sampled fallback.

### Dated correction (2026-12-21)

The block-edge error is 6.5 % relative RMS (0.0648 in `172.log`), not 0.87.
The 0.87 figure (`171.log`, `rel_rms_diff` 0.8700) compares the live chain
with the raw 16 kHz slice. It includes the non-zero-phase filter delay and
the replay's own 16 kHz -> 48 kHz -> 16 kHz round trip. It does not measure
block-edge damage alone. STATE.md first said the live input path "degrades
the audio (rel RMS diff 0.87)" and called per-block decimation a product
finding (07:46). It corrected that at the end of job 172 (not re-checked).
The block-edge defect is real but small. By subtraction (ST -1.1218 against N0 -0.9853),
most of the gap comes from the replay's 16 kHz -> 48 kHz -> 16 kHz round trip
and filter delay. This is an inference: a native 48 kHz microphone has no
upsampling step, but no job measured a microphone input. The
live-microphone benefit of a stateful decimator is unmeasured (TBD).

Conclusion from jobs 167-172: chunk 5 is a knife-edge decode. In live replay
it always falls to the unseeded sampled fallback. Its extra final in a paired
screen is noise, not candidate behavior. Identity screens of any live-path
change can fail on chunk 5 without a real output change. Sampling, history,
GPU co-tenancy and concurrent decodes are each ruled out as the isolated
cause. The cause of the main-versus-candidate split (0/12 against 7/8) stays
unexplained.

## 10. Open questions

- Chunk-5 handling in identity screens (STATE.md proposal, not applied): run
  with the temperature fallback off in both arms, or count only finals decoded
  at T=0 in the strict compare. This is Willem's ruling.
- Job 163: llama-server RSS growth (plateau test not met) needs an acceptance decision.
- Job 159 floor table is evidence only. A floor needs its own declared screen
  with the Gemini judges.
- PR #248 waits on Willem's attended checks, and the screens W1 and X both
  failed their declared criteria (sections 3 and 4).
- Branch `fix/translation-error-not-caption` stays held for Willem's ruling
  (STATE.md). Screen 162 FAILED on chunk 5 and K3 met its four criteria.
- Branch `feat/stateful-decimate` (`166d6b6`) is not merged. It needs a paired
  identity screen. Its live-microphone benefit is unmeasured.
- The RSS growth cause is the host prompt cache (closed arm, earlier board).
  Whether a `--cache-ram` cap changes anything is a new arm and is blocked
  until the chunk-5 nondeterminism is handled (STATE.md, registry row 38).
