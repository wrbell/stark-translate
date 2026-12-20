# CUDA 2 h replay soak and the llama-server RAM prompt cache (2026-12-20)

This board records GPU-queue jobs 144 to 150. It changes no default. The
numbers come from the files named under each section. Job logs:
`/mnt/e/logs/gpu_queue/<job>.log`; scripts: `/mnt/e/tmp/gpu_queue/`. It
continues [llama_stall_gemma_audio_20261220.md](llama_stall_gemma_audio_20261220.md).

## 1. Setup

- Tools: `scripts/cuda/soak_replay.sh`, `tools/soak_report.py` and
  `scripts/cuda/make_soak_audio.py` (#364); telemetry `--telemetry` (#363).
- Stack: the CUDA default that the replay identity screens use. W16 CT2 STT,
  Marian CT2 previews, E4B Q4_K_M on llama-server from `~/llama.cpp`
  (`version: 9022 (d8794eecd)`, `stack/llama_server_version.txt`), started by
  `start_server.sh --no-draft`.
- Input: `/mnt/e/data/soak_inputs/en_1peter_2h.wav`, 7,200 s, from two
  train-split recordings (sidecar `en_1peter_2h.wav.json`): Bimonthly Bible
  Reading 1 Peter 1 (6,290.03 s used) and 1 Peter 2 (908.97 s used), 1 s gap.
- Sampler: every 10 s, RSS of the pipeline and llama-server, total GPU MiB,
  threads, file descriptors. WSL reports 0 for per-process GPU MiB.
- No fault injection in these runs.

## 2. Soak with the default server (job 144)

Output: `/mnt/e/data/soak_20261220_en_2h/` (`report.json`, `report.md`).
Code `f8d9a61`. 7,271 s, 714 samples. Slopes after the first 10 min:

| Measure | Slope MiB/h | Proposed limit |
| --- | --- | --- |
| Pipeline (Python) RSS | 12.59 | < 50 |
| llama-server RSS | 557.72 | < 50 |
| GPU used | -10.95 | < 50 |

e2e p95 per 15-min window (ms), windows 1 to 7 (window 0 has the start-up, n = 30;
window 8 has n = 15): 1,919.6, 1,802.6, 1,871.8, 1,875.5, 1,877.4, 1,960.5,
1,965.6. The report's p95 last/first ratio is 0.988. llama-server RSS by
window: 3,363.07 MiB (window 0) to 4,443.09 MiB (window 8).

Cause: `replay/llama_server.log` says `prompt cache is enabled, size limit:
8192 MiB`. Its last `cache state` line (904 lines in all) is `462 prompts,
968.558 MiB (limits: 8192.000 MiB ...)`. The server saves each idle slot to a
host-RAM prompt cache. Caption prompts do not repeat, so the cache grows until
its 8 GiB cap.

## 3. Declared arm `cacheram0`: identity screen (jobs 145 to 147)

Declared in `/mnt/e/logs/reviews/STATE.md` before the runs. Arm:
`LLAMA_ARG_CACHE_RAM=0` (read by llama-server; no code change). Runs C1 and C2
with the cache off, A4 a fresh control of `origin/main`. Pass: C1 and C2 each
equal to A1, A2, A3 (main runs of the telemetry screen, jobs 138, 140 and 143) and A4
on every final and
translation, e2e p95 within max(5 %, 100 ms). Output:
`/mnt/e/data/baseline_20261220_cacheram_{C1,A4,C2}/`. Compare:
`tools/replay_identity_compare.py`.

| Pair | EN rows | EN finals same | ES finals + translations same |
| --- | --- | --- | --- |
| A1 vs A4 | 25 / 25 | 25 / 25 | 22 / 22 |
| C1 vs A4 | 25 / 26 | 4 / 26 | 22 / 22 |
| C2 vs A4 | 25 / 26 | 4 / 26 | 22 / 22 |
| C1 vs C2 | 26 / 26 | 24 / 26 | 22 / 22 |

The 4 / 26 is an index shift: each C run has one extra EN final, chunk 5
(samples 921600 to 967680, endpoint `silence`, `stt_confidence` 0.0), and the
rows after it no longer line up. The extra text differs per run: C1 `And, the
word of God, the Word of God, the Word of God.`; C2 `But, it also says, when it
comes along, the Word of God, ...` (five repeats). C1 also differs from A4 in
one comma (`Overview.` / `Overview,`) on the next final (samples 992256 to
1290240). The live pipeline passes the end of the previous transcript as the
Whisper prompt, so the extra chunk-5 text can change the next final; this is a
likely cause, not a measured one. All four main runs drop chunk 5. Result:
FAILED as declared. The arm is closed and is not re-run.

## 4. Chunk 5 is stochastic in the STT, not in the server

Job 139 (telemetry on) had the same extra final on chunk 5, with a third text
(`And, I'll see you next time.`, confidence 0.0). From the diagnostics files
(`metrics/diagnostics_baseline_20261216_en.jsonl`): avg_logprob -0.998 (C1),
-1.169 (C2), -1.042 (B); compression ratio 1.67, 1.88, 0.78; no_speech_prob
0.0 in all three. The replay STT (`engines/cuda_engine.py`
`FasterWhisperEngine`) passes no `temperature`, so faster-whisper retries a
weak greedy decode at temperatures 0.2 to 1.0 by sampling, and nothing seeded
CTranslate2 (v4.9.3 `src/random.cc` seeds from `std::random_device` when no
seed is set). A small timing change can move chunk 5 across the -1.0
log-probability threshold, and the sampled text then changes per run.
`_should_suppress` in `dry_run_ab.py` has no confidence-only tier for text of
more than 4 words, so a confidence-0.0 hallucination can reach the audience.
Two lanes follow: a seed per decode (branch `fix/stt-lowconf-floor`, its own
declared screen), and evidence for a confidence floor on the EN dev set
(branch `feat/stt-conf-band-evidence`).

## 5. Cause check: soak with the cache off (job 148)

Diagnosis only: the arm was already closed, so no change can follow from this
run. Output: `/mnt/e/data/soak_20261220_en_2h_cacheram0/`. The server log says
`prompt cache is disabled`. 7,206 s, 714 samples.

| Measure | Job 144 cache on, MiB/h | Job 148 cache off, MiB/h |
| --- | --- | --- |
| Pipeline (Python) RSS | 12.59 | 5.48 |
| llama-server RSS | 557.72 | 1.33 |
| GPU used | -10.95 | -4.20 |

llama-server RSS by window: 3,355.73 MiB (window 0), 3,438.74 (window 1),
3,440.56 (window 8). The RAM prompt cache causes the llama-server growth. e2e
p95 windows 1 to 7 (ms): 1,974.1, 1,831.6, 1,925.3, 1,899.9, 1,893.6,
2,175.2, 2,067.4. The report's p95 last/first ratio (0.556) is not usable:
window 8 has n = 2. `tools/soak_report.py` needs a minimum count for the
windows of that ratio.

## 6. Declared screen `sttseed`: a seed per Whisper decode (jobs 149 and 150)

Declared in `STATE.md` before the runs. Branch `fix/stt-lowconf-floor`,
commit `4847997`: `ctranslate2.set_random_seed(1234)` before each decode in
`FasterWhisperEngine`. Runs S1 and S2. Pass: S1 and S2 each equal to A1 to A4
on every EN final except chunk 5 and on all ES finals and translations, e2e
p95 within max(5 %, 100 ms), and chunk 5 the same in S1 and S2. Output:
`/mnt/e/data/baseline_20261220_sttseed_{S1,S2}/`.

- S1 vs S2: EN 26 / 26 and ES 22 / 22 identical. The seed makes the replay
  repeatable.
- Matched by sample range against A4: the 25 shared EN finals and their
  translations are identical; ES 22 / 22 identical.
- Chunk 5 is present in both runs with the same text, `And we'll see you next
  time on the next one.` (confidence 0.0). All four main runs drop it.
- e2e p95, EN, S1 vs A3: 1,722 to 1,824 ms (+102 ms; allowance 100 ms). The
  other seven pairs are inside the allowance.

Result: FAILED as declared (p95 on one pair). The branch is closed. On this
clip the seed alone shows a confidence-0.0 hallucination in every run, so it is
not a fix by itself.

## 7. Result

- Pipeline RSS and GPU memory are flat over 2 h on the default stack.
- llama-server RSS grows about 558 MiB/h because of its RAM prompt cache, up to
  the 8 GiB cap. This is bounded, but for an 8 GB-RAM tier it is a risk.
- No change to `start_server.sh` follows from these runs. A cache change needs a
  new declared arm after the chunk-5 STT nondeterminism is fixed, because the
  identity screen cannot pass while chunk 5 is stochastic.
- The STT fix needs a new arm (a confidence floor, or a greedy-only decode with
  no sampled retry), screened on EN dev WER and on the replay.
