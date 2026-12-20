# llama-server stalls and Gemma 4 audio-input STT smoke (2026-12-20)

This board records GPU-queue jobs 128 to 132. It changes no default. The
numbers come from the files named under each section. Job logs:
`/mnt/e/logs/gpu_queue/<job>.log`; scripts: `/mnt/e/tmp/gpu_queue/`. It
continues [cohere_speed_lora_20261220.md](cohere_speed_lora_20261220.md).

## 1. llama-server host prompt-cache stalls, v1.2.0 build (job 128)

Question: why does the MT generation step (`evals/gen_mt.py`) sometimes stall
for 1 to 2.4 s on one request? Script `llama_stall_diag.sh`. Same 200 EN→ES
sermon rows for every arm (`rows200.jsonl`). E4B Q4_K_M,
`-ngl 999 -c 512 -ctk q8_0 -ctv q8_0`, server log level 4. Output:
`/mnt/e/data/eval_v2/runs/llama_stall_diag_20261220/<arm>/`.

| Arm | Extra flag | Request gaps > 1 s | Max gap s | p50 / p95 / max ms |
| --- | --- | --- | --- | --- |
| A default | none | 4 | 2.39 | 656 / 1,491 / 2,987 |
| B | `--cache-ram 0` | 0 | 0.00 | 626 / 1,329 / 1,523 |
| A2 default, repeated | none | 7 | 2.19 | 704 / 1,874 / 3,260 |

Hypotheses: A = B and A = A2 on 200 of 200 rows (identical). In the server
log, each gap of more than 1 s is a `prompt cache save took ~2300 ms` line. So
the host prompt-cache save causes the stalls, and `--cache-ram 0` removes them
without a change in output. PR #356 adds `--cache-ram 0` to the `gen_mt.py`
servers (output-identical engineering change on this paired screen).

## 2. Same test on the product pin b10883 (job 129)

Script `llama_b10883_stall.sh`. Build `0.4.0-dev build 10883 91f6a6cf3`, made
from the local clone in `/mnt/e/build/llama.cpp-b10883`. The 200 rows are the
same as in job 128 (the job checked this). Output:
`/mnt/e/data/eval_v2/runs/llama_stall_b10883_20261220/<arm>/`.

| Arm | p50 / p95 / max ms (nearest rank, from `sermon_en_es.jsonl`) |
| --- | --- |
| A default | 648 / 1,329 / 1,509 |
| B `--cache-ram 0` | 646 / 1,334 / 1,524 |
| A2 default, repeated | 660 / 1,347 / 1,527 |

Hypotheses: A = B = A2 on 200 of 200 rows. b10883 also saves to the host
prompt cache (201 saves in a default arm), but no save took more than 1 s. The
job's report step crashed on the b10883 log format (`ValueError: max()
iterable argument is empty`), so the save counts were read by hand from
`server.log`. Result: the product `start_server.sh` needs no change on b10883.
A future pin jump to v1.2.0 must carry `--cache-ram 0`. b10883 and v1.2.0
hypotheses differ on 34 of 200 rows (different builds; not a quality result).

## 3. Gemma 4 E2B / E4B audio input as STT (jobs 130 to 132)

Declared as an exploratory smoke (plan Phase 2: "Gemma 4 E4B audio input").
No gate claim. Candidates `gemma4-e2b-audio` and `gemma4-e4b-audio` (#357),
pinned snapshots (`models.lock.json`), venv `stark-gemma-audio` (#359).
Stride 5 over the three dev sets, batch 1, greedy, `max_new_tokens` 448,
thinking off. E4B runs its per-layer embeddings (PLE) on the CPU. Then a
latency pass of 50 clips per set. Control: `w16-ct2-live` hypotheses on the
same rows. Output: `/mnt/e/data/stt_screen/gemma_audio_smoke_20261220/`.

Jobs 130 and 131 failed at load (incomplete snapshot; then the processor
needs pillow and torchvision). PRs #358 and #359 fixed them. Their folders
are `*_failed_snapshot` and `*_failed_processor`. Job 132 is the valid run
(code `3f0a2ca`).

| Model | Set | n | WER % system / live | b1 p50 / p95 ms | Quality-pass VRAM peak MiB |
| --- | --- | --- | --- | --- | --- |
| E2B | dev_fresh_dev (EN) | 339 | 11.04 / 3.63 | 3,742 / 6,054 | 10,923 |
| E2B | stt_es_fleurs_dev | 82 | 5.18 / 3.81 | 2,017 / 2,986 | 10,916 |
| E2B | stt_es_common_voice_dev | 200 | 7.76 / 4.23 | 943 / 1,327 | 10,740 |
| E4B | dev_fresh_dev (EN) | 339 | 8.01 / 3.63 | 6,282 / 10,240 | 16,026 |
| E4B | stt_es_fleurs_dev | 82 | 3.77 / 3.81 | 2,874 / 4,475 | 16,036 |
| E4B | stt_es_common_voice_dev | 200 | 6.70 / 4.23 | 1,359 / 1,959 | 15,904 |

The E4B quality pass filled the 16 GB card; its latency pass peaked near
10.7 GB. Result: as STT, Gemma 4 audio input is worse than live on five of six
model and set pairs. It ties live only for E4B on FLEURS, and there it is about
ten times slower than the Cohere arms on the
[previous board](cohere_speed_lora_20261220.md). The STT lane is closed; there
is no full screen. Direct ES speech translation was not measured, because the MT
judges are not available (agy quota).
