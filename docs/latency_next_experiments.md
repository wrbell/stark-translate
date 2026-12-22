# EN↔ES latency: closed-arm registry and open attribution questions

This file is the single registry of every latency arm that has been screened and closed on the Mac. A closed arm
is **never re-run as a confirmation and never enters a combination** (`docs/evaluation/overnight_experiment_plan.md`,
`CLAUDE.md`). Each row links to the immutable evidence that closed it. New hypotheses must be distinct and
source-bound; pick them from measured overlap (see "Open attribution questions"), not from this list.

Candidate scope for screens (Willem, 2026-12-08): besides the `AGENTS.md` model list, a declared screen may try
NVIDIA Nemotron models, pinned community MLX or Core ML ports of allowed models, and Apple on-device APIs
(SpeechAnalyzer, Translation, Foundation Models). No Chinese-origin models. A default still changes only after the
screen passes and a human reviews ([research board](evaluation/research_20261208/STATUS.md)).

Update (Willem, 2026-12-16): Cohere Transcribe 2.0 and IBM Granite Speech 4.1 may also be screened. No human
evaluation remains: a default changes when the declared screen passes the Eval v2 gate, including the Gemini
hydrogen and neon judges ([push plan](evaluation/push_20261216/PLAN.md)). Gemma 4 MTP on CUDA stays out of scope.

## Closed arms — never re-run or combined

| Arm(s) | Knob / env | Verdict | Evidence |
|---|---|---|---|
| 14 experiments × {E2B, E4B} (`allocation_512/1024`, `async_captions`, `clause_preview`, `first_preview`, `latest_partial`, `marian_memo`, `pause_preview`, `pause_speculation`, `prefix_cache`, `rolling_6s`, `streaming_stt`, `vad_worker_torch/onnx`) | `STARK_EXPERIMENT_*` (`MLX_CACHE_MB`, `ASYNC_CAPTIONS`, `CLAUSE_PREVIEW_S`, `FIRST_PREVIEW_S`, `LATEST_PARTIAL`, `MARIAN_MEMO`, `PAUSE_PREVIEW_MS`, `SPECULATE_PAUSE_MS`, `GEMMA_PREFIX_CACHE`, `INCREMENTAL_STT=rolling/stream`, `VAD_WORKER`) | 0/28 selected; every row failed a tail guard and the median gate | [overnight screen 2026-09-10](evaluation/overnight_screen_20260910/README.md) |
| Early clause cuts (2 s / 4 s × 160 / 240 ms) and partial-STT deadline margins (100 / 250 ms) × {E4B, E2B} × {EN, ES} | `STARK_EXPERIMENT_EARLY_CLAUSE_S` + `_EARLY_CLAUSE_PAUSE_MS`, `STARK_EXPERIMENT_PARTIAL_DEADLINE_MARGIN_MS` | 0/24 qualified (36/72 median-only) | [Standard screen](evaluation/mac_followup_20260910/standard-screen-result.md) |
| Spanish Parakeet STT (vs mlx-whisper large-v3-turbo) × {E4B, E2B} | `--stt-backend parakeet-mlx` for ES | 0/2 (queue-wait and update-gap tails) | [Spanish Parakeet screen](evaluation/mac_followup_20260910/spanish-parakeet-result.md) |
| CPU Lite partial cadence 0.9 s / 1.2 s × {EN, ES} | `--partial-interval` | 0/4 (preview coverage loss, tails) | [Lite cadence screen](evaluation/mac_followup_20260910/lite-cadence-result.md) |
| CPU Lite deadline margins 100 / 250 ms × {EN, ES} | `STARK_EXPERIMENT_PARTIAL_DEADLINE_MARGIN_MS` | 0/4 (STT stage-queue and delivery tails) | [Lite deadline screen](evaluation/mac_followup_20260910/lite-deadline-result.md) |
| CPU Whisper base (vs small) | Lite STT model size | rejected on WER in both languages | [CPU STT comparison](evaluation/mac_followup_20260910/cpu-stt-comparison.md) |
| Gemma 4 MTP / assistant drafter (`--mts`), incl. the RoPE-offset patch | `--mts`, `engines/mlx_spec.py` | 31 % acceptance, medium p50 ≈ 0.96×; off; #177 closed not-planned | [MTP notes](mlx_mtp_notes.md), [v2026.13 MAC_LATENCY §3](archive/v2026.13/MAC_LATENCY.md) |
| 0.4 s partial cadence; 12 CT2 threads | `--partial-interval 0.4`; CT2 `intra_threads` 12 | both worse (GPU/CPU contention) | [v2026.13 MAC_LATENCY §5](archive/v2026.13/MAC_LATENCY.md) |
| E2B OptiQ as speculative draft for E4B, γ = 1 / 2 / 3 (isolated text bench) | `STARK_EXPERIMENT_DRAFT_MODEL_ID`, `_DRAFT_TOKENS` | byte-identical but canary-length gain below the 15 %/150 ms gate | [overnight L2](evaluation/overnight_20260911/L2-e2b-draft/README.md) |
| `draft_g3` live (E2B draft γ=3) and `serial_finals` (no STT/translation overlap), 360 s clips | same draft knobs; `STARK_EXPERIMENT_SERIAL_FINALS` | draft: STT starved on the 18 GB budget, previews −30 %, p95 ×2–3; serial: overlap rare, waiting only hurts | [tail screen 2026-09-11](evaluation/followup_20260911/X-tail-screen/README.md) |
| Series 3 arms (2026-09-12): `marian_threads_2`, `max_utterance_6`, `partial_recheck_translation` | `STARK_TRANSLATE_MARIAN_INTRA_THREADS=2`; `STARK_VAD_MAX_UTTERANCE=6.0`; `STARK_EXPERIMENT_PARTIAL_RECHECK_TRANSLATION=true` | all REJECTED on G1 on both clips: threads-2 raised the Gemma p95 (+16 % A, +6 % B); the 6 s cap lowered medians but raised the clip A tail and failed its quality guard (20 % concatenated WER, duplicates); the partial re-check cut the clip A Gemma p95 by 8.8 % (below the 15 %/300 ms gate), nothing on B, previews −7…−13 % | [series 3 L-B](evaluation/series3_20260912/LB-tail-screen/README.md) |
| Series 4 (2026-09-12) engineering change, not an arm — P1 runtime fixes: keep-warm after the final, first stream token at 1, hash-pinned Parakeet joint scalar decode at load; Metal wired limit at load **rejected** (opt-in only) | `STARK_WARMUP_AFTER_FINAL`, `STARK_STREAM_FIRST_TOKEN_BATCH_SIZE`, `STARK_PARAKEET_JOINT_EVAL` (all on by default), `STARK_MLX_WIRED_LIMIT` (off) | merged on the paired identity screen (byte-identical finals 6/6 pairs, tail/preview/memory gates pass): Gemma-silence first-token p50 −10.8 % (A) / −7.5 % (B), final STT p50 −23 % / −13 %, payload-ready p50 −8.9 % / −2.4 %; the wired limit showed no speed effect and +3.8 GB peak RSS, so it stays off | [series 4 P1](evaluation/series4_20260912/P1-runtime/README.md) |
| Series 4 (2026-09-12) arm `partial_reuse` at 100 / 300 ms — the final reuses the last emitted partial's STT for silence finals | `STARK_EXPERIMENT_PARTIAL_REUSE_MS` (0 off; opt-in `partial_reuse_keep_confidence` variant merged in #219 on 2026-09-12, unscreened) | both REJECTED: Gemma-silence first-token p50 −18…−24 % and payload-ready p50 −12…−22 %, but the text guard failed on the denser clip (EN WER 2.7–6.5 %, ES 3.7–8.0 % vs the 3 % guard; +3 finals per run at 300 ms), reused finals lose the Marian route (all-silence median only −6 % / 0 % on clip A) and the clip A first-token p95 (+15 % / +24 %) and cut p95 (+12 % / +26 %) regressed; clip B tails improved | [series 4 P2](evaluation/series4_20260912/P2-arm-screen/README.md) |
| Glossary few-shot prompt variants `_gloss` / `_gloss2` for E4B, E2B and Riva MT (2026-12-18) | glossary block in the MT prompt (`-c 1024 -np 1`) | FAILED on every valid pair (the first `_gloss` E4B arms are void: prompt echo); no pair earned a claim past the guardrails | [dev_v2 gates](evaluation/eval_v2/dev_v2_gates_20261218.md) |
| Silero VAD 6.3 vs 6.2.1 at thresholds 0.3 / 0.4 (2026-12-19) | Silero VAD version | not adopted: more spurious, extra and early ends at a matched missed rate; lane closed | [endpoint screen §5](evaluation/eval_v2/cohere_speed_endpoint_20261219.md) |
| Cohere 2B decoder LoRA r16 / alpha 32, one epoch (2026-12-19) | `--opt lora=<adapter>` in `evals/stt_candidates/cohere.py`; `training/train_cohere_lora.py` | REJECTED vs Cohere default on the FLEURS WER guardrail (bound +0.0060, limit +0.0050); EN WER worse but inside the guardrail. A new arm needs a fixed recipe and label source, not new hyper-parameters | [Cohere speed and LoRA board](evaluation/eval_v2/cohere_speed_lora_20261220.md) |
| Gemma 4 E2B / E4B audio input as STT, exploratory stride-5 smoke (2026-12-20) | `gemma4-e2b-audio` / `gemma4-e4b-audio` in `evals/stt_candidates/gemma_audio.py` | CLOSED: worse WER than live on 5 of 6 model/set pairs (tie only E4B FLEURS), b1 p50 0.9 to 6.3 s, E4B fills 16 GB; no full screen | [stall and Gemma audio board](evaluation/eval_v2/llama_stall_gemma_audio_20261220.md) |
| llama-server RAM prompt cache off, `LLAMA_ARG_CACHE_RAM=0` / `--cache-ram 0`, CUDA replay stack (2026-12-20) | llama-server host prompt cache | CLOSED: replay identity FAILED (chunk 5 extra conf-0.0 final in 2 of 2 runs, 0 of 4 main runs); the 2 h soak shows llama RSS 557.72 MiB/h with the cache and 1.33 without. A new arm needs the STT chunk-5 nondeterminism fixed first | [soak and cache board](evaluation/eval_v2/soak_cacheram_20261220.md) |
| Seed per Whisper decode, `ctranslate2.set_random_seed(1234)` in `FasterWhisperEngine` (2026-12-20) | CUDA STT sampled temperature retry | CLOSED: replay p95 +102 ms on one of 8 pairs (allowance 100); repeatable (S1 = S2) but shows the conf-0.0 chunk-5 hallucination in 2 of 2 runs, where main drops it in 4 of 4 | [soak and cache board §6](evaluation/eval_v2/soak_cacheram_20261220.md) |
| Cohere Transcribe 2.0 (2B) as the CUDA STT, b1 re-gate vs the live control `w16-ct2-live` (2026-12-19) | `cohere` candidate, greedy, no speed options | no-promotion: passes the gate on all 3 dev sets (WER 2.67 / 2.77 / 1.82 % vs 3.69 / 4.49 / 4.60 %), but b1 p95 is 2,201 / 1,513 / 772 ms vs 580 / 500 / 354 ms and the b1 VRAM delta is about 4.1 to 4.2 times the control (4,719 vs 1,127 MiB on EN); the gate has no latency or memory guard; the EN gain is inside the silver noise floor. Open: Willem's latency budget and memory tolerance; no live-pipeline run used it | [live re-gate §2, §3](evaluation/eval_v2/stt_live_regate_20261219.md) |
| Cohere Transcribe 2.0 Nano (2026-12-17 to 2026-12-20) | `cohere-nano` candidate | CLOSED (fail): EN WER 3.96 vs 3.69 % (`wer` bound +0.0084, limit +0.0050); ES Common Voice fails term accuracy `all` (-0.0667) and `other` (-0.3750). Passes only ES FLEURS (3.45 vs 4.49 %). Not a W16 replacement | [live re-gate §2](evaluation/eval_v2/stt_live_regate_20261219.md), [term-fix re-gate §5](evaluation/eval_v2/cohere_speed_lora_20261220.md) |
| NVIDIA Parakeet TDT v3 as the CUDA STT (NeMo, CUDA graphs off), EN and ES (2026-12-18 to 2026-12-20) | `parakeet-v3` candidate | no-promotion: EN fails (WER 5.07 vs 3.69 %; term accuracy `all`, `doctrine`, `name`, `other`); ES passes only on read speech (FLEURS 4.36 vs 4.49 %, latency claim only; CV 3.13 vs 4.60 %), at b1 VRAM delta 2.5 to 2.7 times the control. Fastest model on every set (ES p95 370 / 211 ms). No STT default changes on dev results | [NeMo screen](evaluation/eval_v2/stt_nemo_and_corpus_wer_20261218.md), [live re-gate §2](evaluation/eval_v2/stt_live_regate_20261219.md) |
| NVIDIA Canary-1B-v2 as the CUDA STT (not the direct ST row below), EN and ES (2026-12-18 to 2026-12-20) | `canary-v2` candidate | no-promotion: EN fails (WER 7.40 vs 3.69 %; term accuracy `all`, `doctrine`, `name`, `book`); ES passes on WER (FLEURS 4.02, CV 3.63 vs 4.49, 4.60 %), at about 6 times the control's b1 VRAM (6,709 vs 1,127 MiB) and p95 1.5 to 2.6 times | [NeMo screen](evaluation/eval_v2/stt_nemo_and_corpus_wer_20261218.md), [live re-gate §2](evaluation/eval_v2/stt_live_regate_20261219.md) |
| IBM Granite Speech 4.1 2B (autoregressive) as the CUDA STT, stride-5 screen vs `w16-ct2` (2026-12-16) | `granite-2b` candidate (`granite-speech-4.1-2b` @ `823ca793`), batch 8, no language field | CLOSED (fail): EN WER 19.67 vs 5.19 % (delta -14.48 pp, p_holm 0.002; term classes `all`, `doctrine`, `name` regress); ES FLEURS 6.27 vs 4.26 % (p_holm 0.024). Stride 5, n = 339 / 82, ES Common Voice not run. Latency and VRAM not valid for speed claims. No re-run at stride 1, no combination | [stride-5 screen board](evaluation/eval_v2/stt_screen_granite_nemotron_20261216.md) §2, §5 |
| IBM Granite Speech 4.1 2B NAR (non-autoregressive) as the CUDA STT, stride-5 screen vs `w16-ct2` (2026-12-16) | `granite-nar` candidate (`granite-speech-4.1-2b-nar` @ `2a43cb08`, `attn=sdpa`), batch 8 | CLOSED (fail): EN WER 10.53 vs 5.19 % (delta -5.33 pp, p_holm 0.002; term classes `all`, `doctrine`, `name`, `other` regress); ES FLEURS WER 4.92 vs 4.26 % passes but `raw_wer` fails (delta -5.66 pp). Stride 5, n = 339 / 82. No re-run at stride 1, no combination | [stride-5 screen board](evaluation/eval_v2/stt_screen_granite_nemotron_20261216.md) §2, §5 |
| NVIDIA Nemotron 3.5 ASR streaming 0.6B as the CUDA STT, stride-5 screen vs `w16-ct2` (2026-12-16 to 2026-12-17) | `nemotron-3.5` candidate (`nemotron-3.5-asr-streaming-0.6b` @ `ea30d66d`), locales `en-US` / `es-ES`, batch 8 | CLOSED (fail): EN WER 13.43 vs 5.19 % (delta -8.23 pp, p_holm 0.002; term classes `all`, `book`, `doctrine`, `name`, `other` regress); ES FLEURS 7.49 vs 4.26 % (delta -3.23 pp, p_holm 0.002). Stride 5, n = 339 / 82; the first run (job 5) crashed, job 16 is the result. The 80 to 1,120 ms stream pass has no score. No re-run at stride 1 | [stride-5 screen board](evaluation/eval_v2/stt_screen_granite_nemotron_20261216.md) §2, §4, §5 |
| W16 CT2 live settings (greedy, sermon prompt) vs beam 5 without prompt (2026-12-19) | `w16-ct2-live` vs `w16-ct2` | reference: the control of the re-gates. WER 3.69 / 4.49 / 4.60 % vs 3.81 / 4.81 / 4.45 %; b1 p95 580 / 500 / 354 ms vs 1,014 / 685 / 393 ms; a small WER gain on ES FLEURS only. Not an arm for a default | [live re-gate §1](evaluation/eval_v2/stt_live_regate_20261219.md) |
| Cohere 2B `attn sdpa` and static cache without compile, EN stride-5 identity (2026-12-19) | `evals/stt_candidates/cohere.py` speed options (#341) | measurement: sdpa 0 of 339 hyps differ, b1 p95 1,925 vs 2,181 ms; static cache 8 of 339 differ, p95 2,021 ms. Too small a gain to screen alone | [speed board §1](evaluation/eval_v2/cohere_speed_endpoint_20261219.md) |
| Cohere 2B static cache + `torch.compile` (reduce-overhead), full dev sets (2026-12-19) | `cohere-sc` | no-promotion: output not identical (10 of 339 hyps), no WER change vs default (-0.02 to 0.01 pp); EN b1 p95 610 vs 2,201 ms, but the b1 VRAM delta is 5,648 to 8,832 MiB (5 to 8 times the live control), 248 CUDA-graph trees, and offline stalls up to 9.1 s | [speed board §2, §3](evaluation/eval_v2/cohere_speed_endpoint_20261219.md) |
| Cohere 2B padded 1 s buckets + warm-up, and `compile_mode=default` (2026-12-19 to 2026-12-20) | `cohere-bk` (`pad_bucket_s=1.0`, `warmup_buckets`); `compile_mode=default` | no-promotion: buckets change 335 of 1,695 EN hyps, WER stays within 0.02 pp of default; cold stall gone, EN b1 p95 663 ms, but in-process VRAM delta 8,482 MiB and warm-up 36 to 55 s. `compile_mode=default` keeps memory flat (4,599 to 4,887 MiB) but ES cold p95 is 1.3 to 1.6 times higher and first-compile stalls reach 13.4 s | [LoRA and buckets board §1, §3, §5](evaluation/eval_v2/cohere_speed_lora_20261220.md) |
| Cohere 2B buckets + `reuse_cache=true` (2026-12-20) | `reuse_cache` (#352, #354); diagnostic, not a gate | no-promotion: output identical to buckets (0 of 1,695 hyps differ), 30 CUDA-graph recordings (no re-capture), EN b1 p95 528 ms, VRAM delta 5,256 MiB (8,482 before); still 4.7 times the live control, only offline and b1 runs. Job 125 failed (inference-mode error); no result from it. Live opt-in engine: Willem's decision | [LoRA and buckets board §6, §7](evaluation/eval_v2/cohere_speed_lora_20261220.md) |
| Chunk-5 live-input diagnosis, jobs 167 to 172 (2026-12-21) | decode determinism, history, prompt, GPU co-tenancy, live 48 kHz input, stateful decimator (`feat/stateful-decimate`, `166d6b6`) | measurement, not an arm: chunk 5 is a knife-edge decode (greedy avg_logprob -0.985 vs the -1.0 fallback threshold); on the live input path it falls to sampled fallback in 50 of 50 decodes (-1.1719), and a stateful decimator only moves it to -1.1218. Seed, history, co-tenancy and concurrent decodes are each ruled out as the isolated cause. Jobs 165 and 166 are void (a closed arm run again). No re-run as confirmation | [chunk-5 board §7 to §9](evaluation/eval_v2/chunk5_identity_20261221.md) |
| E2B MT arms `e2b_q4km_v120`, `e2b_qat_v120`, `e2b_sft_v3` (2026-12-18) | llama.cpp v1.2.0 Q4_K_M / QAT / SFT v3 GGUF, dev_v2 MT gates | fail (every pair vs the b9022 control and vs `e2b_q4km_v120`); `e2b_sft_v3` fails on `sacrament` and `other` term rows, other reasons: see board. No re-run as confirmation, no combination | [dev_v2 gates](evaluation/eval_v2/dev_v2_gates_20261218.md) (Results, Findings 2 and 4) |
| E4B MT arms `e4b_q4km_imatrix_v120`, `e4b_q4km_spike_v120`, `e4b_qat_v120` (2026-12-18) | imatrix / spike Q4_K_M GGUF, QAT GGUF on v1.2.0, dev_v2 MT gates | fail vs the b9022 control (`e4b_qat_v120` also vs `e4b_q4km_v120`); imatrix ties on `sacrament` and fails the -2 pp margin (Finding 6); other reasons: see board. No re-run as confirmation, no combination | [dev_v2 gates](evaluation/eval_v2/dev_v2_gates_20261218.md) (Results, Findings 2 and 6) |
| `e4b_q4km_v120`, the v1.2.0 pin jump (2026-12-18) | E4B Q4_K_M on llama.cpp v1.2.0 vs b9022 | no-promotion; the only pair that holds every guardrail (MT no-loss evidence for the pin, no latency or VRAM budget check). No re-run as confirmation, no combination | [dev_v2 gates](evaluation/eval_v2/dev_v2_gates_20261218.md) (Results, Finding 1) |
| `e4b_sft_v3` (2026-12-18) | SFT v3 GGUF on E4B, dev_v2 MT gates | fail vs the b9022 control and vs `e4b_q4km_v120`: gains on MetricX, XCOMET, names and books, but fails `other` and `sacrament` term rows. No re-run as confirmation, no combination. `e4b_sft_v4a` (SFT v3 without verse rows, #390) is a distinct new arm, not a re-run of `e4b_sft_v3` | [dev_v2 gates](evaluation/eval_v2/dev_v2_gates_20261218.md) (Results, Finding 4) |
| Riva MT arms `riva4b_q4km_us`, `riva4b_q8_0_es` (2026-12-18) | Riva-Translate 4B Q4_K_M / Q8_0 GGUF, dev_v2 MT gates | fail vs the b9022 control: largest MetricX and XCOMET gains, but fails `sacrament` and `other` term rows (Finding 3; scripture gains are in the second board). No re-run as confirmation, no combination | [dev_v2 gates](evaluation/eval_v2/dev_v2_gates_20261218.md) (Results, Finding 3), [scripture dev gates](evaluation/eval_v2/scripture_dev_gates_20261218.md) |
| Canary-1B-v2 direct EN→ES speech translation, job 173 (2026-12-21) | `canary_ast_es` vs cascade (W16 STT, E4B Q4_K_M on b9022) | reference: worse on all 6 metrics; closed as a reference point, not an arm for a default. No re-run as confirmation, no combination | [MT baselines §2](evaluation/eval_v2/mt_baselines_20261221.md) |
| llama.cpp b10883 product build vs b9022, job 174 (2026-12-21) | `control_e4b_q4km_b10883`, `--cache-ram 0` | measurement, not an arm: no metric differs after Holm; 2 term rows flagged (`en-es:all`, `sacrament`), judged scorer TBD (see board). The A/A of job 176 shows the flags are a build effect (§5). No re-run as confirmation | [MT baselines §3, §5](evaluation/eval_v2/mt_baselines_20261221.md) |
| `e4b_sft_v4a`, the SFT v3 recipe without verse rows, job 179 (2026-12-21) | E4B Q4_K_M GGUF on b10883, dev_v2 MT screen, unjudged terms | CLOSED: R1 scripture not cured (MetricX-XL ref and XCOMET-XL are losses against both `control_e4b_q4km_b10883` and legacy `e4b_q4km_v120`); sermon gain kept; term flags on `other` and `sacrament`. No judges, no gate. No re-run as confirmation, no combination | [SFT v4a and tc-big board §3](evaluation/eval_v2/sft_v4a_tcbig_20261221.md) |
| `marian_ct2_tcbig`, `Helsinki-NLP/opus-mt-tc-big-en-es` as published (pin `8f4d4924`), job 180 (2026-12-21) | Marian CT2 EN→ES preview model vs base `marian_ct2_base` | CLOSED: the published vocabulary has no `Ú`, `Ó`, `Í`, `Ñ`, `ü`, `Ü` pieces and no byte fallback, so it cannot write them ("ltima Cena"); sermon MetricX-XL ref and XCOMET-XL gains do not lead to a default; a repaired vocabulary would be a new arm. No re-run as confirmation | [SFT v4a and tc-big board §4, §5](evaluation/eval_v2/sft_v4a_tcbig_20261221.md) |

Note on the allocator arms: `STARK_EXPERIMENT_MLX_CACHE_MB` was applied process-wide by the Gemma loader when
those arms ran (Gemma loads last), so they were real screens; PR #214 only made the STT loaders and workers
consistent with it.

## What is known about where the time goes

- Silence-final medians on the promoted runtime: fixed 0.5 s silence trigger + Parakeet ≈ 0.4 s + Gemma E4B
  ≈ 0.75–1.0 s for Gemma-routed finals (14–19 tokens at 31–35 tok/s); Marian-routed finals are already
  sub-second at the median ([L1 + correction](evaluation/overnight_20260911/L1-silence-stages/README.md),
  [tail screen](evaluation/followup_20260911/X-tail-screen/README.md)).
- The first translated tokens reach the wire about 1.1–1.2 s after speech end (p95 ≈ 1.3 s), versus 1.6–2.0 s
  for the payload-ready number the goal measures ([L-C](evaluation/series3_20260912/LC-first-token/README.md)).
- Control tails are translation-dominated (worst decile: Gemma call > 800 ms in 95–100 %, STT in 14 %); ~86 partial
  STT calls per 360 s run start while a Gemma translation is active.

## Attribution answers (series 3 L-A)

Answered by [series 3 L-A](evaluation/series3_20260912/STATUS.md) with `tools/stt_overlap_attribution.py` on traced
control runs: how much of slow Gemma decode overlaps partial STT; how much of slow final STT overlaps another
chunk's decode; isolated vs live Gemma tokens/s; process CPU during decode with Marian previews; the share and
cost of smart/hard-cut finals. Arms ran only where the mechanism was measured; all three admitted arms were rejected (row above). Every hypothesis that keeps the model, the token count and the goal's metric is now closed; the remaining levers are a smaller/faster final model with quality review, fewer output tokens, or restating the goal on the first-token measure. Series 4 (2026-09-12) added the output-identical P1 runtime fixes (first-token p50 −8…−11 %, final STT −13…−23 %, merged) and closed partial reuse (text guard) and a semantic end-of-utterance classifier (no separation); the confidence-preserving reuse variant is the one open branch, contingent on a human judgement of the listed text differences.

## Harness controls and attribution

`STARK_EXPERIMENT_PARTIAL_RECHECK_TRANSLATION` defaults to `false` and accepts
`true`, `false`, `1`, or `0`. When enabled, partial workers recheck translation
activity before physical STT and count `partial_suppressed_translation_running`
with the utterance identity. Queued work suppressed here emits no preview.
`STARK_EXPERIMENT_MLX_CACHE_MB` now reaches the STT loaders and both spawned
workers consistently; its default is still 256 MiB. No default is promoted.

With `STARK_EXPERIMENT_TRACE=true`, physical STT and final translation records
include calling-thread `cpu_ms` alongside wall time. This excludes GPU work and
CPU used by other native threads; multiprocess wrappers measure parent IPC work.
`first_stream_token` marks the first callback batch per chunk, not a browser ACK
or necessarily token 1. `tools/stt_overlap_attribution.py --diagnostics DIAG.jsonl
--output report.json --markdown report.md` reports union overlap durations,
slow/normal buckets, and endpoint cohorts. Repeat `--diagnostics` for comparable
runs; truncated traces undercount overlap, and overlap alone is not causation.

Clip preparation accepts `--prepare --source NAME.wav --clip-key KEY` to write a
single-entry `manifest_KEY.json`. Keys allow letters, digits, `_`, and `-`.
The Spanish fixture retains its zero-offset special case.

## Eval v2 re-baseline of the MT artifacts (2026-12-16)

Report: [`evaluation/eval_v2/rebaseline_20261216.md`](evaluation/eval_v2/rebaseline_20261216.md).
Evidence only. No arm was re-run as a confirmation and no default changes. The 17 existing
MT artifacts were re-scored on the Eval v2 `dev` sets (MetricX-24 XL, COMET-22, chrF++, term suite,
pairwise judges). XCOMET-XL and CometKiwi are not available, so no gate is complete.

Ranking changes against the 8-sentence canary (MetricX-24 XL ref, `mt_sermon_en_es` and `mt_scripture`):

- 12B QAT is clearly first (+0.62 MetricX points, judges 0.71 and 0.73) at 1.93 times the control p50.
- The spike model is second on sermons (+0.39) and the judges prefer it a little; the canary had rejected it.
- E4B Q4_K_M imatrix and IQ4_XS imatrix are not worse than Q4_K_M; imatrix is a little better.
  IQ4_XS is not significantly different from Q4_K_M. The old IQ4_XS and imatrix rejections used the canary.
- v1, v1.1 and v2-cpo rank last among the E4B arms; v2-cpo loses to the control with both judges.
- The 1.2.0 pin jump is not different in quality (chrF +0.36, judges 0.50), with p50 -4 % and 0.44 GB less VRAM.
- The term suite is not saturated (weakest arm 85 to 90 %). The ambiguity set separates the arms.
