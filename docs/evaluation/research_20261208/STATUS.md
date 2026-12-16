# Research board — 2026-12-08 (plan for the A–E development push)

- **Run id:** research-20261208 · **Base:** `main` @ `624ea3d` · **Machine:**
  MacBook M3 Pro 18 GB (read-only work; no model load, no install, no audio).
- **Scope:** research and planning only. No code change. Five goals:
  A runtime acceleration on Mac and NVIDIA · B refactor for performance · C
  library upgrades ·
  D snappy and robust features · E a working Docker image, or an installable and
  upgradable package for lay volunteers.
- **Method:** three read-only repository surveys and eight web research reports
  (one per topic), then a
  reconciliation against the [closed-arm
  registry](../../latency_next_experiments.md) and
  [`backlog.json`](../../backlog.json).
  A last pass checked eight load-bearing facts against primary pages (table
  below).
- **Survey base:** the three repository surveys read the local checkout at
  `a701f6b`, which was seven commits behind
  `origin/main` (#226–#232, all dated 2026-11-11). The facts these files depend
  on were re-checked at `624ea3d`:
  file sizes and line numbers, the Mac constraints file (122 pins,
  `mlx-optiq==0.4.34`), the display reconnect constant,
  the release workflow assets, the broadcast path and the closed streaming arm.
- **Source rule:** web findings are leads, not facts. Most come from release
  pages, model cards, issues and blogs.
  A number without a primary source is marked "lead". Do not copy a lead into a
  guide or a default.
  Each topic file has a "not verified" list.

## Decisions (Willem, 2026-12-08)

| Topic | Decision |
| --- | --- |
| Where the plan lives | This board, the [roadmap](../../roadmap.md) section "Next development push", and new backlog items. |
| Model scope for screens | Screens may try NVIDIA Nemotron models, pinned community MLX ports and Core ML ports of allowed models, and Apple on-device APIs (SpeechAnalyzer, Translation, Foundation Models). No Chinese-origin models. Defaults still change only after a declared screen passes and a human reviews. Recorded in the [registry](../../latency_next_experiments.md) header; the `AGENTS.md` model list is unchanged (it is at its 200-line limit). |
| Signing and distribution | Apple Developer Program (apply for the nonprofit fee waiver first), paid Windows code signing, wheels on GitHub Releases as a private index. |
| NVIDIA target | A2000 Ada 16 GB desktop = development and benchmark machine. RTX 2070 8 GB church PC = production target. |

Not yet decided: whether the volunteer path is a new tray shell (Tauri) or the
existing PyApp + MSI and launchd
path finished (see [E](E-packaging.md)). Item priorities and the step order in
the roadmap are proposals.

## Topic files

| File | Goal | Main result |
| --- | --- | --- |
| [A-acceleration.md](A-acceleration.md) | A | The Mac model-preserving levers are closed. New levers: move STT off the GPU (Neural Engine), a streaming-trained STT model (NVIDIA Nemotron), smaller or re-quantized finals. Windows: llama.cpp CUDA plus CT2. |
| [B-refactor.md](B-refactor.md) | B | Split the 6,527-line `dry_run_ab.py` into a `pipeline/` package behind `engines/factory.py`, one identity screen per step. |
| [C-libraries.md](C-libraries.md) | C | Move to Python 3.12 with a `uv` lock, then bump in four groups through the existing replay gate. Hold list for packages that block. |
| [D-robustness.md](D-robustness.md) | D | Websocket keepalive and resync, slow-client isolation, capture recovery instead of session failure, loop-lag and stage histograms, 2 h soak. |
| [E-packaging.md](E-packaging.md) | E | Docker cannot use the Mac GPU or microphone. Keep it as a Linux/WSL server option. Volunteer path: signed app with a first-run `uv` bootstrap. |

## Reconciliation with the registry and backlog

Tags: **CLOSED** = row in the closed-arm registry (never re-run or combined) ·
**BUILT** = exists on `main` ·
**OPEN** = existing backlog item · **NEW** = not screened before.

| Candidate from the research | Tag | Reference |
| --- | --- | --- |
| Gemma 4 MTP drafter on MLX | CLOSED | registry row "Gemma 4 MTP / assistant drafter" (31 % acceptance, ≈ 0.96×) |
| E2B as speculative draft; serial finals | CLOSED | registry rows L2, tail screen 2026-09-11 |
| Spanish Parakeet (`mlx-community/parakeet-tdt-0.6b-v3`) | CLOSED | registry row "Spanish Parakeet STT"; [screen](../mac_followup_20260910/spanish-parakeet-result.md) |
| Incremental STT: `rolling_6s`, and `streaming_stt` (parakeet-mlx `transcribe_stream` through `StreamingPreview`); `prefix_cache` | CLOSED | registry row "14 experiments" |
| Process supervision, work lease, isolated capture child, health channel, `--multiprocess` | BUILT | `docs/operator_reliability.md`, `workers.py` |
| Per-message sequence (`event_id`) on captions; per-client send queues (only in the closed `async_captions` arm) | BUILT | `dry_run_ab.py` `broadcast` L4184 |
| CUDA latency proposal on the A2000 | OPEN | `cuda-latency-proposal` |
| Native Windows / RTX 2070 with `lite-cuda-8gb` (E2B) | OPEN | `rtx2070-native-validation`, `lite-cpu-inference` |
| Live microphone stall | OPEN (P0) | `mac-live-mic-stall` |
| English STT on the Apple Neural Engine (Core ML Parakeet) | NEW | `mac-ane-stt-offload` |
| NVIDIA Nemotron cache-aware streaming STT. The closed `streaming_stt` arm ran Parakeet TDT (an offline model) through parakeet-mlx's streaming API; Nemotron is a different model trained for chunked streaming with a fixed right context. A screen must still state this distinction. | NEW | `nemotron-streaming-stt-screen` |
| Final model size or quant (E4B QAT, NVFP4, E2B for some routes) | NEW (registry's own open lever) | `final-model-quant-screen` |
| E4B finals on the RTX 2070 (beyond the E2B `lite-cuda-8gb` tier) and Windows latency numbers | NEW | `windows-native-cuda-stack` |
| MLX 0.32.5 / mlx-lm 0.32.2 / parakeet-mlx 0.8.0 bump | NEW (identity screen) | `deps-mlx-group` |
| `dry_run_ab.py` split | NEW (identity screens) | `pipeline-module-split` |
| Websocket keepalive, snapshot on connect, reconnect backoff | NEW | `ws-keepalive-resync` |
| Stable-prefix display for previews | NEW | `display-stable-prefix` |
| Signed app with `uv` bootstrap, signing | NEW | `volunteer-installer`, `code-signing` |

A Gemma 4 MTP retry is not proposed. If MLX 0.32.5 (split-K quantized kernels
"aimed at speculative decoding", lead)
changes the mechanism, a new hypothesis must state the mechanism and get
Willem's ruling first.

## Primary-source checks (2026-12-08)

| Claim | Result | Source |
| --- | --- | --- |
| mlx latest 0.32.5; mlx-lm latest 0.32.2 | confirmed (upload dates not read) | `https://pypi.org/pypi/mlx/json`, `https://pypi.org/pypi/mlx-lm/json` |
| parakeet-mlx latest 0.8.0; mlx-whisper latest 0.4.3, uploaded 2025-08-29 | confirmed | `https://pypi.org/pypi/parakeet-mlx/json`, `https://pypi.org/pypi/mlx-whisper/json` |
| numpy 2.5.5 requires Python ≥ 3.12 | confirmed for 2.5.5 | `https://pypi.org/pypi/numpy/json` |
| ctranslate2 latest 4.9.2; CUDA 13 wheels | version confirmed; CUDA target of the 4.9.2 wheels TBD (classifier lists CUDA 12.4 only; issue #1933 still open; one unverified comment says CUDA 13 wheels exist) | `https://pypi.org/pypi/ctranslate2/json`, `https://github.com/OpenNMT/CTranslate2/issues/1933` |
| `nvidia/nemotron-speech-streaming-en-0.6b` exists; chunks 80/160/560/1120 ms; NVIDIA Open Model License; 2026-03-13 checkpoint | confirmed | `https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b` |
| Apple fee waiver open to nonprofits | confirmed; the page does not say whether it covers Developer ID or notarization (ask Apple) | `https://developer.apple.com/support/membership-fee-waiver/` |
| Gemma 4 MTP drafters announced 2026-05-05 | confirmed | `https://blog.google/innovation-and-ai/technology/developers-tools/multi-token-prediction-gemma-4/` |

## Repository facts that shaped the plan (at `624ea3d`)

- `dry_run_ab.py` has 6,527 lines. It holds the loop, every pool, the model
  loaders, backend wrappers and much
  module-level state. The MLX pool has 2 workers (STT of chunk N+1 overlaps
  translation of chunk N); VAD runs in its own thread.
- Standard silence finals p50/p95 1458.7/3283.2 ms (`760e948` cohort, n = 401,
  before the series 4 fixes;
  `caption-delivery-goal` notes in [`backlog.json`](../../backlog.json)); first
  translated tokens at p50
  1.13–1.21 s after speech end ([registry](../../latency_next_experiments.md)).
  About 86 partial STT calls per 360 s run start while a Gemma translation is
  active.
- Only the Mac runtime has a lock (`constraints/macos-arm64-py311-runtime.txt`,
  122 pins). CI runs Ubuntu only, without MLX or Torch.
- The Docker build was fixed in #203/#204 and the networking in #227, but the
  image is CUDA 12.6 `CUDA_ARCHS=89` only (no RTX 2070, sm_75),
  installs `.[cuda]` without a lock, and has never run on a GPU host.
- #226 made the bare `stark-translate` command start the operator, which removes
  one blocker of the Windows MSI shortcut.
- GitHub Releases carry mac, windows and nvidia zip bundles; no wheel (the wheel
  build is in the gated `pypi.yml`).
- The repository is public with a proprietary license, so free OSS signing
  services (SignPath Foundation) do not apply.
- No backlog item existed for the refactor or for display responsiveness.
