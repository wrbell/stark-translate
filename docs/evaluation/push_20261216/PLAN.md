# WSL foundation push, 2026-12-16 to 2027-01-15 (plan)

Approved plan, copied verbatim from the planning session. Status lines are appended below it as lanes land.


## Context

The roadmap plan is draft **PR #234** (A–E push, 2026-12-08). It sits on top of earlier model work that was never run:

- the WSL pipeline refresh (`docs/wsl_pipeline_refresh.md`): Phase 4, W17, E4B domain SFT, Parakeet;
- the CUDA latency proposal (`docs/cuda_latency_proposal.md`), whose scripts are unexecuted;
- the Gemma tuning v3 directions (`docs/gemma4_tuning/v3_directions.md`).

We have the A2000 Ada to ourselves for a month and freed disk, so we rebuild from the foundation up.

A new research pass (2026-12-16: five agents covering STT, MT, runtime, eval method and a repo eval audit) changed the plan in two ways.

1. **The evals cannot judge the models.**
   - Most model decisions rest on an **8-sentence substring canary**: one flip is 12.5 points, and a valid synonym fails.
   - The sermon bench references are DeepL output and are **contaminated**: 210/480 bench strings, and all 32 bench sermons, are in the training data.
   - No human sermon references exist in either direction, and there is **no Spanish STT eval**.
   - STT gates use 41 short clips. No comparison has a CI or significance test.
   - Rebuilding the evals is therefore the foundation, before any model screen.
2. **Better models exist inside policy.**

   | Candidate | What it is | Why it matters |
   |---|---|---|
   | **NVIDIA Nemotron 3.5 ASR Streaming 0.6B** (2026-06) | Cache-aware streaming, EN+ES with language ID | FLEURS ES 4.1%, EN 7.9% |
   | **Gemma 4 QAT Q4_0** E4B/E2B (official GGUFs) | Quantization-aware weights from Google | May recover the terminology that PTQ lost |
   | **Gemma 4 12B** QAT (~7 GB) | Larger Gemma 4 | Likely the largest quality jump |
   | **NVIDIA Riva-Translate-4B-Instruct-v2** | An in-policy MT specialist | Not yet measured against Gemma |
   | **llama.cpp b13385** (we pin b10883) | Newer runtime build | The Gemma 4 FA crash is fixed (#24400 → #25148) |
   | **CTranslate2 4.9.3** | Newer CT2 | Whisper-encoder flash attention |
   | **Silero VAD 6.3** | Newer VAD | End-of-speech delay ≈ 0, but needs re-tuning |

### Decisions (Willem, 2026-12-16)

- No Gemma MTP on CUDA.
- No RTX 2070 this month; prepare a kit for it instead.
- The GPU is free, so batch GPU runs without asking.
- **Sonnet subagents** ship in parallel.
- **≤ 15 min of automated tests per commit.**
- Worktrees, venvs, caches and builds go **on E:**, never the WSL root (which lives on C:).
- **Policy widened for screens:** Cohere Transcribe 2.0 and IBM Granite Speech 4.1 join Google, OpenAI, NVIDIA (incl. Nemotron/Riva), Helsinki-NLP and Apple. There are still no Chinese-origin models.
- **No human evaluation anywhere.** The project's old human gates (bilingual review, spot reviews, label approval, default sign-off, display look review) are replaced by **LLM judges: Gemini "hydrogen" and "neon" through `agy`**. They are used everywhere an LLM can do the job: references, MQM, label approval, default sign-off, and screenshot judging of displays. `codex` and `claude` are only an occasional bias cross-check on small samples. Defaults change when a declared screen passes its automatic gates, including the hydrogen + neon verdict.
- **Merge without Willem.** Opus merges every PR once its local gate passes.
- **GitHub Actions CI is down indefinitely.** A local gate (`scripts/ci_local.sh`, ≤ 15 min) replaces it. Merges use `gh pr merge --squash --admin --delete-branch`, because the required checks (lint, test 3.11/3.12, security) can never report. The memory note `feedback_auto_merge` must be updated to match.
- **References:** no paid translation and no Deepgram spend.
- **Tiered defaults** go on a **nano / mini / standard / heavy** ladder. Today's profiles are `standard`, `lite-cpu`, `lite-cpu-quality` and `lite-cuda-8gb` in `stark_translate/profiles.py`.

### Repository and machine state

- The checkout is on `latency/imatrix` (May), 239 commits behind `main`. v2026.7–11 already landed on `main`.
- `main` CI is red: the GitHub runner's `import sounddevice` raises PortAudio -9999 in `tests/test_lite_profiles.py`. This blocks every PR.
- `~/stt_train_env` and the HF cache are gone.
- Data lives on D: (`/mnt/d/Data/stt-data/`, including 329 Deepgram transcripts).
- W16 LoRA is at `whisper_ablation/W16_mixed_w7`.
- `models/` holds 12 GGUFs. Docker is not installed in WSL.

---

## Operating model

**Storage on E:.**
- Data stays on D:.
- A sourced `/mnt/e/code/stark-env.sh` sets:
  - `HF_HOME=/mnt/e/cache/hf`
  - `UV_CACHE_DIR=/mnt/e/cache/uv` and `UV_LINK_MODE=copy`
  - `PIP_CACHE_DIR`, `TORCH_HOME`, `TMPDIR` under `/mnt/e/cache` and `/mnt/e/tmp`
- Venvs: `/mnt/e/venvs/{stark-cuda312,stark-train312,stark-nemo,stark-eval}`.
- Builds go in `/mnt/e/build/llama.cpp-<tag>`.
- Worktrees are created with `git worktree add /mnt/e/code/stark-wt/<lane>`.
- Check `git worktree list` and `du -sh ~` weekly.
- `~/llama.cpp` (b9022) stays as the rollback until the pin gate passes. Then Willem decides whether to delete it.

**Agents.**
- **Opus (main)** orchestrates:
  - writes every Sonnet brief;
  - owns the **single GPU queue** (training overnight, screens in the day, one job at a time);
  - reads every diff that touches defaults, engines, evals or audience-visible output before merging;
  - merges.
- **Sonnet subagents** (`Agent`, `model: "sonnet"`) run 4–6 at a time, one lane each, each on its own branch in its own E: worktree.
  - Each brief contains: the goal, the files, the backlog acceptance, the closed-arm registry (`docs/latency_next_experiments.md`), the model policy, the test budget and `stark-env.sh`.
  - Sonnet agents write GPU jobs as scripts for Opus's queue and never start the GPU themselves.
  - A Sonnet agent opens a PR (conventional commits) only after `scripts/ci_local.sh` passes, and pastes the gate output into the PR body.
  - Opus merges with `gh pr merge --squash --admin --delete-branch`. When merges conflict, rebase and re-run the gate.

**Local gate in place of CI, ≤ 15 min per commit.** `scripts/ci_local.sh` is a new script, written in Phase 0.
1. `ruff check` and `ruff format --check` on the changed files.
2. `mypy` on the touched packages, if it takes under 2 min.
3. `bandit` on the changed files.
4. `pytest -x -q -n auto` on the tests mapped to the touched modules (by name and by import grep), under `timeout 900`.

Run `pip-audit` only on PRs that change dependencies. Add `pytest-xdist` and `pytest-timeout` if they are missing.

Additional rules:
- **Nightly full suite:** a CPU job in the background on `main`, writing `/mnt/e/logs/nightly/<date>.txt`. It never blocks a merge. A red result turns into a fix lane the next morning, or a quarantine (`skip` + issue) for flakes.
- The broken GitHub-runner PortAudio test needs no fix while CI is down. It is only fixed if it also fails locally.
- **Evals and screens are evidence, not tests.** They run in the GPU queue and gate **default changes**, never commits.

---

## Phase 0 (Dec 16–17): ops foundation

| Lane | Owner | Work |
|---|---|---|
| L0 | Opus | Sync: `git fetch`, `switch main`, pull. Write `stark-env.sh` and `scripts/ci_local.sh`, and time the full suite once. Update the memory notes: CI down, merge with `--admin`, no human evals, hydrogen + neon judges, storage on E:. Rebase #234 and add the month-plan note, the policy widening (registry header), the tier ladder and the "LLM judges replace human gates" rule. Then merge #234. |
| L0b | Sonnet | `evals/llm.py`, a thin wrapper around `agy -p --model <hydrogen\|neon> --output-format json --json-schema …`. The real model ids are found on the first call. It adds retries, rate limits, a content-hash cache under `/mnt/e/cache/llm_judge/` and a cost/latency log. Every later eval lane uses it. |
| L1 | Sonnet | Py3.12 `uv` venvs on E:. Freeze the **replay baseline** on today's stack (setup/doctor EN+ES, `--audio-file` replays, pip-audit). Commit a universal `uv.lock` (Linux validated, Mac half pending). Backlog: `deps-py312-uv-lock`. |
| GPU | Opus | Build llama.cpp at **latest (≈ b13385)** with sm_89 and sm_75 in `/mnt/e/build`. Bump CT2 to 4.9.3. |

## Phase 1 (Dec 17–23): Eval v2, the foundation of every later decision

New package `evals/`. Its data lives at `/mnt/e/data/eval_v2/`, with a hash registry committed in the repo. Lanes E1–E7 run in parallel on Sonnet. Opus writes the design doc `docs/evaluation/eval_v2/DESIGN.md` first. Hydrogen and neon critique the doc, and Opus folds their critique in. **No human annotation or review at any step.**

| Lane | Deliverable |
|---|---|
| **E1 splits and decontamination** | Sermon-level splits keyed by video id. The 16 post-cutoff sermons in `stark_data/eval_fresh_*` and the Deepgram transcripts become the frozen **test** set; a disjoint set becomes **dev**. Every training builder (`deepl_sermon_pairs_*`, the Whisper datasets, the Gemma SFT corpora) refuses eval sermons, enforced with a shared exclusion list plus a test. Rename the `eval_fresh_dataset/train` trap. Retire the DeepL 480-pair bench as an eval and update `docs/data_provenance.md`. Verses are split by book and chapter, not at random. |
| **E2 MT test sets** | **EN→ES sermon set of ~700 segments** from the test sermons, stratified: scripture quotes ~100, names ~80, idioms and assembly jargon ~100, sentences > 40 words ~100, ASR-noisy ~150, plain speech for the rest. Each segment carries the gold source (Deepgram) **and** the W16 ASR output, for cascade scoring. **References:** a multi-reference panel. **Hydrogen** and **neon** each translate with the Tier-2 glossary in the prompt, and each then post-edits the other's output. That gives two to four references per segment. Hydrogen + neon adjudicate segments where the panel disagrees on meaning, and segments that still disagree are dropped. A cross-check reference from `codex` on 10% of segments measures how much the references favor Google-style output. **ES→EN set of ~400 segments:** Spanish source comes from LLM back-translation of held-out EN sermons (marked as translationese) plus any real Spanish speech text available; the references are the original English. The scripture stratum is the 500 verses split by book. |
| **E3 terminology suite** (replaces the 8/16/18 canaries as a gate) | ~400 real sentences mined from the held-out transcripts that contain `tier2_master` (229) terms. Each term has **accepted variants and forbidden variants**, with lemma matching through spaCy `es_core_news_md`. A ~60-item **context-ambiguity set**: James→Jacobo vs Santiago, covenant pacto vs alianza, breaking of bread. Scores: term accuracy k/n with a Wilson CI, McNemar for paired runs, and document-level term consistency. The old canaries stay as a fast smoke subset only. |
| **E4 STT sets** | **EN:** a primary gate on the 2,706 fresh chunks (16 sermons), plus **long-form WER** per test sermon. **ES (new):** FLEURS-es and Common Voice es test slices, plus any Spanish service audio, with a 3-system consensus transcript (Nemotron 3.5, Whisper, and hydrogen through `agy` with the audio attached, if the CLI accepts audio) marked "silver". Neon adjudicates the disagreements. Neon also audits the EN Deepgram references on the error-heavy clips to estimate the oracle's own error. **Metrics:** normalized WER (Whisper normalizers, as on the Open ASR Leaderboard) plus raw cased and punctuated WER; glossary-term and name recall. Bootstrap is **by sermon**, not by clip. Remove the regex-fallback normalizer and fix the manifest tier counts. |
| **E5 metrics, stats and harness** | `evals/run.py` with tiers. **Metrics:** MetricX-24 Hybrid **XL bf16** (screen) and **Large** (smoke), both Apache-2.0; **XCOMET-XL**; CometKiwi-23-XL (QE only, never also used to select training data); chrF++; COMET-22 kept for continuity. **Stats:** paired bootstrap over segments (1–10k resamples) with Holm correction, reporting the effect size and 95% CI. **Streaming metrics:** time to first token, final latency p50/p95/p99, partial stability and flicker per second, and StreamLAAL/YAAL (OmniSTEval) as secondary. Each result plots quality against latency to show the **Pareto frontier**. A **pilot run** measures the SD of the paired deltas, and the set sizes are recomputed from it. |
| **E6 LLM-judge MQM and pairwise** | `evals/judge_mqm.py`: **hydrogen and neon** both annotate GEMBA-MQM-style error spans (accuracy, fluency, terminology, style; minor/major/critical). `evals/judge_pairwise.py`: blinded, order-swapped A/B preference by hydrogen and neon, scored with a sign test. Results are cached by hash, and inter-judge agreement (κ) is reported. Bias guard against Gemma self-preference: report the agreement between the judges and MetricX/XCOMET, and send the 10% codex sample to a cross-judge. Replaces the P4 bilingual packet and every "Willem reviews" step. |
| **E7 judged UX** | `evals/judge_display.py`: Playwright screenshots or recordings of each display mode during replay (stable-prefix on and off, reconnect). Hydrogen judges readability and flicker against a rubric, alongside the numeric flicker and stability metrics. Replaces the human look review. |

**Eval tiers:**
- **Smoke** (≤ 5 min, may run per commit on eval code): 80 MT segments with MetricX-L, 150 term items, 8 STT clips and latency p50.
- **Screen** (20–40 min GPU, per candidate): the full sets, MetricX-XL plus XCOMET-XL, the term suite, the 2,706-chunk STT set, cascade scoring, bootstrap, plus **hydrogen + neon pairwise on 200 segments**.
- **Release:** the screen plus **hydrogen + neon MQM on ~300 segments**, with ~300 STT segment audits.

**Automatic default gate (no human):**
- The candidate is not significantly worse on any automatic metric (the 95% CI excludes a loss).
- No critical term class gets worse.
- Hydrogen and neon both prefer the candidate or call it a tie: the sign test is not a significant loss, and the MQM major+critical count is ≤ control.
- Latency and VRAM stay within the target tier's budget.

If the gate passes, Opus flips the default and merges.

**Re-baseline (GPU, end of Week 1):** re-score **every existing artifact** on Eval v2:
- the 12 GGUFs in `models/` (Q4_K_M, IQ4_XS, imatrix, spike, v1, v1.1, v2-cpo);
- W16 CT2;
- stock turbo;
- Marian.

This re-scores artifacts and re-runs no arm. The IQ4_XS/imatrix and v2-cpo decisions were made on 1–3 canary words. The corrected rankings go into the registry.

## Phase 2 (Dec 23–30): model screens on Eval v2 (GPU by day)

**STT** (CUDA; Nemotron, Cohere and Granite each get their own venv):

| Candidate | Screen detail |
|---|---|
| Nemotron 3.5 ASR Streaming 0.6B | EN+ES; locale vs `auto`; chunks of 160, 560 and 1120 ms; VRAM measured. The declaration states why this differs from the closed `streaming_stt` arm: a model trained for chunked streaming vs offline TDT run in a streaming harness. |
| nemotron-speech-streaming-en-0.6b | EN streaming |
| **Cohere Transcribe 2.0** (2B and Nano) | Widened policy; offline finals |
| **IBM Granite Speech 4.1** 2B and NAR | Widened policy; offline finals |
| Parakeet TDT v3 | EN, CUDA |
| Canary-1b-v2 | Offline STT, plus a direct speech-translation reference point |
| W16 variants | W16 CT2 4.9.3 with encoder flash attention; W16 HF fp16 |
| Gemma 4 E4B audio input | Exploratory smoke of ASR and direct ES speech translation with the model we already load |

**MT finals:**

| Candidate | Notes |
|---|---|
| Gemma 4 **E4B QAT Q4_0** and **E2B QAT Q4_0** | Use the official GGUFs only; never re-quantize them |
| **Gemma 4 12B QAT Q4_0** | Heavy tier |
| **Riva-Translate-4B-Instruct-v2** | Via llama.cpp GGUF if available, else vLLM or Transformers |
| Prompt variant: glossary few-shot | A new mechanism: inject only the glossary entries detected in the source sentence, plus 3–5 disambiguation examples |

**MT previews:** opus-mt base vs **opus-mt-tc-big** on CT2.

**Runtime:**
- b13385 against b10883 on E4B Q4_K_M (pin-jump gate: no loss on Eval v2 smoke, `enable_thinking:false` content non-empty);
- `-fa on` retest;
- v2026.9 follow-ups (`-c 2048`, prompt cache, `--ctx-checkpoints`).

**Endpointing:** Silero 6.3 against 6.2.1, re-tuned threshold, scored on final latency and spurious finals.

**Nights:** Phase 4 preprocess (`training/run_phase4_preprocess.sh`).

## Phase 3 (Dec 30 – Jan 7): train on the winners, with clean splits (GPU nights)

- **STT fine-tune** of the winning family on the decontaminated Deepgram chunks:
  - W17 DoRA if Whisper stays (`run_w17_curriculum.sh` after its CPU preflight), **or**
  - a NeMo LoRA/fine-tune of Nemotron 3.5 if it wins (new recipe, `training/train_nemotron.py`), aiming to regain W16's 43% theological-term gain.
- **MT fine-tune** of the winning base (E4B QAT or 12B):
  - domain SFT on a corpus rebuilt with **hydrogen + neon references in place of DeepL**. PR #229's unapproved-label guard stays in force, but its approval now comes from a judge record: a label is approved when hydrogen and neon both pass it on MQM with no major error. The record is stored with provenance, and the guard reads it.
  - then CPO with targeted triples (Jacobo and others), with the chosen and rejected sides generated and judged by hydrogen + neon;
  - export GGUF plus QAT-aware quantization (or keep a bf16 → Q4_K_M path if QAT re-quantization hurts);
  - each step scored on Eval v2 screen.

## Phase 4 (Jan 2–10): tier ladder, integration and robustness (parallel Sonnet lanes)

**Tier ladder** in `stark_translate/profiles.py`. The old names stay as aliases.

| Tier | Hardware | Notes |
|---|---|---|
| **nano** | CPU only | Was `lite-cpu`; `lite-cpu-quality` becomes a nano variant |
| **mini** | 8 GB CUDA (RTX 2070) | Was `lite-cuda-8gb` |
| **standard** | Mac M3 18 GB, 12 GB-class CUDA | |
| **heavy** | ≥16 GB CUDA (A2000), high-memory Mac | |

Each tier's default stack is the **Pareto pick** from the Eval v2 results under that tier's VRAM, RAM and latency budget. A pick becomes the default automatically when it passes the default gate. Doctor and preflight admit tiers by hardware.

| Lane | Work |
|---|---|
| Engines | Opt-in `--stt-backend nemotron`, `cohere` and `granite` in `engines/factory.py`; the QAT, 12B and Riva configs; the glossary-prompt flag; Silero 6.3 behind a flag. |
| Websocket | D1+D2 (`ws-keepalive-resync`): protocol in `docs/agents/displays.md`; `ping_interval` on (`dry_run_ab.py` ~L5754/L5764); a snapshot with `event_id` on connect; bounded per-client queues in `broadcast` (~L4184) that drop the oldest preview and never a final (the closed `async_captions` arm is not touched); display backoff with jitter, keep the last caption, Wake Lock. |
| Telemetry and soak | Loop-lag probe and stage histograms; a 2 h CUDA soak with fault injection on the per-tier winner stack. |
| Refactor | `pipeline-module-split` in steps of about 100 lines, starting with a `SessionState` dataclass. Each step passes a CUDA replay identity screen. |
| Live A/B framework | v3 Tier 4.9: two llama-servers, a swap toggle, per-caption engine tags, a flag button and a per-engine report. |
| Libraries | The serving group (fastapi, starlette 1.x, uvicorn, websockets 17), then the torch/audio group, each on the identity replay. |
| Display | `display-stable-prefix` behind a flag. It becomes the default if E7 (hydrogen + flicker metrics) prefers it. |

## Phase 5 (Jan 8–15): package, hand off, release

| Item | Work |
|---|---|
| Docker | Willem enables the WSL integration. Then `CUDA_ARCHS=75;86;89`, install from `uv.lock`, a per-tier image tag, and one run on the A2000 with the operator reachable. |
| Wheels | The wheel, sdist and `uv.lock` go on GitHub Releases (unblocks PyApp/MSI). |
| Mini/2070 kit | sm_75 llama.cpp, the mini stack, the probe for whether E4B QAT fits 8 GB, and the Turing INT8 cuBLAS corruption lead to check. |
| Mac handoff | A packet for the Mac identity screen and the standard/heavy Mac stack (Core ML Nemotron port lead, `deps-mlx-group`). |
| Stretch | Hindi zero-shot on Eval v2 tooling. |
| Release | Update the roadmap, `backlog.json` and its render, the CHANGELOG and `CLAUDE.md`. Tag **v2026.15** with whichever tier defaults passed the automatic gate. Without CI the release workflow may not run, so build the wheel, sdist and zips locally and upload them with `gh release create`. |

---

## Things only Willem can do (none of them are evaluations)

1. Enable the Docker Desktop WSL integration. This is a Windows GUI setting, and it is needed in Phase 5.
2. Delete `~/llama.cpp` and the other C: bloat after the pin gate passes. I will ask once, because the deletion cannot be undone.

## Verification

- **Local gate:** every PR body contains `scripts/ci_local.sh` output that passed in ≤ 15 min. The nightly full suite on `main` is green, or its failures are tracked.
- **Judges:** the `agy` hydrogen/neon wrapper logs its model ids, cache hit rate, cost and inter-judge κ. Judge verdicts are reproducible from the cache.
- **Eval v2:**
  - `evals/run.py --tier smoke` finishes in ≤ 5 min.
  - The screen tier reproduces bit-for-bit from hashed sets.
  - A contamination test proves that no eval sermon appears in any training corpus.
  - The pilot reports the measured paired SD and the resulting minimum detectable effect.
- **Every screen and training run records:** its artifact path, its Eval v2 metrics with CIs, term accuracy, peak VRAM (nvidia-smi sampler), latency p50/p95, and the runtime versions. The results land in the registry, the proposal doc and the backlog notes.
- **Product PRs:** refactor, dependency and websocket PRs pass a CUDA replay identity screen against the frozen baseline (byte-identical finals, p95 within max(5%, 100 ms), previews within 2 pp).
- **Websocket check (manual):** with the Windows browser on WSL, an offline/online toggle resyncs via a snapshot, and a throttled client does not stall the others.
- **End of month:**
  - a per-tier Pareto report;
  - the 2 h soak shows flat memory and a stable p95;
  - the Docker operator is reachable;
  - the v2026.15 release carries the wheel and the lock;
  - `du -sh ~` shows no new bloat on C:.

## Status log

- 2026-12-16: PR #234 merged; ops PR (local gate, AGENTS.md rules) opened.
