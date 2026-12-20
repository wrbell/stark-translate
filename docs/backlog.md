# Remaining backlog — Stark Road Bilingual Speech-to-Text

> **Canonical machine-readable source:** [`backlog.json`](./backlog.json).
> Regenerate this file with `python tools/render_backlog.py render`.
> **Last updated:** 2026-12-08

## Integration status

- **Main release:** `v2026.14.0.0` — PR #196 merged into main at ea4af9a7efc87cd6fc8c86787d15c5610ab1ddd6 on 2026-09-11T01:00:13Z, from reviewed 1b723bd87f4a2f4adecd081a281ded26cafbb0bf. Overnight 2026-09-11 PRs #199-#203 merged afterwards; annotated tag v2026.14.0.0 was pushed on 50f81c6 at 2026-09-11T02:53Z with a GitHub Release (Mac/NVIDIA/Windows ZIPs) and the MSI. 2026-09-11 afternoon series: PyPI deferral (#207), Torch 2.13 promotion with launcher pointer (#208, #210), tail-screen harness (#209); evidence docs/evaluation/followup_20260911/. 2026-09-12 series 3: coverage gate 65 (#212), launcher/audit (#213), latency harness (#214); evidence docs/evaluation/series3_20260912/.
- **Local candidate:** `2026.14.0.0` on `main` (base `958bb5c9425473256038bae04ce95ee1c32c7ae8`)
- **Draft PR:** [PR #196](https://github.com/wrbell/stark-translate/pull/196) — merged into main at ea4af9a7efc87cd6fc8c86787d15c5610ab1ddd6 on 2026-09-11T01:00:13Z; required CI and all three Cursor reviews passed on 1b723bd87f4a2f4adecd081a281ded26cafbb0bf. Actual receipts: docs/evaluation/mac_followup_20260910/integration-closeout/README.md.
- **Publication:** User authorized the v2026.14.0.0 tag on 2026-09-11: release.yml and release-win.yml succeeded; pypi.yml failed with invalid-publisher (trusted publisher not mapped); docker.yml failed on the pre-existing Dockerfile defect fixed in PR #203 and is re-dispatched after that merge. Published tags do not move. 2026-09-11: PyPI publication deferred by decision; pypi.yml publish job gated on PYPI_PUBLISH_ENABLED (unset). GHCR image ghcr.io/wrbell/stark-translate:v2026.14.0.0 was pushed from 7aac2fd after the Dockerfile fixes (#203/#204).

PR #192 and PR #196 source integration are complete with separate immutable evidence. Local artifacts, installed file replays and documentation checks passed; source merge does not certify human, physical-device or CUDA gates. Historical failures remain failed; public package/release publication remains separately deferred.

## Status vocabulary

| Status | Meaning |
|--------|---------|
| `in_progress` | Active engineering right now; code may still be changing on the branch and its acceptance is not yet met. |
| `pending_input_or_hardware` | Blocked on human input, approved references, or hardware/device access. |
| `experimental` | Opt-in path that stays off by default until a measured, reviewed gain exists. |
| `deferred` | Intentionally postponed; often a pending user decision. |
| `implemented` | Code exists on the local branch; the item's acceptance has not been certified with recorded evidence. |
| `validated` | Acceptance met with recorded local evidence (see mac_implementation_status.md and docs/evaluation). |

`certification` records whether the item's stated acceptance has been met (`met`, `pending`, `not_applicable`) independently of implementation status.

## Current Mac defaults

- EN STT: `parakeet-mlx (mlx-community/parakeet-tdt-0.6b-v3)` · ES STT: `mlx-whisper large-v3-turbo`
- Partials: `Marian CT2 int8 on CPU (adapters/marian_ct2 or managed cache; HF fallback)` · Finals: `Gemma 4 E4B OptiQ (mlx-community/gemma-4-e4b-it-OptiQ-4bit)`
- Silence `0.5` s · partial cadence `0.6` s · MTP `off (#177); a live --mts / STARK_TRANSLATE_MLX_MTS request is rejected before any model loads (dry_run_ab.validate_live_mts); engines/mlx_spec.py offline probe only`

See [`current_architecture.md`](./current_architecture.md) and [`mac_implementation_status.md`](./mac_implementation_status.md) for contracts and evidence.

## In Progress

### `caption-delivery-goal` — Sub-second median speech-end-to-caption delivery

- **Priority:** P0 · **Machine:** mac · **Certification:** pending
- **Depends on:** `visible-browser-timing-run`
- **Sources:** `docs/archive/v2026.13/MAC_LATENCY.md`, `docs/evaluation/README.md`, `docs/evaluation/followup_20260911/X-tail-screen/README.md`, `docs/evaluation/mac_followup_20260910/final-760e948/installed-delivery.md`, `docs/evaluation/mac_followup_20260910/lite-deadline-result.md`, `docs/evaluation/mac_followup_20260910/spanish-parakeet-result.md`, `docs/evaluation/mac_followup_20260910/standard-screen-result.md`, `docs/evaluation/overnight_20260911/L1-silence-stages/README.md`, `docs/evaluation/overnight_20260911/L2-e2b-draft/README.md`, `docs/evaluation/overnight_screen_20260910/README.md`, `docs/evaluation/series3_20260912/LA-attribution/README.md`, `docs/evaluation/series3_20260912/LB-tail-screen/README.md`, `docs/evaluation/series3_20260912/LC-first-token/README.md`, `docs/evaluation/series4_20260912/P1-runtime/README.md`, `docs/evaluation/series4_20260912/P2-arm-screen/README.md`, `docs/evaluation/series4_20260912/P2-attribution/README.md`, `docs/evaluation/series4_20260912/STATUS.md`, `docs/latency_next_experiments.md`, `docs/mac_implementation_status.md`, `tools/silence_final_stages.py`, `tools/stt_overlap_attribution.py`, `tools/tail_screen_report.py`
- **Acceptance:** Median schema 2 speech_end_to_final_ms under 1000 ms on the frozen real-time baseline with visible ACKs, without regressing final quality; natural-speech quality certification (references, bilingual review) is a separate gate and must not be pooled with historical cohorts.
- **Notes:** The completed 96-run, 672-final English screen selected 0/28 experiment/model arms and did not achieve the sub-second final goal on this workload. E4B defaults remain unchanged. All 588 candidate final comparisons against each control set retained text; quality remains unreviewed. Endpoint counts are small and control drift is material. The later frozen eddb0ad EN/ES normalized development screen completed 96 technically valid runs and rejected 24 model/language arms; 36/72 individual comparisons passed median-only gain but none met every guard. Separate 18-run Spanish Parakeet screen rejected both arms despite 5/6 median-only gains. Each run has 6 eligible anchors, insufficient for a p95 claim. These are new cohorts, not relabeled historical results. Independent CPU Lite deadline screen completed 24 technically valid runs at 0.6-second cadence, selecting 0/4 EN/ES arms. No independently qualified components exist for confirmation or combination; defaults remain unchanged. Fresh 760e948 V6 Standard and CPU Lite full services passed their technical validators, but neither met the sub-second goal. Standard silence finals n=401 had server p50/p95 1458.7/3283.2 ms; Lite silence finals n=310 had 3297.7/10322.0 ms. These are separate observational cohorts without browser ACKs, not paired causal speed comparisons. 2026-09-11 stage attribution (tools/silence_final_stages.py, PR #199) on the 752ab9a and 760e948 full-service cohorts (401 silence finals each, checksums OK): at the median a silence final spends about 0.49 s in the fixed 0.5 s silence trigger, 0.40 s in the Parakeet STT call and 0.38-0.39 s in the Gemma E4B call; every other stage is under 5 ms; p95 tails come from STT (1.2-1.3 s) and translation (1.26-1.29 s) with lock/queue waits of 0.2-0.5 s. A separately loaded E2B OptiQ draft for E4B (mlx-lm speculative decoding, PR #200, opt-in) produced byte-identical greedy output on 21/21 sentences and cut medium/long sentence p50 by 18-23% at gamma 2-3, but only 7-14% on canary-length sentences, so it failed the pre-declared 15%/150 ms gate on the aggregate and no paired replay was run; Metal peak rises from 6.4 to 10.5 GiB text-only. 2026-09-11 afternoon: correction — the overnight L1 'Gemma' cohort was a mixture (the route proxy mislabelled Marian-routed finals); by proxy 137 Marian-routed finals (p50/p95 921/1773 ms) vs 264 Gemma-routed (1751/3289 ms, translation 759/1420 ms), so the Gemma final translation median is ~0.8 s and the sub-second goal is a Gemma-route problem. Declared tail screen tail_screen_20260911 (two 360 s church clips, promoted Torch 2.13 venv, 3 repeats, 173-174 Gemma-routed silence finals per arm, screen without p95 claim): E2B draft gamma=3 REJECTED on G1-G6 — the draft did shorten Gemma decode (translation_call p50 -7 %, 39-48 tok/s at 0.72-0.76 acceptance) but the resident E4B+E2B+Parakeet set (12.4-12.8 GiB Metal) starved STT (stt_call p95 0.5 s -> 2.5-3.0 s, final STT dispatch wait p95 3 s), cut previews 27-39 % and doubled/tripled every Gemma p95; serial_finals (no STT/translation overlap) REJECTED on G1 — overlap is rare (1-4 waits per run) and removing it only adds wait. Control tails on the promoted env are translation-dominated (worst decile: translation_call > 800 ms in 95-100 %, stt_call in 14 %). 2026-09-12 (series 3): L-A attribution on the promoted runtime — 34.6 % of Gemma decode time is overlapped by partial STT (613/4815 partial STT calls started while a translation was active), live Gemma throughput 29.2 tok/s vs 33-35 isolated with process CPU above one core at p95, smart cuts 40 % of finals at +1.5 s; final STT is not the tail. First translated tokens reach the wire at p50 1.13-1.21 s after speech end (all-route first-visible p50 1.09-1.19 s) versus 1.6-2.0 s payload-ready. L-B screen (tail_screen_series3_20260912, two 360 s clips, 3 repeats): all three admitted arms REJECTED on G1 on both clips — marian_threads_2 raised the Gemma silence p95 (+16 % clip A, +6 % clip B); max_utterance_6 lowered medians (-11 %/-6 %) but raised the clip A tail (+28 %) and failed its quality guard (20 % concatenated Spanish WER, duplicated finals); partial_recheck_translation suppressed the measured overlap (78-82 partials per run on A, 31-34 on B) and cut the clip A Gemma p95 by 8.8 % (below the 15 %/300 ms gate) with nothing on B and previews -7…-13 %. Screen without p95 claim (45 Gemma-routed silence finals on clip A). 2026-09-12 (series 4): output-identical runtime fixes merged on a paired identity screen (PR #217: keep-warm after the final, first stream token at 1, hash-pinned Parakeet joint scalar decode; the load-time Metal wired limit was rejected for +3.8 GB peak RSS and is opt-in): finals byte-identical in 6/6 pairs, Gemma-routed silence first-token p50 -10.8 % (clip A) / -7.5 % (B), final STT p50 -23 % / -13 %, payload-ready p50 -8.9 % / -2.4 %. The partial_reuse_ms arm (reuse the last emitted partial's STT for silence finals; PR #218, opt-in, off) was REJECTED: medians -18…-24 % on Gemma-routed silence finals but the 3 % text guard failed on the denser clip (EN WER 2.7-6.5 %, ES 3.7-8.0 %), reused finals lose the Marian route and the clip A first-token/cut p95 regressed. A semantic end-of-utterance classifier (Smart Turn v3) does not separate true ends from internal pauses on this material (AUC 0.54-0.57).
- **Next action:** Screenable hypotheses on the current model remain closed (docs/latency_next_experiments.md); series 4 took the output-identical wins. Open items outside a screen: a bilingual judgement of the partial-reuse text differences (P2-arm-screen/quality_guard.json) before the confidence-preserving variant could be screened; the attended display replay that records first_visible_ms; the product decision on restating the goal on the first-token measure (~1.1 s after speech end on the promoted runtime after P1); a smaller/faster final model with quality review.

### `mac-live-mic-stall` — Built-in microphone capture stalled; operator showed RUNNING without audio

- **Priority:** P0 · **Machine:** mac · **Certification:** pending
- **Depends on:** none
- **Sources:** `tools/isolated_audio.py`, `tools/capture_worker.py`, `tools/pipeline_health.py`, `operator_app/pipeline_manager.py`, `docs/current_architecture.md`, `docs/evaluation/attended_mic_20260910/README.md`, `docs/evaluation/tts_routing_20260910/README.md`, `docs/evaluation/mac_followup_20260910/capture-loss-accounting.md`
- **Acceptance:** A live built-in-microphone session produces partial and final captions on the audience display; operator status reflects actual audio frames rather than the CSV header; a stalled input stream is detected and surfaced within seconds.
- **Evidence:** 2026-09-09 23:32 session 20260909_233204_799019_en (audio_source=mic): models loaded, 'Listening...' printed, audience page fetched, then no frames; session_lifecycle stayed status=running; partials file empty.
- **Evidence:** Operator UI derived RUNNING from the CSV header while the audience display stayed disconnected; a separate sounddevice sd.rec probe also stalled.
- **Evidence:** File-replay sessions 20260909_233546_027169_en and 20260909_233823_034893_es (audio_source=file) completed with exit 0 on the same build; they do not exercise the microphone path.
- **Evidence:** Capture/readiness fix integrated September 10: isolated PortAudio child, bounded startup/idle/backpressure failures and actual frame readiness. Subsequent real-device sessions and failures are retained in attended_mic_20260910 and tts_routing_20260910.
- **Notes:** Built-in quiet-room EN/ES sessions reached ready and stopped cleanly on September 10. Synthetic acoustic EN produced partials/final and completed. Original Spanish acoustic capture failed; traced a8511ee retest eliminated parent-handoff drops but retained 7,680 upstream dropped samples (160 ms), so lossless capture is not certified. Retest included incidental speech; shared evidence is structural only. Exact name/host-API binding now repairs the per-process index mismatch; a two-second native probe opened the selected built-in microphone despite a stale index and rejected a missing name. This narrow probe saved no audio and ran no STT. User instruction now prohibits further microphone or output playback tests for the rest of this session. Source d7ed43d separates the retained worker FIFO loss from unknown PortAudio overflow, adds a bounded POSIX terminal receipt and persists parsed-but-unconsumed losses. Mocked tests and independent review passed; this repairs accounting, not the measured loss rate.
- **Next action:** The retained 160 ms is measured worker callback FIFO loss, not a quantified PortAudio overflow. Keep the accounting repair and failed receipts; native shutdown and loss-rate certification require a later authorized session. No further microphone capture or playback this session.

### `hymn-capture-suppression` — Reduce unwanted hymn captions without losing short spoken replies (#193)

- **Priority:** P1 · **Machine:** mac · **Certification:** pending
- **Depends on:** none
- **Sources:** [#193](https://github.com/wrbell/stark-translate/issues/193), `docs/evaluation/overnight_endurance_20260910/README.md`, [README.md](https://github.com/wrbell/stark-translate/blob/0483f81a57a3ee689b51cda70ed0b8dc85e7926d/docs/evaluation/overnight_endurance_20260910/README.md), `docs/evaluation/mac_followup_20260910/hymn-source-repairs.md`, `docs/evaluation/mac_followup_20260910/hymn-annotation-protocol.md`, `docs/evaluation/mac_followup_20260910/final-c13f51f/hymn-capture.md`, `docs/evaluation/series3_20260912/P1H-hymn-control/README.md`
- **Acceptance:** On a bounded, human-labeled natural hymn→speech transition, measure unwanted captions, suppressed legitimate speech and recovery alongside unchanged controls and partial/final latency. Include quiet prayer and short valid EN/ES replies; no global short-word blacklist or inferred reference labels from generated captions.
- **Evidence:** Repaired Standard emitted hymn-context fragments including “It dies a” and “Changing uh” while process health remained normal. No music-hold event was recorded. Current energy/VAD logic is a heuristic, not a validated music classifier; absence of its event does not establish exactly why the streak threshold was not met.
- **Notes:** Open hymn-handling follow-up #193 from the completed #134 rehearsal. Attended Pause during singing and Resume before spoken prayer remains a manual option; no such pause was inserted into the repaired full-service replay. Human correction/training approval remains separate. Earlier operator UX blockers were fixed separately. Commit 26f854c retains accepted speech onset without changing the existing 15-frame recovery decision; pending/recovered source dispositions and pause-spanning hold logs are explicit. Regression CI on ffa34c5 passed Python 3.11/3.12 and lint. The c13f51f 350-second file control completed with 18 finals and all 114 required writes; no music hold activated. Exact VAD/RMS streak accounting explains that observation, without acoustic labels or validating recovery from a natural hold. 2026-09-11: second one-control diagnostic on the promoted runtime (dc983c6, venv Torch 2.13) completed with identical segmentation to the c13f51f control (18 finals: 10 silence, 4 smart, 4 hard cuts; 13 Gemma / 5 Marian); the hold heuristic never entered (max no-speech streak 48 of 156 frames). The 400-470 s and 700-780 s search slices were cut losslessly and hashed (docs/evaluation/series3_20260912/P1H-hymn-control/README.md). No labels exist; nothing was tuned.
- **Next action:** Independently label the prepared natural search regions, including quiet speech and short replies. Only then compare bounded opt-in detector thresholds against unchanged controls; the completed control and fixed-decision arithmetic do not certify a classifier or justify defaults.

### `hymn-translation-boundary` — Preserve title/sentence meaning in natural hymn captions (#194)

- **Priority:** P1 · **Machine:** mac · **Certification:** pending
- **Depends on:** `bilingual-blinded-review`
- **Sources:** [#194](https://github.com/wrbell/stark-translate/issues/194), `docs/evaluation/overnight_endurance_20260910/README.md`, [README.md](https://github.com/wrbell/stark-translate/blob/0483f81a57a3ee689b51cda70ed0b8dc85e7926d/docs/evaluation/overnight_endurance_20260910/README.md), `docs/evaluation/mac_followup_20260910/hymn-source-repairs.md`, `docs/evaluation/mac_followup_20260910/final-c13f51f/hymn-boundary.md`
- **Acceptance:** With independently reviewed source boundaries and bilingual references, preserve the intended subject/title boundary on the retained natural hymn example without hard-coded word substitutions. Compare unchanged controls, report subject/negation/name/theological meaning errors and preview/final latency before any prompt or context promotion.
- **Evidence:** Repaired Standard session 20260910_043120_839144_en, chunk 3, source 414.592–422.592 s, installed 752ab9a: the recognized string includes “Eternity Time will soon end”, but the Spanish final says “La eternidad pronto terminará.” QE 1.0 did not flag the changed meaning. Audio punctuation and the bilingual reference remain unreviewed.
- **Notes:** Open quality follow-up #194 from the completed #134 rehearsal. Retained evidence is not an approved correction, model-default promotion or attribution of the whole error to one pipeline stage. Earlier operator UX blockers were fixed separately. Commit 7c06b27 preserves existing text delimiters through correction; it cannot reconstruct absent STT boundaries. A silent paired raw/delimited E4B/E2B experiment completed 102 calls across 34 cells, each with three repeats; raw title/subject errors and supplied delimiter hypotheses are retained without approval; source-fix CI on ffa34c5 passed Python 3.11/3.12 and lint.
- **Next action:** Obtain independent audio-boundary and bilingual review of the completed raw/delimited comparison before any prompt or context promotion. Supplied punctuation is a hypothesis; no audio boundary was inferred or approved.

### `visible-browser-timing-run` — Frozen timing run with a visible browser (non-zero ACK coverage)

- **Priority:** P1 · **Machine:** mac · **Certification:** pending
- **Depends on:** none
- **Sources:** `docs/evaluation/README.md`, `docs/evaluation/mac_v2026_14_routing/README.md`, `docs/evaluation/mac_v2026_14_screening/README.md`, `docs/evaluation/overnight_endurance_20260910/README.md`, `docs/evaluation/overnight_screen_20260910/README.md`, `docs/evaluation/series4_20260912/P6-first-visible/README.md`
- **Acceptance:** Replay on the unlocked Mac with the audience display connected records schema 2 speech_end_to_final_ms and non-zero visible final ACK coverage for the acceptance configuration.
- **Notes:** The separate 96-run screen has per-session browser-DOM ACK evidence. Repaired Standard also has one matched document-visible audience connection acknowledging 563/563 finals and 2,813 nonempty translated previews. The native Mac was observed locked; physical screen visibility was not certified. These observations do not satisfy this item’s existing unlocked-Mac criterion. Earlier no-browser screens remain separate cohorts. Lite also has 468/468 final and271 translated-preview ACKs, but first-preview coverage is174/468. Physical visibility remains uncertified; this is not a human-quality result. 2026-09-12 (series 4 P6, PR #216): the first streamed final tokens per chunk now carry a deterministic event id and are acknowledged once per client as stage first_stream; overnight_bench, mac_evaluation and tail_screen_report report first_visible_ms (p50/p95) separately from complete, never gated. The attended measurement with a connected display has not been run.
- **Next action:** Run the unlocked/attended replay with the audience display connected and record both the complete and the first_stream ACK coverage and p50/p95.

## Pending Input Or Hardware

### `audio-hotplug-reinit` — Recover from a capture stall by respawning the capture child instead of failing the session

- **Priority:** P1 · **Machine:** mac · **Certification:** pending
- **Depends on:** `mac-live-mic-stall`
- **Sources:** `docs/evaluation/research_20261208/D-robustness.md`
- **Acceptance:** Attended unplug/replug and default-device change recover within the session (no restart); the operator sees the recovery.
- **Notes:** Today the 5 s no-input / 3 s idle timeouts raise AudioCaptureError and fail the session. A fresh capture child opens PortAudio again, so a respawn may recover a replugged device (not tested). Needs an attended microphone session.
- **Next action:** Do together with the attended mac-live-mic-stall session.

### `bilingual-blinded-review` — Blinded bilingual review of meaning errors and terminology

- **Priority:** P1 · **Machine:** mac · **Certification:** pending
- **Depends on:** none
- **Sources:** `docs/evaluation/mac_v2026_14_quality/comparison.md`, `docs/evaluation/README.md`, `docs/evaluation/mac_followup_20260910/bilingual-review-preparation.json`, `docs/evaluation/mac_followup_20260910/translation-comparison.md`
- **Acceptance:** A bilingual reviewer completes blind_review.jsonl for the E4B/E2B comparison; the E2B speed tradeoff is accepted or rejected on meaning and terminology, not canary counts alone.
- **Notes:** A model-blinded development packet contains 354 cases (118 source/canary items × three repeats); all approval fields remain false. The private key is separate and excluded from the reviewer ZIP. Isolated E4B/E2B latency, reference chrF, changed outputs and all 18 canaries are retained separately without claiming a single quality percentage.
- **Next action:** Give only the prepared reviewer ZIP to bilingual reviewers; withhold the private key and model-labeled report until annotations are locked. No model-default change is authorized by automated scores alone.

### `code-signing` — Apple Developer ID and Windows code signing

- **Priority:** P1 · **Machine:** both · **Certification:** pending
- **Depends on:** none
- **Sources:** `docs/evaluation/research_20261208/E-packaging.md`, [membership-fee-waiver](https://developer.apple.com/support/membership-fee-waiver/)
- **Acceptance:** Developer ID notarized build and a signed Windows installer exist.
- **Notes:** Willem approved paid signing (2026-12-08). Free SignPath does not apply (proprietary license).
- **Next action:** Apply for the Apple nonprofit fee waiver; ask whether it covers Developer ID.

### `cuda-latency-proposal` — CUDA latency proposal execution on the A2000

- **Priority:** P1 · **Machine:** wsl · **Certification:** pending
- **Depends on:** none
- **Sources:** `docs/cuda_latency_proposal.md`, `scripts/cuda/bench_mtp.sh`, [#174](https://github.com/wrbell/stark-translate/issues/174)
- **Acceptance:** llama.cpp b10883 built, MTP opt-in bench, `-fa on` retest, W16 HF fp16 and Parakeet probes recorded with the proposal's tables filled in.
- **Notes:** start_server.sh now defaults to --no-draft with --mtp opt-in and both pins read b10883; the scripts remain header-marked unexecuted.
- **Next action:** Run scripts/cuda/*.sh on WSL on the A2000 (hardware available again; see the 2026-12-08 research board).

### `issue-135-mac-ab` — Deploy W16 + v2-cpo to Mac and live A/B vs stock (#135)

- **Priority:** P1 · **Machine:** both · **Certification:** pending
- **Depends on:** none
- **Sources:** [#135](https://github.com/wrbell/stark-translate/issues/135), `docs/gemma4_tuning/v3_directions.md`, `docs/wsl_pipeline_refresh.md`
- **Issue acceptance (verbatim intent):** A short A/B note with canary scores and a ship decision. If no-ship, stock E4B stays default and this closes.
- **Acceptance:** Copy W16 CT2 and v2-cpo artifacts to the Mac; perform the original live stock/adapted STT and translation A/B, at least the issue's five-canary health check, terminology audit and a written ship/no-ship note. The current eight/eighteen-item sets are additional coverage, not a rewritten original criterion.
- **Notes:** Mac default EN STT is now Parakeet MLX; W16 is a faster-whisper CT2 artifact, so the STT half of this A/B runs the CPU faster-whisper path or compares against Parakeet explicitly. v2-cpo reached statistical parity with stock E4B on COMET-22 but still misses the Jacobo canary.
- **Next action:** Transfer artifacts from WSL; run tools/health_check.py --backend mlx --n-canaries 8 and a replay A/B.

### `natural-spanish-refs` — Human-reviewed natural Spanish references

- **Priority:** P1 · **Machine:** mac · **Certification:** pending
- **Depends on:** none
- **Sources:** `docs/mac_implementation_status.md`, `docs/evaluation/README.md`, `docs/evaluation/mac_followup_20260910/public_data/README.md`
- **Acceptance:** At least 50 approved natural utterances per language; no WER or natural-audio acceptance claim before approval.
- **Notes:** Pinned public FLEURS contains 100 natural read-speech recordings per language, with 50 development and 50 untouched confirmation, exact upstream references and hashes. These permit explicitly labeled engineering WER; they are not local human approval or church-domain references. Existing church candidates remain unapproved.
- **Next action:** Obtain bilingual approval for at least 50 natural church-relevant utterances per language; keep public engineering references and synthetic Piper evidence separate.

### `natural-two-speaker` — Natural two-speaker audio with human transition labels

- **Priority:** P1 · **Machine:** mac · **Certification:** pending
- **Depends on:** none
- **Sources:** `docs/mac_implementation_status.md`, `docs/evaluation/overnight_20260911/L4-diarize-half-gate/README.md`
- **Acceptance:** A natural church clip with two speakers and human-labeled speaker transitions available for the diarization gate and the service rehearsal.
- **Notes:**  2026-09-11: a synthetic Piper two-voice clip exercised the daemon and latency half of the diarization gate; it does not substitute for this natural recording.
- **Next action:** Record or obtain a two-speaker segment; synthetic routing probes do not substitute.

### `physical-second-output` — Second physical audio output: selection, unplug/replug, audible playback

- **Priority:** P1 · **Machine:** mac · **Certification:** pending
- **Depends on:** none
- **Sources:** `docs/mac_implementation_status.md`
- **Acceptance:** EN and ES TTS routed to two distinct real outputs, device choice persists across restart, unplug/replug re-resolves the named route, and playback is audibly verified.
- **Notes:** The user deferred physical-device checks to the next attended session.
- **Next action:** Exercise a USB/interface output plus the built-in speaker on the Mac; record the session and device list.

### `rtx2070-native-validation` — Native Windows / RTX 2070 inference — certification on hardware

- **Priority:** P1 · **Machine:** windows · **Certification:** pending
- **Depends on:** `lite-cpu-inference`
- **Sources:** `stark_translate/profiles.py`, `docs/lite_profiles.md`, `docs/archive/research/rtx2070_feasibility.md`, `packaging/windows/README.md`
- **Acceptance:** Setup, preflight and an EN/ES replay complete on a 2070-class native Windows machine with the lite-cuda-8gb profile (Whisper turbo CT2 int8_float16 + Marian + Gemma 4 E2B via CUDA llama-server), tier selection recorded; MSI or source install path documented.
- **Notes:** lite-cuda-8gb is implemented with pinned Windows CUDA 12.4 llama.cpp archives (tools/llama_runtime.py, b10883) and an sm_75 native build option (setup --build-native, Linux); the v2026.13 MSI digest was verified without Windows execution; the MSI remains a scaffold plan. Nothing has run on a 2070 or native Windows. The RTX 2070 church PC is the production NVIDIA target (2026-12-08).
- **Next action:** Run setup/doctor/operator with --profile lite-cuda-8gb on the target hardware; record results in docs/lite_profiles.md.

### `windows-msi-bootstrap` — Prove and repair native Windows MSI first-launch bootstrap

- **Priority:** P1 · **Machine:** windows · **Certification:** pending
- **Depends on:** `pypi-publication`
- **Sources:** `docs/packaging/windows.md`, `packaging/windows/README.md`, `.github/workflows/release-win.yml`
- **Acceptance:** A clean Windows account installs the MSI, obtains matching runtime/profile dependencies and models, starts the operator from Start Menu, produces EN/ES captions and relaunches offline; uninstall and signing state are recorded.
- **Notes:** Current MSI bytes/ProductVersion were inspected on Mac. Reference PyApp TOML is not consumed by workflow; automatic extras/args/updater behavior remains unverified. #226 makes the bare stark-translate command start the operator (shortcut blocker removed); wheels on GitHub Releases would unblock PyApp (2026-12-08 board E).
- **Next action:** Execute the bootstrap chain on Windows after a matching package is available; fix and recheck any entry-point/profile wiring failures.

### `windows-native-cuda-stack` — RTX 2070 latency numbers and an E4B finals tier beyond lite-cuda-8gb

- **Priority:** P1 · **Machine:** windows · **Certification:** pending
- **Depends on:** `rtx2070-native-validation`
- **Sources:** `docs/evaluation/research_20261208/A-acceleration.md`, `docs/lite_profiles.md`
- **Acceptance:** Silence-final and partial latency recorded on the RTX 2070 for EN and ES; whether E4B finals fit the 8 GB budget next to Whisper turbo CT2 and Marian is answered; doctor passes.
- **Notes:** rtx2070-native-validation covers the lite-cuda-8gb (E2B) functional run; this item adds latency numbers and the E4B question. RTX 2070 8 GB (sm_75) is production; A2000 Ada is the benchmark machine (Willem, 2026-12-08).
- **Next action:** Run after the first native Lite smoke.

### `wsl-e4b-domain-sft` — Gemma 4 E4B domain SFT → GGUF on WSL

- **Priority:** P1 · **Machine:** wsl · **Certification:** pending
- **Depends on:** `wsl-phase4`
- **Sources:** `docs/wsl_pipeline_refresh.md`, `training/run_gemma4_e4b_domain_sft.sh`, `docs/gemma4_tuning/overview.md`
- **Acceptance:** 8-canary sanity on the exported GGUF passes and the artifact is ready for Mac/CUDA transfer.
- **Notes:** training/train_gemma4.py and export_gguf.py carry UNTESTED headers pending their first end-to-end run.
- **Next action:** Run after Phase 4, or in parallel if the corpus is ready.

### `wsl-phase4` — Phase 4 full audio preprocessing on WSL

- **Priority:** P1 · **Machine:** wsl · **Certification:** pending
- **Depends on:** none
- **Sources:** `docs/wsl_pipeline_refresh.md`, `training/run_phase4_preprocess.sh`
- **Acceptance:** `phase4_status.json` written for the sermon corpus on WSL storage.
- **Next action:** Execute runbook §1 on the A2000 box.

### `wsl-w17-export` — W17 Whisper DoRA + hard-mix → CT2

- **Priority:** P1 · **Machine:** wsl · **Certification:** pending
- **Depends on:** `wsl-phase4`
- **Sources:** `docs/wsl_pipeline_refresh.md`, `training/run_w17_curriculum.sh`
- **Acceptance:** tools/benchmark_stt_engines.py gate: W17 fresh-eval WER ≤ W16.
- **Next action:** Scripted; not yet trained.

### `issue-136-jacobo-cpo` — Jacobo canary — targeted preference triples (#136)

- **Priority:** P2 · **Machine:** wsl · **Certification:** pending
- **Depends on:** none
- **Sources:** [#136](https://github.com/wrbell/stark-translate/issues/136), `docs/gemma4_tuning/v3_directions.md`, `tools/build_preference_triples.py`, `training/candidates/README.md`
- **Issue acceptance (verbatim intent):** Jacobo canary passes (or we document why it cannot) and COMET-22 does not regress vs v2-cpo.
- **Acceptance:** 50–100 hand-crafted preference triples, one CPO continue from v2 (`training/train_gemma4_cpo.py --init-adapter`), re-scored 8-canary set and 500-verse holdout, Jacobo passing or a documented reason.
- **Notes:** Sixty original Jacobo/Santiago preference candidates are prepared, explicitly unapproved and excluded from training. Available exclusion files were checked; the missing versioned WSL holdout is still required. No CPO continue, COMET-22 or trained-canary success is claimed.
- **Next action:** Review candidates against the complete WSL holdouts, obtain explicit preference approval, run one CPO continue from v2 and re-score the canaries and 500-verse holdout.

## Experimental

### `conservative-marian-routing` — Conservative Marian partial routing

- **Priority:** P3 · **Machine:** mac · **Certification:** pending
- **Depends on:** `natural-spanish-refs`
- **Sources:** `docs/evaluation/mac_v2026_14_routing/README.md`, `docs/evaluation/series4_20260912/P4-marian-band-packet/README.md`, `settings.py`
- **Acceptance:** Natural Spanish references plus human review show no quality loss when Marian handles allowlisted phrases; until then `--routing-policy conservative` stays opt-in.
- **Notes:** 24/24 synthetic EN/ES routing probes exited zero and routed as designed; they are functional checks, not quality evidence. 2026-09-12 (series 4 P4): a blinded reference-free review packet of 30 live 8–12-word Gemma-routed finals with the production Marian CT2 output on the same English is ready for a bilingual reviewer (packet 031184b1…; 22/30 differ; chrF p50 89; glossary terms rendered by both). No routing change until it is reviewed.
- **Next action:** Keep opt-in. Have a bilingual reviewer annotate the series-4 P4 packet (annotations.jsonl) before any routing decision.

## Deferred

### `deps-mlx-group` — MLX group bump: mlx 0.32.5, mlx-lm 0.32.x, mlx-optiq, parakeet-mlx 0.8.0, pinned transformers

- **Priority:** P1 · **Machine:** mac · **Certification:** pending
- **Depends on:** `deps-py312-uv-lock`
- **Sources:** `docs/evaluation/research_20261208/C-libraries.md`, `docs/evaluation/research_20261208/A-acceleration.md`
- **Acceptance:** Passes the docs/packaging/macos.md upgrade gate (pip-audit, EN/ES normalized replay, paired 150 s replays against stt_env) and a paired identity screen (byte-identical finals, p95 within max(5 %, 100 ms), previews within 2 pp, Metal within 1 GiB).
- **Notes:** Engineering bump with deadlock fixes and new Metal kernels; mlx-lm 0.32 needs transformers >= 5.7. mlx-optiq compatibility with mlx 0.32.5 is TBD (it loads the OptiQ finals).
- **Next action:** Run after deps-py312-uv-lock.

### `deps-py312-uv-lock` — Python 3.12 runtime with a uv lock for Mac, CUDA and CPU

- **Priority:** P1 · **Machine:** both · **Certification:** pending
- **Depends on:** none
- **Sources:** `docs/evaluation/research_20261208/C-libraries.md`
- **Acceptance:** A new Python 3.12 environment from a committed uv.lock (Mac, Windows CUDA, CPU markers) passes setup, doctor EN/ES and the docs/packaging/macos.md upgrade gate (pip-audit, EN/ES normalized replay, paired 150 s replays against stt_env) and a paired identity screen against the frozen current-venv baseline; stt_env untouched.
- **Notes:** Python 3.11 ends 2027-10; numpy 2.5 needs Python >= 3.12. Only the Mac runtime has a lock today (constraints/macos-arm64-py311-runtime.txt).
- **Next action:** Freeze a replay baseline on the current venv, then create the 3.12 environment from uv.lock.

### `pipeline-module-split` — Split dry_run_ab.py into a pipeline package behind engines/factory.py

- **Priority:** P1 · **Machine:** any · **Certification:** pending
- **Depends on:** `deps-mlx-group`
- **Sources:** `docs/evaluation/research_20261208/B-refactor.md`
- **Acceptance:** dry_run_ab.py is a thin entry point; llama.cpp selection lives in engines/factory.py; each step merged on a paired identity screen.
- **Notes:** 6,527 lines at 624ea3d. Steps near 100 lines each. Broadcast counters use SessionState; the identity screen remains pending.
- **Next action:** Start with a SessionState dataclass (no behaviour change).

### `soak-2h-replay` — 2 h replay soak with memory and loop-lag telemetry and fault injection

- **Priority:** P1 · **Machine:** mac · **Certification:** pending
- **Depends on:** none
- **Sources:** `docs/evaluation/research_20261208/D-robustness.md`
- **Acceptance:** Two-hour --audio-file run with flat RSS, Metal memory and buffer count, and stable p95; worker-kill and display-drop faults recover.
- **Notes:** Decides whether a supervised inference process is needed.
- **Next action:** Add the loop-lag probe and stage histograms, then run.

### `volunteer-installer` — Signed volunteer app with first-run uv bootstrap and auto-update (Mac, then Windows)

- **Priority:** P1 · **Machine:** both · **Certification:** pending
- **Depends on:** `deps-py312-uv-lock`, `code-signing`
- **Sources:** `docs/evaluation/research_20261208/E-packaging.md`
- **Acceptance:** A volunteer installs, starts and updates on a clean Mac and a clean Windows PC with no terminal.
- **Notes:** Wheels and uv.lock on GitHub Releases as a private index (PyPI stays off; releases carry zips only today). Open decision: new tray shell (Tauri) vs finishing PyApp + MSI and launchd.
- **Next action:** Publish wheels and the lock to a GitHub Release.

### `deps-torch-audio-group` — Torch, TorchAudio and TorchCodec bump with WAV loading through TorchCodec

- **Priority:** P2 · **Machine:** both · **Certification:** pending
- **Depends on:** `deps-py312-uv-lock`
- **Sources:** `docs/evaluation/research_20261208/C-libraries.md`
- **Acceptance:** Audio loading tests pass on Mac and Windows (WAV, float WAV, 16 kHz resampling); diarization extra loads; passes the docs/packaging/macos.md upgrade gate (pip-audit, EN/ES normalized replay, paired 150 s replays against stt_env) and a paired identity screen.
- **Notes:** torchaudio is in maintenance mode and its load/save call TorchCodec, which the diarization extra does not install today (features/live_diarize.py reads WAV with soundfile). silero-vad extras pin torchaudio<2.10, so install the core package.
- **Next action:** Run after deps-mlx-group.

### `display-stable-prefix` — Stable-prefix preview display (no rewrite of committed words before the final)

- **Priority:** P2 · **Machine:** any · **Certification:** pending
- **Depends on:** `ws-keepalive-resync`
- **Sources:** `docs/evaluation/research_20261208/D-robustness.md`
- **Acceptance:** Flicker count and first-visible time measured with the visible-browser method; Willem reviews the look.
- **Notes:** Changes what the audience sees, so it needs human review.
- **Next action:** Design the commit rule (mask-last-k or two-partial agreement).

### `docker-scope-cuda` — Re-scope Docker as a Linux/WSL server image (sm_75 and newer, locked deps)

- **Priority:** P2 · **Machine:** wsl · **Certification:** pending
- **Depends on:** `deps-py312-uv-lock`
- **Sources:** `docs/evaluation/research_20261208/E-packaging.md`, `Dockerfile`
- **Acceptance:** Image builds for sm_75/86/89 from the CUDA lock and runs once on the A2000 under WSL with the operator reachable.
- **Notes:** Containers cannot use the Mac GPU or microphone; Docker is not the volunteer path.
- **Next action:** Add CUDA_ARCHS for 75 and 86.

### `final-model-quant-screen` — Screen a smaller or re-quantized final model (E4B QAT, NVFP4, E2B for short finals)

- **Priority:** P2 · **Machine:** mac · **Certification:** pending
- **Depends on:** `deps-mlx-group`
- **Sources:** `docs/evaluation/research_20261208/A-acceleration.md`, `docs/latency_next_experiments.md`
- **Acceptance:** Declared screen passes the latency gate and a bilingual quality review in the P4 packet style.
- **Notes:** The registry names a smaller/faster final model as an open lever.
- **Next action:** Pick candidates with pinned revisions.

### `mac-ane-stt-offload` — Screen English STT on the Neural Engine (Core ML Parakeet helper) to free the GPU

- **Priority:** P2 · **Machine:** mac · **Certification:** pending
- **Depends on:** `deps-mlx-group`
- **Sources:** `docs/evaluation/research_20261208/A-acceleration.md`
- **Acceptance:** A declared screen passes the 15 %/150 ms gate with tail and text guards; ANE/GPU contention measured; human review before any default change.
- **Notes:** Core ML ports are in scope for screens only (Willem, 2026-12-08). About 86 partial STT calls per 360 s run overlap a Gemma call.
- **Next action:** Write the screen declaration and a Swift helper design.

### `nemotron-streaming-stt-screen` — Screen NVIDIA Nemotron cache-aware streaming STT

- **Priority:** P2 · **Machine:** mac · **Certification:** pending
- **Depends on:** `deps-mlx-group`
- **Sources:** `docs/evaluation/research_20261208/A-acceleration.md`, [nemotron-speech-streaming-en-0.6b](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)
- **Acceptance:** A declared screen passes its latency gate and WER guard on the sermon clips; the declaration states why a model trained for chunked streaming differs from the closed streaming_stt arm (Parakeet TDT through parakeet-mlx transcribe_stream); human review.
- **Notes:** Community MLX ports are in scope for screens only. Nemotron 3.5 streaming adds ES and language ID (lead).
- **Next action:** Pin a port by revision and state why the mechanism differs from the closed arm.

### `pypi-publication` — PyPI trusted publisher, public artifact uploads and release tag

- **Priority:** P2 · **Machine:** any · **Certification:** pending
- **Depends on:** `pr-192-integration`
- **Sources:** `docs/mac_implementation_status.md`, `.github/workflows/pypi.yml`, `docs/evaluation/overnight_20260911/STATUS.md`
- **Acceptance:** Deferred by decision on 2026-09-11: no PyPI publication is planned. If publication is later wanted: map the trusted publisher (owner wrbell, repo stark-translate, workflow pypi.yml, environment pypi), set the repository variable PYPI_PUBLISH_ENABLED=true, push a new version tag, and see the PyPI workflow green.
- **Notes:** Publication is explicitly pending by user choice; source/issue publishing and final main merge are authorized. Local wheel/sdist/Mac ZIP artifacts are already mechanically validated, which does not authorize PyPI/GHCR/release uploads. 2026-09-11: annotated tag v2026.14.0.0 pushed on main 50f81c6 with user authorization. release.yml succeeded (GitHub Release with wheel/sdist/Mac ZIP), release-win.yml succeeded (MSI uploaded), pypi.yml built but the publish job failed with invalid-publisher (no trusted publisher mapped), docker.yml failed on a pre-existing Dockerfile defect (workers.py not copied into the build context) that had failed every main push since 2026-09-10. 2026-09-11: Willem decided not to publish to PyPI. The publish job in pypi.yml is now gated on the repository variable PYPI_PUBLISH_ENABLED (unset, so it is skipped and no longer fails on tags); the build job still validates the release identity, wheel and out-of-checkout smoke on every tag. Published tags do not move. 2026-12-08: PyPI stays off; wheels go to GitHub Releases instead.
- **Next action:** None while deferred. To publish later: map the trusted publisher, set PYPI_PUBLISH_ENABLED=true and push a new tag; the v2026.14.0.0 tag itself is never re-pushed.

### `eou-endpointing-feasibility` — Semantic end-of-utterance classifier for the silence countdown

- **Priority:** P3 · **Machine:** mac · **Certification:** not applicable
- **Depends on:** none
- **Sources:** `docs/evaluation/series4_20260912/P3-eou-feasibility/README.md`, `docs/latency_next_experiments.md`
- **Acceptance:** An offline study separates true silence-final ends from internal pauses that resumed speech well enough (false-complete rate on ≥ 192 ms internal pauses far below the hit rate on true ends) that a declared arm could shorten the 0.5 s countdown without adding spurious finals.
- **Notes:** 2026-09-12 (series 4 P3): Smart Turn v3.2 int8 ONNX (Pipecat, BSD-2) at its shipped 0.5 threshold on the six traced 360 s control replays: true ends judged complete 56–57 %, internal pauses 46–48 %, rank AUC 0.54–0.57; clip A misses 76 % of true ends. A 300 ms countdown on a complete verdict would save 180 ms on ≈ 25 finals per run at ≈ 5.5 spurious finals per run. No threshold tuned, no pipeline change.
- **Next action:** None planned. The 0.5 s countdown stays a policy floor; a different model would need its own offline study before any arm.

### `issue-138-hindi-zero-shot` — Hindi zero-shot baseline on church audio (#138)

- **Priority:** P3 · **Machine:** mac · **Certification:** pending
- **Depends on:** none
- **Sources:** [#138](https://github.com/wrbell/stark-translate/issues/138), `tools/offline_hindi.py`, `docs/evaluation/mac_v2026_14_hindi/README.md`, `docs/archive/research/multi_lingual.md`, `docs/evaluation/overnight_hindi/README.md`
- **Issue acceptance (verbatim intent):** A short baseline note: does zero-shot Hindi even work on church audio, and is a QLoRA week worth it this semester — via target_lang_code="hi" through the live pipeline, noting SOV partial garble, with 8 canaries and a few verse pairs.
- **Acceptance:** Written baseline note on church audio (does zero-shot Hindi work; is a QLoRA week worth it) with a QLoRA go/no-go. The issue asks for the live pipeline; the offline audio tool provides the baseline measurement only — a live Hindi target is not integrated.
- **Notes:** The separate offline church-audio R&D baseline is complete on E4B/E2B with every output archived. There are no Hindi references or human quality review and no live Hindi integration. User reaffirmed EN↔ES as the speed priority; no further Hindi work is scheduled.
- **Next action:** Await a later R&D decision and human Hindi review; keep live Hindi integration and QLoRA separate from EN↔ES optimization.

### `issue-177-mtp` — Gemma 4 MTP assistant drafter on MLX (#177)

- **Priority:** P3 · **Machine:** mac · **Certification:** pending
- **Depends on:** none
- **Sources:** [#177](https://github.com/wrbell/stark-translate/issues/177), `docs/archive/v2026.13/MAC_LATENCY.md`, `docs/mlx_mtp_notes.md`, `engines/mlx_spec.py`, `tools/mts_acceptance_probe.py`, `dry_run_ab.py`, `docs/evaluation/overnight_closeout_20260910/README.md`
- **Issue acceptance (verbatim intent):** Greedy-identical output; canary ≥7/8; medium p50 ≤0.85× post-EOS-fix E4B; drafter acceptance ≥30%. Otherwise MTP stays off; low acceptance was a timeboxed implementation investigation.
- **Acceptance:** Record the original timeboxed investigation and each promotion gate. Only greedy-identical output, canary ≥7/8, medium p50 ≤0.85× the post-EOS baseline and acceptance ≥30% together permit promotion; otherwise keep MTP off.
- **Notes:** The archived offline experiment had 33/33 greedy-identical outputs and 31.3% acceptance, but medium p50 1,339/1,393 ms (about 0.96×) failed the ≤0.85× speed gate; a ≥7/8 canary result was not established. The RoPE-offset hypothesis was rejected. Live requested/configured MTP fails before model loading; --no-mts explicitly selects the supported off path. #177 closed NOT_PLANNED at 2026-09-10T11:57:53Z as a negative/timeboxed investigation. Promotion acceptance remains unmet; implementation is deferred and certification pending.
- **Next action:** Keep MTP off. A distinct future upstream/runtime hypothesis requires new evidence and all promotion gates; closure is not an optimization certification.

### `macos-shortcuts` — macOS Shortcuts voice-command triggers

- **Priority:** P3 · **Machine:** mac · **Certification:** not applicable
- **Depends on:** none
- **Sources:** `docs/roadmap.md`
- **Acceptance:** Optional convenience; documented only if adopted.
- **Next action:** None scheduled.

### `multilingual-expansion` — Hindi and Chinese adaptation (roadmap Phase 8)

- **Priority:** P3 · **Machine:** both · **Certification:** pending
- **Depends on:** `issue-138-hindi-zero-shot`
- **Sources:** `docs/roadmap.md`, `docs/archive/research/multi_lingual.md`
- **Acceptance:** Per the roadmap: chrF++/COMET gates, adapter switching and display updates per language.
- **Notes:** Pending user decision; EN/ES gates come first.
- **Next action:** None scheduled.

### `v2026-9-followups` — llama.cpp deferred optimizations (-fa, -c 2048, prompt-cache reuse)

- **Priority:** P3 · **Machine:** wsl · **Certification:** pending
- **Depends on:** `cuda-latency-proposal`
- **Sources:** `docs/archive/v2026.9/GEMMA_OPTIM_PHASE2.md`, [#175](https://github.com/wrbell/stark-translate/issues/175)
- **Acceptance:** Each experiment meets the proposal's latency gate without canary regression.
- **Next action:** Folded into the CUDA proposal.

## Implemented

### `issue-131-smoke` — Post-dormancy boot and operator smoke (#131)

- **Priority:** P0 · **Machine:** mac · **Certification:** pending
- **Depends on:** `mac-live-mic-stall`
- **Sources:** [#131](https://github.com/wrbell/stark-translate/issues/131)
- **Issue acceptance (verbatim intent):** Operator UI loads, one partial + one final appear on audience display, no uncaught errors in the session log — including one live mic utterance EN→ES and ES→EN and confirmation that the factory prefers the configured adapters.
- **Acceptance:** Live built-in-microphone EN→ES and ES→EN utterances render a partial and a final on the audience display with clean session logs; controlled file replay alone does not satisfy the issue.
- **Evidence:** Controlled file-replay EN and ES sessions rendered captions and exited 0; review draft recovery passed (2026-09-09, base 5154fb9).
- **Evidence:** Live microphone attempt stalled the same night (see mac-live-mic-stall); the capture/readiness fix is integrated but untested against a real microphone.
- **Notes:** The original issue explicitly asks to confirm W16 CT2 preference. The factory retains adapter preference for the configured faster-whisper path; Mac English auto now selects Parakeet by deliberate policy. Document this distinction during the live EN/ES retest instead of claiming W16 is the Mac auto default. September 10 quiet-room readiness and synthetic acoustic attempts are recorded separately; a Spanish retest retained 160 ms of upstream loss. This supersedes the earlier statement that the integrated capture fix had no real-device test at all, without erasing the failed evidence.
- **Next action:** Further live microphone testing is prohibited for the rest of this session. At a later permitted attended session, retain clean EN/ES audience partial/final and adapter-selection evidence. Current file replays and the successful bounded device-identity probe do not close the remaining live pipeline acceptance.

### `issue-133-diarize-gate` — Live diarization on a rolling buffer (9.6.1 / #133)

- **Priority:** P1 · **Machine:** mac · **Certification:** pending
- **Depends on:** `natural-two-speaker`
- **Sources:** [#133](https://github.com/wrbell/stark-translate/issues/133), `docs/live_diarization.md`, `features/live_diarize.py`, `features/speaker_labels.py`, `docs/evaluation/overnight_20260911/L4-diarize-half-gate/README.md`, [PR #201](https://github.com/wrbell/stark-translate/pull/201), `tools/synthetic_two_voice_clip.py`
- **Issue acceptance (verbatim intent):** Two-speaker dry-run shows distinct speaker labels on finals without blowing p95 caption latency. Offline path still works.
- **Acceptance:** With `--diarize`, a natural two-speaker clip yields distinct speaker labels on finals, final p95 stays within +50 ms of `--diarize` off (tools/replay_bench.py), and the offline pyannote path still runs.
- **Notes:** Code is in: rolling buffer, separate daemon (`embed` or `pyannote` mode), speaker on finals/CSV/JSONL/WebSocket. The gate has not been run; it needs HF_TOKEN or SpeechBrain ECAPA plus labeled two-speaker audio. 2026-09-11 screening (PR #201, main 50f81c6): --diarize-python lets the embed daemon run from the audited Torch 2.13 venv (SpeechBrain ECAPA at the pinned revision, offline); the daemon now reads WAVs with soundfile because TorchAudio 2.11 delegates load() to TorchCodec. Twelve serial replays (three off/on pairs on the natural 150 s church clip and on a 61 s synthetic two-voice Piper clip): all exit 0, final captions byte-identical between arms; silence-final p95 with --diarize within +50 ms of off in 3/3 church pairs and 2/3 synthetic pairs (n=8-10 per run, no p95 claim); labels deterministic across repeats, 8/9 labeled synthetic finals consistent with a stable speaker mapping, speaker filled on 9/10 finals; two accented-voice turns produced no final in either arm. Natural two-speaker labels remain pending; default stays off.
- **Next action:** Run the same paired replay_bench gate on the natural two-speaker recording with human transition labels once natural-two-speaker is available; keep --diarize off by default.

### `lite-cpu-inference` — Lite CPU inference profiles (no GPU) — implementation

- **Priority:** P1 · **Machine:** any · **Certification:** pending
- **Depends on:** none
- **Sources:** `stark_translate/profiles.py`, `operator_app/lite_preflight.py`, `tools/llama_runtime.py`, `docs/lite_profiles.md`, `docs/evaluation/lite_cpu_smoke_20260910.json`, `docs/evaluation/lite_cpu_quality_preparation_20260910.json`, `docs/evaluation/lite_cpu_quality_smoke_20260910.json`, `docs/evaluation/overnight_endurance_20260910/README.md`, `docs/evaluation/mac_followup_20260910/lite-cadence-result.md`, `docs/evaluation/mac_followup_20260910/cpu-stt-comparison.md`, `docs/evaluation/mac_followup_20260910/lite-deadline-result.md`, `docs/evaluation/mac_followup_20260910/final-760e948/installed-delivery.md`
- **Acceptance:** A documented CPU-only profile installs from the `lite-cpu` extra, passes setup/preflight, and runs EN/ES replay end to end on a machine without a GPU; smoke evidence recorded. Performance on an x86 CPU host and natural-speech quality are certified separately.
- **Evidence:** 2026-09-10: isolated Mac CPU install of the Torch-free lite-cpu extra; stark-translate-lite setup/doctor; synthetic EN and ES caption + TTS replays completed (docs/evaluation/lite_cpu_smoke_20260910.json).
- **Evidence:** 2026-09-10: installed lite-cpu-quality E2B inference completed on Mac CPU with native GPU layers disabled; output and artifact hashes are retained in docs/evaluation/lite_cpu_quality_smoke_20260910.json. This is functional smoke, not performance certification.
- **Evidence:** 2026-09-10→11: source 760e948 V6 isolated lite-cpu install passed EN/ES file smokes and a separate 3,640.053-second full English service: 467 finals, 214 previews, all 1,188 writes and 46 terminal checks passed, EOF/source ledger complete, exits 0 and no forced cleanup. The sampled final queue reached eight; first-partial median was 6096.0 ms. This is Mac CPU functional evidence, not fast-production/x86/human-quality certification.
- **Notes:** Profile/setup/doctor/launcher integration and isolated Mac CPU synthetic EN/ES smokes are recorded. Natural English session 20260910_053518_894101_en completed on 752 with 468 finals/271 previews consistent, 1,979 writes complete and cleanup. First translated preview coverage 174/468 and large observed final tails do not support fast-production recommendation. Three selected waveform windows match; no all-source coverage, x86/RAM-floor or human-quality certification. Frozen eddb0ad cadence screen completed 24 runs but selected 0/4 arms because of preview loss. Separate CPU STT quality v2 completed 600 items: base WER 8.97% versus small 5.38% EN, 11.52% versus 5.21% ES, above the frozen tolerance in all repeats. Shorter base calls do not qualify a pipeline trial. Original missing-SoundFile failures remain separate; fresh evaluation dependencies preserve all prior versions. Independent CPU Lite deadline screen completed 24 technically valid runs at 0.6-second cadence, selecting 0/4 EN/ES arms. No independently qualified components exist for confirmation or combination; defaults remain unchanged. V6 installed validation adds a fresh complete file-service source ledger and required-write/cleanup proof on 760e948. The 111 hallucination-policy rejections are machine classifications, not human-reviewed missed speech. The full physical trace is truncated and unassessable; whole-session counters cannot reconstruct it.
- **Next action:** Preserve completed Mac V6 delivery and rejected cadence/deadline/base experiments; do not repeat them as routine confirmations or promote defaults. Continue separately approved x86 CPU/RAM-floor, RTX 2070 and human-quality evaluation. Sparse previews and long observed tails remain a product limitation.

### `ws-keepalive-resync` — Websocket keepalive, snapshot on connect, reconnect backoff, slow-client isolation

- **Priority:** P1 · **Machine:** any · **Certification:** pending
- **Depends on:** none
- **Sources:** `docs/evaluation/research_20261208/D-robustness.md`
- **Acceptance:** Display drop/reconnect and slow-client fault tests pass; no caption change on replay.
- **Notes:** Server pings (20 s, 60 s timeout), a monotonic seq on every event, snapshot on resync, and an awaited broadcast with a per-client send timeout (slow client closed, then resyncs; tools/caption_log.py) are on the branch with unit tests. Displays use StarkDisplayConnection.link (backoff, resync, dedupe, offline marker, wake lock). The operator caption widget keeps its own 3 s retry client and does not send resync.
- **Next action:** Run the attended browser check: load a display, toggle the network offline and online, and confirm the last caption stays, the marker shows, and no caption repeats or is lost.

### `issue-137-active-learning` — Active learning — low-confidence to operator correction (#137)

- **Priority:** P2 · **Machine:** both · **Certification:** pending
- **Depends on:** none
- **Sources:** [#137](https://github.com/wrbell/stark-translate/issues/137), `operator_app/review.py`, `tools/review_data.py`, `tools/merge_corrections.py`, `tests/test_operator_review.py`, `tests/test_correction_import_safety.py`, `docs/evaluation/mac_followup_20260910/correction-handoff.md`
- **Issue acceptance (verbatim intent):** An operator can correct a caption and that pair lands in a dated corrections corpus. Retrain script documented even if the first retrain is a dry run.
- **Acceptance:** An operator approves a correction from a recorded Sunday session, the pair reaches a dated corpus with provenance, and the documented correction → merge → smoke-retrain workflow is exercised. The first retrain may be a dry run; a merger dry run alone is not the retrain step.
- **Notes:** Review drafts survived save/reload on a real replay while original diagnostics remained unchanged. The actual unapproved correction was rejected by scratch training/evaluation export; merger now rejects explicit unapproved, excluded, evaluation-only and protected holdout targets. Conditional correction→merge→CPU trainer-preflight commands are documented. No human-approved Sunday correction or smoke-retrain execution is fabricated.
- **Next action:** After human approval of a recorded Sunday correction, run the documented scratch export/merge and actual trainer CPU preflight with real WSL inputs, retaining dated provenance. Live mic is not an extra prerequisite for reviewing a recorded session.

### `wsl-training-recipe-checks` — Repair unexecuted W17 projection and domain-corpus recipe assumptions

- **Priority:** P2 · **Machine:** wsl · **Certification:** pending
- **Depends on:** `wsl-phase4`
- **Sources:** `training/run_w17_curriculum.sh`, `training/run_gemma4_e4b_domain_sft.sh`, `training/CLAUDE.md`, `tools/training_preflight.py`
- **Acceptance:** W17 uses real Whisper projection module names and compatible initialization shape/rank; domain SFT resolves the intended versioned corpus explicitly and rejects missing configured inputs before training. A dry-run command/data inspection is recorded on WSL.
- **Notes:** W17 now uses out_proj, explicitly validates rank/shape and source LoRA tensors, initializes newly expanded DoRA magnitudes and materializes its JSON selection into aligned audio data. Domain SFT requires explicit versioned corpora. Real CPU preflight inspects trainer/config/data/safetensors and fails on missing inputs. Mac tests and conditional WSL commands are retained; actual WSL adapter/corpus execution remains pending.
- **Next action:** Run the repaired CPU preflight on WSL with the real W16/v2 adapters, prepared corpora and complete holdouts before any GPU training.

### `mac-runtime-audit` — Monthly installed audit of the promoted Mac runtime

- **Priority:** P3 · **Machine:** mac · **Certification:** pending
- **Depends on:** `mac-torch213-promotion`
- **Sources:** `scripts/audit_mac_runtime.sh`, `tools/check_dependency_audit.py`, `docs/packaging/macos.md`, `docs/evaluation/series3_20260912/P3-runtime-smoke/README.md`
- **Acceptance:** scripts/audit_mac_runtime.sh --output DIR run against the pointer-selected runtime reports zero known vulnerabilities across every installed distribution (first-party skipped), with a dated receipt, at least monthly.
- **Notes:** 2026-09-11: pip-audit of venv site-packages: 0 findings across 124 distributions; --runtime mac check passed; installed smoke of the venv wheel passed from outside the checkout. CI's weekly audit strips torch/mlx and cannot cover this environment. No scheduler is installed on the Mac.
- **Next action:** Run scripts/audit_mac_runtime.sh monthly (or before each dependency change) and keep the receipt; Willem decides whether to schedule it.

## Validated

### `issue-134-sunday-dry-run` — Dry-run with the operator runbook (#134)

- **Priority:** P0 · **Machine:** mac · **Certification:** met
- **Depends on:** none
- **Sources:** [#134](https://github.com/wrbell/stark-translate/issues/134), `docs/operator_runbook.md`, `docs/evaluation/overnight_endurance_20260910/README.md`, [#193](https://github.com/wrbell/stark-translate/issues/193), [#194](https://github.com/wrbell/stark-translate/issues/194), [README.md](https://github.com/wrbell/stark-translate/blob/0483f81a57a3ee689b51cda70ed0b8dc85e7926d/docs/evaluation/overnight_endurance_20260910/README.md), `docs/evaluation/overnight_closeout_20260910/README.md`
- **Issue acceptance (verbatim intent):** Walk the runbook on church hardware or a laptop stand-in; time setup → first caption; capture one full hymn plus one spoken segment; a written dry-run note exists (what worked, what broke, time-to-first-caption) and blocking UX holes have their own issues.
- **Acceptance:** Per the issue text: walk the runbook on church hardware or a laptop stand-in (stand-in explicitly permitted); time setup → first caption; capture one full hymn plus one spoken segment; write the dry-run note (what worked, what broke, time-to-first-caption) and file follow-up issues for blocking UX holes. The issue does not add a live-microphone or human-walkthrough requirement beyond that text.
- **Notes:** The laptop stand-in used the installed 752ab9a Standard runtime on the uncropped 3,640.053 s natural English service. Session 20260910_043120_839144_en completed exit 0 with consistent bounds for 563 finals and 2,814 previews, all 7,594 required writes complete and observed cleanup. Actual SPA hymn→prayer chronology, prepared operator launch-to-first-server-preview 436.790088 s and actual Start-to-first-server-preview 420.492–420.762 s (including 403.1448125 s of source zeros), operator/helper steps and a post-Stop long summary are retained. First-install/download time was not measured; the summary omitted the transcript middle and is not human-reviewed. Original b65 failures stay separate. The written report and verified archive are linked; remaining hymn behavior is mapped to #193 and #194 as quality follow-ups; earlier operator UX blockers were fixed. #134 closed COMPLETED at 2026-09-10T11:57:48Z after the recorded source merge.
- **Next action:** Rehearsal acceptance is met. Continue open hymn/quality follow-ups #193/#194 and separate microphone/device/human gates without relabeling them as #134 requirements.

### `mac-cpu-test-suite` — Source-bound CPU, GPU and prescribed static validation

- **Priority:** P0 · **Machine:** mac · **Certification:** met
- **Depends on:** none
- **Sources:** `docs/mac_implementation_status.md`, `.github/workflows/test.yml`, `docs/evaluation/overnight_validation_20260910.json`, `docs/evaluation/mac_followup_20260910/capture-source-validation.md`, `docs/evaluation/mac_followup_20260910/final-c13f51f/source-validation.md`, `docs/evaluation/mac_followup_20260910/final-760e948/source-validation.md`
- **Acceptance:** Recorded pass/skip/coverage in mac_implementation_status.md above the test.yml coverage gate.
- **Notes:** Frozen 752ab9a351815feee4b8cd155f732c588cb30a6c passed 2,363 CPU-suite tests with four skips and 63.80% coverage. Three separate real GPU regressions passed in 21.16 s. Ruff/format, mypy engines/settings, widened CI-scope Bandit and all six HTML5 Tidy checks passed. The earlier 2,213-test receipt is historical and must remain unchanged when the current validation companion is refreshed. Subsequent capture repair/fake-interface correction passed full f7b959d CI: 2,834 tests, six skips, 20 subtests and 66.49% coverage on both Python 3.11/3.12. Six earlier d7ed43d fixture failures remain preserved. Installed Lite audit covered 60 dependencies with zero known vulnerabilities; [eval] and unchanged broader environments were not cleared. Earlier source c13f51f passed 2,837 local CPU tests, four skips and 20 subtests at 66.62% coverage; three actual MLX tests and all 11 static commands passed. Separate isolated pre-commit passed seven hooks. Exact-head GitHub Python 3.11/3.12 each passed 2,835 tests, six skips and 20 subtests at 66.49%; its successful coverage-comment step had a separately repaired JSON-input reporting annotation. Current 760e948 passed 2,861 local CPU tests, four skips and 20 subtests with 66.76% coverage in 137.85 seconds; three actual text-only MLX tests passed in 21.50 seconds, all 11 prescribed static commands and seven isolated pre-commit hooks passed. Exact-head GitHub Python 3.11/3.12 each passed 2,859 tests, six skips and 20 subtests at 66.63% coverage; durations were 138.03/137.74 seconds. The corrected JSON coverage-comment input succeeded on Python 3.11; Python 3.12 comment step was intentionally skipped. Original pytest-wrapper state-write failure is retained; its passing pytest was reused and only remaining checks ran in the continuation. V6 installed assessments separately retain two Standard Torch findings and zero Lite findings, including evaluation dependencies; this is not blanket security clearance.
- **Next action:** Keep exact-source test and failure receipts intact. Final documentation/render/link checks passed; validate future changes separately without inferring human/device or global security certification.

### `mac-defaults-frozen` — Retain Mac defaults after separate 48-run and 96-run English screens

- **Priority:** P0 · **Machine:** mac · **Certification:** met
- **Depends on:** none
- **Sources:** `docs/evaluation/mac_v2026_14_screening/README.md`, `docs/mac_implementation_status.md`, `docs/evaluation/overnight_screen_20260910/README.md`
- **Acceptance:** Recorded screening decisions retain E4B, 0.5 s silence and 0.6 s cadence unless a matched both-model improvement and the separate quality gate justify a change. Rejected arms do not justify an unmeasured combined configuration.
- **Evidence:** Historical v2026.14 screen: 48/48 runs across eight configurations × two models × three pairs; no consistent both-model winner and no combined configuration recommended.
- **Evidence:** Separate September 10 screen: 96/96 valid runs, 672 finals and 0/28 selected experiment/model arms. Defaults remain unchanged; these distinct cohorts are not pooled.
- **Next action:** Retain both negative reports and unchanged defaults. Any new experiment needs a distinct hypothesis; a default change still requires matched gains and human quality review.

### `mac-reliability-implementation` — v2026.14 Mac reliability source integrated in main

- **Priority:** P0 · **Machine:** mac · **Certification:** met
- **Depends on:** none
- **Sources:** `docs/mac_implementation_status.md`, [PR #192](https://github.com/wrbell/stark-translate/pull/192), `docs/evaluation/overnight_endurance_20260910/README.md`, `docs/evaluation/overnight_closeout_20260910/README.md`
- **Acceptance:** Merged to main through PR #192 with the human, device and visible-browser gates recorded as still open.
- **Notes:** Operator/session reliability, schema 2 timing, setup, safe Review/export and packaging are integrated. 752 CPU/GPU/static checks passed; the 96-run screen selected no arms. Repaired Standard and CPU Lite completed their independent natural-English runs with consistent retained spans and durable writes/cleanup; selected waveforms match and the old failure is preserved. Docker publication guard is implemented. Evidence and #193/#194 links are recorded; source merged at 3e935fe39b96e7b0aa62a74711307f2b3e31a18c; device/human gates remain separate.
- **Next action:** Source integration acceptance is met; continue actual live-mic, independent outputs and human-quality validation separately.

### `pr-192-integration` — Integrated source merged through PR #192

- **Priority:** P0 · **Machine:** any · **Certification:** met
- **Depends on:** none
- **Sources:** [PR #192](https://github.com/wrbell/stark-translate/pull/192), `docs/overnight_status.md`, `docs/evaluation/overnight_screen_20260910/README.md`, `docs/evaluation/overnight_endurance_20260910/README.md`, `docs/evaluation/overnight_closeout_20260910/README.md`
- **Acceptance:** PR #192 marked ready with integrated operator, Lite, latency and failure-recovery changes, CI green on the final head, and root-recorded evidence; main advances only at the authorized merge, without publishing a release.
- **Notes:** Actual merge 3e935fe39b96e7b0aa62a74711307f2b3e31a18c at 2026-09-10T11:57:22Z; final reviewed head ab66ad2929e61171e4ab9c7c77685ba1ac988577 passed 2,398 tests with four skips on each Python 3.11/3.12 CI job. Bootstrap delivery verifies executable ZIP bootstrap and 152 unchanged runtime members versus 84832fb. Earlier 752 endurance, 848 cleanup checks and negative 96-run screen remain separate evidence. No package publication or device/human certification.
- **Next action:** None for source integration. Continue remaining latency, human/device and hardware work; release publication needs the separate user decision.

### `issue-132-tts-routing` — Multi-channel TTS routing code and tests (9.4.1 / #132)

- **Priority:** P1 · **Machine:** mac · **Certification:** met
- **Depends on:** none
- **Sources:** [#132](https://github.com/wrbell/stark-translate/issues/132), `tests/test_tts_multichannel.py`, `tests/test_phase9_4_1_tts_device.py`, `settings.py`, `docs/evaluation/tts_routing_20260910/README.md`, `docs/evaluation/mac_followup_20260910/tts-routing-acceptance.md`, `docs/evaluation/mac_followup_20260910/integration-closeout/README.md`
- **Issue acceptance (verbatim intent):** Operator can send TTS to a chosen output device; EN and ES can be routed independently. Tests cover the new engine path.
- **Acceptance:** Hardware-independent part: per-language output map (`--tts-device-en/es`, `STARK_TTS_OUTPUT_DEVICES`), operator persistence and hotplug retry covered by tests. Physical part: an operator routes EN and ES to two real outputs and hears each — tracked as `physical-second-output`.
- **Evidence:** Actual operator UI persisted independent EN/ES output routes across reload and an idle operator restart; original settings were restored.
- **Evidence:** Production Piper and output resolution completed EN on MacBook speakers and ES on Microsoft Teams virtual output, twice, including a clean a8511ee retest after the explicit pinned-voice path fix. Both native streams completed. Existing issue comments explicitly allow a virtual second route.
- **Evidence:** Routing, operator configuration/argv and target-language forwarding tests pass in the full Python 3.11/3.12 CI on 476e349 (2813 passed, 6 skipped per interpreter). The dated acceptance audit binds these separate UI, native and software observations without claiming integrated caption-triggered playback.
- **Notes:** Actual operator controls persisted independent EN/ES routes across reload and restart. Production Piper and output resolver completed EN on MacBook speakers and ES on Microsoft Teams virtual output, including explicit pinned voice paths after a symlink resolver fix. Native stream completion is established; human audibility, far-end reception and physical unplug/replug remain separate pending gates. Original issue allows virtual routing. Issue #132 closed COMPLETED at 2026-09-11T01:00:33Z after PR #196 merged; actual acceptance comment and API receipts are retained.
- **Next action:** Keep integrated caption-triggered playback, human audibility, virtual far-end reception and physical unplug/replug as separate follow-ups. The issue is closed within its original virtual-or-physical selected-routing scope. No microphone capture or speaker playback is permitted for the rest of this session.

### `mac-torch-security-migration` — Patched Mac Torch/audio candidate feasibility

- **Priority:** P1 · **Machine:** mac · **Certification:** met
- **Depends on:** none
- **Sources:** `docs/evaluation/overnight_security/README.md`, `pyproject.toml`, `docs/evaluation/mac_followup_20260910/torch-full-application-candidate.md`, `docs/evaluation/overnight_20260911/L6-torch213-candidate/README.md`
- **Acceptance:** A compatible patched Mac Torch/audio dependency set passes installed imports, VAD and real EN/ES inference, with an explicit full installed audit result. No incompatible forced install or changed frozen benchmark environment.
- **Notes:** A fresh Mac arm64 Python 3.11 full-application candidate with Torch 2.13/TorchAudio 2.11 passed installed native imports, bundled VAD, pip check, selected-extra metadata checks and actual normalized EN/ES replay: all 19 validation checks per language. Full installed audit: zero known findings across 123 third-party distributions, unpublished first-party explicitly skipped. Working stt_env and production bounds are unchanged. This meets compatible-candidate feasibility acceptance, not final-source production migration or performance certification. 2026-09-11: a second candidate built from current main (9983f68 source, scratch pyproject only) passed metadata, hash-pinned install, pip check, native imports/VAD smoke and a 124-distribution audit with zero findings; EN/ES normalized replays passed every validator check; three alternating paired 150 s church-clip replays against stt_env produced byte-identical finals with silence-final p50 within max(5%,100 ms) in 3/3 pairs and flat Metal peaks (n=8 per run, equivalence screen only). Launcher and stt_env untouched. 2026-09-11 afternoon: promoted — see mac-torch213-promotion (PRs #208, #210; evidence docs/evaluation/followup_20260911/P-torch213-promotion/README.md).
- **Next action:** Promotion completed on 2026-09-11 (mac-torch213-promotion); keep stt_env unmodified as the rollback environment.

### `mac-torch213-promotion` — Torch 2.13 Mac runtime promotion with launcher pointer and rollback

- **Priority:** P1 · **Machine:** mac · **Certification:** met
- **Depends on:** `mac-torch-security-migration`
- **Sources:** `pyproject.toml`, `constraints/macos-arm64-py311-runtime.txt`, `scripts/runtime_env.sh`, `operator_app/preflight.py`, `docs/packaging/macos.md`, `docs/evaluation/followup_20260911/P-torch213-promotion/README.md`, `docs/evaluation/followup_20260911/STATUS.md`, `docs/evaluation/series3_20260912/P1E-endurance/README.md`
- **Acceptance:** The launcher resolves the promoted venv (Torch 2.13.0 / TorchAudio 2.11.0, audited constraints) by default through .stark-python with a tested one-line rollback to the unmodified stt_env; doctor/preflight pass for EN and ES on both environments; the installed audit has zero findings; normalized EN/ES replay checks pass; paired 150 s replays against stt_env are byte-identical with silence-final p50 within max(5 %, 100 ms).
- **Notes:** 2026-09-11: PR #208 pinned torch==2.13.0 (mlx) and torch==2.13.0/torchaudio==2.11.0 on darwin/arm64 (diarization), added constraints/macos-arm64-py311-runtime.txt (audited 122 pins), moved preflight to the new bounds and added the .stark-python launcher pointer (STARK_PYTHON > VENV > pointer > VIRTUAL_ENV > CONDA_PREFIX > stt_env > venv). venv/ was built from main 337790a with a hash-pinned resolution byte-identical to the audited candidate's third-party set; pip check, native smoke and pip-audit (0/124) passed; doctor passes en/es/en+diarize. GPU revalidation: FLEURS EN and ES replays passed_functionality (19/19 checks each); 3/3 paired 150 s replays vs stt_env byte-identical (26/26) with silence-final p50 deltas -85.5/+10.4/-26.4 ms, previews within 2 pp, Metal flat. The rollback drill found that the new preflight bound rejected Torch 2.10; PR #210 accepts the retained rollback ranges with a note, and the final drill on main 77de207 passes readiness on both pointers. stt_env freeze SHA256 a09be842… unchanged. Equivalence screen only: no speed, p95, human-quality or live-microphone claim. 2026-09-11: a 3,640 s file-replay service run through the operator on the promoted runtime completed cleanly (563 finals, health ready throughout, peak Metal 8.7 GiB, no RSS growth; docs/evaluation/series3_20260912/P1E-endurance/README.md); observational only.
- **Next action:** Attended microphone session on the promoted environment before the Sunday 2026-09-13 service; rollback is printf '%s\n' "$PWD/stt_env/bin/python" > .stark-python. launchd render/install and bootstrap now honour the pointer (PR #213).

### `overnight-latency-scheduling` — Opt-in bounded scheduling and caption delivery instrumentation

- **Priority:** P1 · **Machine:** mac · **Certification:** met
- **Depends on:** none
- **Sources:** `tools/latency_experiments.py`, `tools/latency_scheduler.py`, `tools/caption_delivery.py`, `tools/overnight_bench.py`, `docs/current_architecture.md`, `docs/evaluation/overnight_screen_20260910/README.md`
- **Acceptance:** Merged into the PR branch behind opt-in flags with tests; a frozen-screen replay shows a matched delivery improvement on both models or the experiment is recorded as rejected.
- **Notes:** Opt-in implementation and tests are integrated. The complete 96-run screen recorded the negative outcome: 0/28 experiment/model arms selected; all remain opt-in, with no ordinary confirmation or combination justified. This meets this item's acceptance alternative of recording rejected experiments, not the separate sub-second or quality gates.
- **Next action:** Retain negative evidence and unchanged defaults. Any follow-up needs a new explicit hypothesis and separate evidence.

### `overnight-reliability` — Process supervision, work leases and isolated audio capture

- **Priority:** P1 · **Machine:** mac · **Certification:** met
- **Depends on:** none
- **Sources:** `operator_app/processes.py`, `operator_app/work_lease.py`, `operator_app/support.py`, `tools/capture_worker.py`, `tools/isolated_audio.py`, `tools/pipeline_health.py`, `docs/evaluation/mac_followup_20260910/capture-loss-accounting.md`, `docs/evaluation/mac_followup_20260910/stop-cancellation.md`, `docs/evaluation/mac_followup_20260910/final-c13f51f/source-validation.md`, `docs/evaluation/mac_followup_20260910/final-760e948/source-validation.md`, `docs/evaluation/mac_followup_20260910/final-760e948/installed-delivery.md`
- **Acceptance:** Operator status derives from live pipeline health (frames, heartbeats) rather than file presence; stalled capture surfaces as a failure; tests cover the new modules.
- **Notes:** Integrated health/readiness, owned-process cleanup, work leases, bounded capture handoff, required-write ledger and support/logging contracts are tested. Repaired installed Standard completed all 7,594 required writes with zero pending/failed and verified pipeline/descendant cleanup. Original source-bound failure remains recorded; the 752 buffer-discard and authoritative-final guards address its discovered reliability defects with regression coverage. Real-microphone behavior still needs the next attended retest; file evidence does not certify it. d7ed43d closes FIFO/native-overflow accounting holes through pause/stop, including losses with no subsequent frame and statuses parsed but not consumed. Unknown native sample loss stays null; ordinary Stop-tail residue stays informational. Mocked 45 tests/20 subtests and independent review passed; native reliability is still unvalidated. Python 3.11 wait_for could swallow the first Stop as queue.get completed; the same-task asyncio.timeout repair preserves the 0.1-second idle timeout. A deterministic in-memory restoration reproduces the old failure; focused production-loop/capture checks pass 88 tests plus 20 subtests. The earlier c13f51f source validation remains separate historical evidence. Current 760e948 CPU/MLX/static/CI checks cover the integrated repairs, including the blank-preview guard and bounded monitor reader; all six HTML5 Tidy checks passed. The current runbook links root-recorded operator evidence. Native capture, physical outputs and human approval remain separate pending gates. V6 completed four installed CLI/launcher operator checks (24 HTTP 200 responses) and six file-session terminal validators, with 5,533 required writes and clean process cleanup. These read-only operator checks did not exercise live audio or browser interaction.
- **Next action:** Retain implementation evidence and pursue only the separately listed native capture, physical output and human-quality gates when their required inputs are available.

### `packaging-artifacts-local` — v2026.14 wheel, sdist and Mac ZIP local validation

- **Priority:** P1 · **Machine:** mac · **Certification:** met
- **Depends on:** none
- **Sources:** `docs/evaluation/mac_v2026_14_installation.md`, `docs/evaluation/overnight_artifact_validation_20260910.json`, `docs/evaluation/overnight_endurance_20260910/README.md`, `docs/evaluation/mac_followup_20260910/final-760e948/installed-delivery.md`
- **Acceptance:** Outside-checkout install, launcher checks and installed EN/ES inference recorded with artifact hashes.
- **Notes:** Fresh clean 760e948 V6 local delivery passed all seven stages: freeze, build, install, installed audit completion, smokes, two full services and final summary. Three unique artifacts were verified (canonical wheel plus identical sdist/Mac-ZIP wheel rebuilds, 174 wheel members and 169 source-bound runtime members). Wheel SHA256 70c52b836a7855787a17d67d18dc7fc56e21e289332d883337d8a9a24f949c9b. Standard and Lite installed outside the checkout; both direct CLI and copied launcher served all six HTTP checks (24 responses total). Four EN/ES smokes and separate 3,640.053-second Standard/Lite services passed all six terminal validators, totaling 1,054 finals, 3,101 previews and 5,533 writes with EOF/source accounting and no forced cleanup. Standard full service exercised one suppressed empty target; both full physical traces remain unassessable. Working stt_env and baseline inventories were unchanged. Standard retains two known Torch findings; Lite audit found zero, including evaluation extras. Original V1–V5 failures, c13 source cohorts and earlier 752 artifacts remain separate. Archive assembly and standalone verification passed; final documentation checks passed; local packaging acceptance itself is met without claiming publication, causal speed, human quality or device certification. 2026-09-11: the promoted Mac runtime (venv, Torch 2.13.0 / TorchAudio 2.11.0) resolves the two retained Torch findings with a zero-finding installed audit; stt_env is unchanged as the rollback environment (mac-torch213-promotion).
- **Next action:** Retain the passed V6 artifacts and receipt bindings after PR #196 merge. Future runtime or packaging changes need appropriate fresh validation. PyPI/GHCR/release uploads and new tags remain deferred.

### `docs-refresh-remaining` — Documentation refresh — remaining areas after the overnight docs pass

- **Priority:** P2 · **Machine:** any · **Certification:** met
- **Depends on:** `pr-192-integration`
- **Sources:** `docs/overnight_status.md`, `docs/evaluation/overnight_endurance_20260910/README.md`, `docs/evaluation/mac_followup_20260910/final-760e948/README.md`, `docs/evaluation/mac_followup_20260910/final-760e948/source-validation.md`, `docs/evaluation/mac_followup_20260910/final-760e948/installed-delivery.md`
- **Acceptance:** Every README/CLAUDE/AGENTS guide describes current behavior from source, historical numbers live only under dated archive links, and tests/test_documentation.py plus render/link checks pass.
- **Notes:** Current README, CLAUDE and AGENTS guides, Mac setup/operator runbook, roadmap, status and canonical 43-item backlog now distinguish actual 760 source checks and completed V6 installed delivery from older failed c13/V5 and historical cohorts. Archive assembly and standalone reconstruction verified 993 evidence members plus inventory. The four masked CI fields and three embedded package-description fields have explicit hash-bound derivatives; dependency results and failures remain retained. All 38 documentation contract tests passed, backlog schema/render checks passed, and local links passed for 20 canonical guides plus 12 final-packet documents. No defaults, acceptance strings or human/device/CUDA/publication gates were relaxed. Actual PR #196 merge (2026-09-11T01:00:13Z) and #132 closure (2026-09-11T01:00:33Z) are recorded separately in the integration closeout.
- **Next action:** Keep guides synchronized with actual integration/issue events and preserve historical source identities; later human/device/CUDA or release work must update its own evidence.

### `overnight-operator-ui` — Operator UI caption and QR widgets

- **Priority:** P2 · **Machine:** mac · **Certification:** met
- **Depends on:** none
- **Sources:** `displays/operator/widgets/captions.js`, `displays/operator/widgets/qr.js`, `displays/operator/widgets/sparkline.js`, `docs/operator_runbook.md`, `docs/evaluation/mac_followup_20260910/final-c13f51f/source-validation.md`, `docs/evaluation/mac_followup_20260910/final-760e948/source-validation.md`, `docs/evaluation/mac_followup_20260910/final-760e948/installed-delivery.md`
- **Acceptance:** Widgets integrated, HTML5 Tidy clean, and the operator runbook updated with root-recorded UI evidence.
- **Notes:** Actual integrated browser sessions exercised EN↔ES switching, Pause/Resume/Stop, unapproved draft recovery and metadata-only support download. Repaired Standard added a full natural-service Live/hymn/prayer view, preserved draft revision 1 with both approvals false, and an actual long-summary UI result disclosing omitted middle content. No successful reload or human summary-fidelity approval is inferred. QR oracle/decoder checks and all six HTML5 Tidy checks passed; final production caption guards are covered by the frozen 752 suite. The earlier c13f51f source validation remains separate historical evidence. Current 760e948 CPU/MLX/static/CI checks cover the integrated repairs, including the blank-preview guard and bounded monitor reader; all six HTML5 Tidy checks passed. The current runbook links root-recorded operator evidence. Native capture, physical outputs and human approval remain separate pending gates. V6 completed four installed CLI/launcher operator checks (24 HTTP 200 responses) and six file-session terminal validators, with 5,533 required writes and clean process cleanup. These read-only operator checks did not exercise live audio or browser interaction.
- **Next action:** Retain implementation evidence and pursue only the separately listed native capture, physical output and human-quality gates when their required inputs are available.

### `security-b615-pinning` — Remaining unpinned Hugging Face download paths (B615)

- **Priority:** P2 · **Machine:** both · **Certification:** met
- **Depends on:** none
- **Sources:** `docs/evaluation/mac_v2026_14_security.md`, `docs/evaluation/security_feasibility_20260910/README.md`, `docs/evaluation/mac_followup_20260910/live-hf-pinning.md`, `docs/evaluation/mac_followup_20260910/live-hf-source-inventory.json`, `docs/evaluation/mac_followup_20260910/final-c13f51f/model-source-continuity.md`, `docs/evaluation/overnight_20260911/L5-b615-pinning/README.md`, `docs/security_offline_model_paths.md`, [PR #202](https://github.com/wrbell/stark-translate/pull/202)
- **Acceptance:** Optional/fallback HF paths pin revisions or are documented as operator-only, starting with live-path fallbacks (Marian HF, Piper missing-voice).
- **Notes:** Mac MLX primary/fallback Whisper, Parakeet, Gemma/draft, workers, operator summary and optional live SpeechBrain/Pyannote paths now resolve local overrides or registered immutable snapshots. Selected HF setup entries require full commits before any cache mutation. Optional Pyannote segmentation access remains HTTP 403. The complete source inventory distinguishes 105 offline residual calls, 13 optional alternative live calls and one unverified legacy Piper API; no global B615 clearance or native diarization certification is claimed. The additive c13f51f continuity review matches all 173 original call sites; 207/211 inventoried source files are byte-identical and the four changed files preserve loader behavior. The original inventory remains unchanged. Selected source and actual Gemma checks passed without clearing the broader residuals. 2026-09-11 (PR #202, main 2cf0f7a): the 13 inventoried optional-live call sites and the legacy Piper named loader now resolve through engines/model_paths.py and raise UnpinnedModelError instead of fetching an unpinned remote; NeMo requires a local .nemo; the 105 training/export/evaluation sites are documented as operator-only in docs/security_offline_model_paths.md; 38 mocked regression tests. No new lock entries, no global B615 clearance, gated Pyannote segmentation unchanged.
- **Next action:** Keep the pinned helpers as the only live acquisition path; when an offline training/export path is promoted to live, follow the pinning procedure in docs/security_offline_model_paths.md. CI still skips Bandit B615; the regression tests are the guard.

### `issue-176-multiprocess` — --multiprocess workers use shared Gemma 4 prompts and stop rules (#176)

- **Priority:** P3 · **Machine:** mac · **Certification:** met
- **Depends on:** none
- **Sources:** [#176](https://github.com/wrbell/stark-translate/issues/176), `workers.py`, `engines/translation_prompts.py`, `tests/test_worker_translation_contract.py`, `docs/issue_closure_audit.md`, `docs/evaluation/overnight_closeout_20260910/README.md`
- **Issue acceptance (verbatim intent):** Route workers.py through engines/translation_prompts build_chat_messages + ensure_stop_tokens (skipping the prompt cache for gemma4), or deprecate --multiprocess.
- **Acceptance:** workers.translation_worker_main builds engines through MLXGemmaEngine with the parent-selected model_family, so Gemma 4 never receives TranslateGemma prompts and stop handling is shared; a live --multiprocess run is not part of the acceptance.
- **Evidence:** Integrated workers.translation_worker_main delegates to MLXGemmaEngine with the parent-selected model family, direction and adapters; Gemma 4 skips the incompatible TranslateGemma prompt cache.
- **Evidence:** Real pipe-loop contract tests cover both model families, EN/ES directions, the six-value A/B response and cleanup with mocked inference; included in the frozen 752ab9a CPU suite.
- **Notes:** #176 closed COMPLETED at 2026-09-10T11:57:50Z after source merge: original shared-engine option (a) is implemented and contract-tested. Multiprocess remains optional with no new performance endorsement.
- **Next action:** Maintain shared prompt/stop contracts; no new multiprocess performance promotion.

## Summary counts

| Status | Count |
|--------|------:|
| In Progress | 5 |
| Pending Input Or Hardware | 15 |
| Experimental | 1 |
| Deferred | 18 |
| Implemented | 7 |
| Validated | 15 |
