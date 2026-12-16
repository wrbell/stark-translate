# Gemini 4 Hydrogen (High) critique of DESIGN.md (first draft), 2026-12-16

Raw response from `agy -p ... --model "Gemini 4 Hydrogen (High)"`, duration 81 s. Kept as evidence for the revisions section of DESIGN.md.

1. **Broken Statistical Gate Logic: Unmargined Non-Inferiority, Backwards Holm Correction, and Zero-Gain Drift**
   - **Problem:** Every quality rule in the "Automatic default gate" only checks that a candidate fails to be *significantly worse* than the control ("does not lie wholly below zero", "not a significant loss", `codex` "does not reverse"). Meanwhile, Holm correction is applied across guardrail metrics, MQM is gated on an unweighted raw integer count (`major + critical count is not above the control`), and there is no requirement that the candidate actually improves anything.
   - **Why it matters:** Failing to reject the null hypothesis is not proof of equivalence. Applying Holm adjustment across guardrails widens their confidence intervals, *reducing* your power to catch regressions—the exact opposite of safe gating. Underpowered slices (such as the ~60-item `ambiguity` set or ~80-item term classes where McNemar only uses discordant pairs, or 200-segment pairwise where ties are discarded) will pass severe regressions as "not significant." Over successive releases, defaults can drift downward via small, non-significant quality losses with zero offsetting gains. Conversely, comparing raw MQM error counts without variance or severity weighting causes noisy single-item flips (e.g., 13 vs 12 out of 300) to block valid models while ignoring minor-error explosions.
   - **Concrete fix:**
     - Replace "not significantly worse" with **one-sided non-inferiority tests** ($\alpha = 0.05$, **unadjusted** across guardrails via intersection–union logic so every guardrail must pass independently) against explicit pre-registered margins $\Delta$ (e.g., $\Delta = -0.3$ XCOMET/COMET points, $+0.15$ MetricX-24 points, $-1.0\%$ term accuracy).
     - Require **strict superiority** on at least one primary dimension (quality, latency, or memory) when no other dimension degrades past $\Delta$.
     - Replace raw MQM `major + critical` counts with a **severity-weighted MQM score per 100 source words** (e.g., minor = 1, major = 5, critical = 25) evaluated via paired cluster bootstrap against a non-inferiority margin, plus a hard ceiling on critical errors.
     - Define the `codex` cross-check quantitatively (e.g., run on the full 200-item pairwise sample or a fixed stratified subset of $n \ge 100$, and fail if `codex` shows a significant loss at $p < 0.05$ or diverges from the Gemini win-rate delta by $> \tau$).

2. **Model-Family Circularity and Reference Convergence (Gemini References + Gemini Judges + Gemma Candidate)**
   - **Problem:** `mt_sermon_en_es` builds references by having `hydrogen` and `neon` translate and post-edit each other—dropping or adjudicating meaning disagreements—and then uses `hydrogen` and `neon` as the primary pairwise and MQM judges for Gemma 4 candidates.
   - **Why it matters:** Cross-post-editing between two Gemini models converges all references onto a shared "Gemini style," while dropping disagreements systematically purges the hardest idiomatic, theological, and ambiguous segments from the benchmark. Judging Gemma 4 (same Google model lineage/training priors) against Gemini-converged references with Gemini judges creates a strong inbreeding loop that rewards Google-family phrasing over fidelity. Measuring this on an unspecified "small-sample" `codex` check does not fix biased reference distributions or biased MQM/pairwise scores.
   - **Concrete fix:**
     - Build multi-reference `mt_sermon_en_es` translations using **genuinely distinct model families** (e.g., `codex` and an independent open-weights/non-Google model alongside `hydrogen`/`neon`), preserving distinct valid stylistic variants (literal vs. dynamic/pastoral) rather than editing them into one voice.
     - **Never drop** meaning-disagreement segments; isolate them via automated multi-family context-aware adjudication and retain them in a dedicated `disputed/ambiguous` stratum.
     - Promote `codex` (or another non-Google judge family) to a **co-equal judge** on the full pairwise (200+ segments) and MQM sets, and run judge scoring **without showing the synthetic references** (source + candidate outputs only, or separately from reference-based metrics) so judges do not simply reward similarity to Gemini references.

3. **Unclustered MT/Judge Inference and Mismatched Power Calculation**
   - **Problem:** Rule 4 applies sermon-level cluster bootstrap **only to STT**, treating MT segments, terminology items, and judge segments as independent and identically distributed (IID). Additionally, the power estimate ("segment-delta SD of 5–8 points, n ≈ 300–600 finds a 1-point MetricX/COMET change") conflates MetricX-24's $[0, 25]$ error scale with $[0, 100]$-scaled COMET metrics and ignores intra-sermon correlation.
   - **Why it matters:** Segments from the same sermon share the speaker's vocabulary, accent, cadence, recurring idioms, and ASR error patterns. Ignoring sermon clustering underestimates standard errors (often by 1.5×–3×), yielding artificially narrow CIs and false-positive "wins." If `test` only draws from ~16 sermons (matching `stt_en`), the effective degrees of freedom are ~15, not 600. Moreover, a 1-point change on MetricX-24 ($[0,25]$) is ~4× larger than 1 point on $[0,100]$ COMET, invalidating the sample-size target.
   - **Concrete fix:**
     - Apply **sermon-clustered bootstrap** (resampling sermons as clusters, or block-bootstrap for contiguous discourse) to **all** sermon-derived evaluations: MT metrics, terminology McNemar/Wilson intervals (via cluster-robust sandwich SEs or sermon-level bootstrap), and LLM judges.
     - Ensure `test` spans **at least 30–40 distinct sermons across $\ge 10$ speakers/churches** to support stable cluster resampling.
     - Recompute `min_detectable_effect` from pilot deltas using **clustered variance** and **native metric scales** separately for MetricX-24 ($[0,25]$), XCOMET-XL ($[0,1]$), and CometKiwi ($[0,1]$).

4. **Test-Set Overfitting via Repeated `screen` Runs and Missing `dev` Set Specification**
   - **Problem:** Rule 3 states "Never tune a prompt or a threshold on `test`; use `dev`," yet the **Data sets** table specifies *only* `test` sets (zero `dev` sets are sized, stratified, or hashed), and both the **Re-baseline** and every candidate's `screen` tier evaluate the full `test` suite throughout the push plan.
   - **Why it matters:** Screening dozens of checkpoints, quantization sweeps (`IQ4_XS`, `imatrix`, `v2-cpo`), prompt edits, and threshold adjustments on frozen `test` induces adaptive overfitting (winner's curse). Combined with a non-inferiority gate, repeatedly testing candidates on the same frozen segments guarantees eventually passing a weaker model on random variance.
   - **Concrete fix:**
     - Explicitly construct and freeze a **sermon-disjoint `dev` suite** (mirroring every `test` set and stratum at ~40–50% of `test` size) in `evals/registry/sets.json`.
     - Restrict `screen` runs, prompt/decoding iteration, and re-ranking explorations to `dev`, reserving `test` strictly for a one-time initial re-baseline and the final `release` gate (with an append-only ledger tracking every evaluation run against `test`).

5. **Circular and Unverified STT Ground Truth (`stt_es` Silver Consensus and `stt_en` Deepgram Gold)**
   - **Problem:** `stt_en` treats **Deepgram Nova-3** as its "gold" transcript and uses `neon` to audit *only* "high-error clips" to estimate oracle error. `stt_es` builds a "silver" consensus for Spanish church audio using **Nemotron 3.5 and Whisper** (plus `hydrogen` and `neon`)—the exact model families under evaluation—and mixes FLEURS-es and Common Voice into the same benchmark.
   - **Why it matters:**
     - Deepgram Nova-3 systematically misrecognizes rare Biblical names, theological terms, overlapping prayer/congregation speech, and reverberant church audio. Auditing only high-error clips ignores **correlated failures** where both Deepgram and Whisper/Nemotron make the exact same error (producing 0% reported WER on wrong transcriptions). Furthermore, if `neon` does not inspect raw audio during audits, it cannot verify what was actually spoken.
     - Generating `stt_es` silver references with Nemotron 3.5 and Whisper directly rewards Nemotron/Whisper candidates for reproducing stock model errors. Meanwhile, pooling clean, read-speech public benchmarks (FLEURS, Common Voice—likely in pretraining data) with noisy church audio masks domain-specific regressions.
   - **Concrete fix:**
     - Exclude all candidate model families (Whisper, Nemotron) from `stt_es` reference creation; generate references from **independent non-target ASR engines plus multimodal audio-capable LLMs** across multiple families, with multi-model disagreement adjudication on raw audio.
     - Audit a **stratified random sample across all error buckets** (including zero-WER and term-bearing clips, using audio-input multimodal judges) to quantify correlated oracle error on `stt_en` and `stt_es`.
     - Report FLEURS/Common Voice strictly as a separate `public_sanity` slice, never pooled with live `service_audio`.

6. **Broken Cascade Evaluation: Static W16 Transcripts and Gold-Aligned Segmentation**
   - **Problem:** `mt_sermon_en_es` evaluates MT only on pre-segmented gold utterances and static `"W16 ASR output for each segment"`. There is no Spanish ASR input for `mt_sermon_es_en`, and no end-to-end audio $\rightarrow$ STT $\rightarrow$ MT execution path when STT models, VAD, or chunking change.
   - **Why it matters:** In live sermon captioning, STT drives sentence segmentation and punctuation. Premature VAD splits, missing periods/question marks, or 80-word run-on utterances break MT far worse than isolated word substitutions. Evaluating MT against static, gold-segmented W16 outputs completely blinds you to how swapping Whisper for Nemotron (or changing streaming chunk sizes) alters segmentation and degrades downstream Gemma 4 translations.
   - **Concrete fix:**
     - Add an **end-to-end audio-to-translation cascade evaluation** (both `EN->ES` and `ES->EN`) on unsegmented sermon recordings, piping the actual candidate STT + VAD/endpointing + punctuator output directly into the candidate MT model.
     - Re-align end-to-end MT hypotheses to the gold sermon references via edit-distance/timestamp alignment (e.g., `mwerSegmenter` or IWSLT-style re-segmentation) before running MetricX/XCOMET/Judges/Terminology, so segmentation and boundary errors are accurately penalized.

7. **Segment-Level Tunnel Vision: Missing Discourse Context, Reading-Speed Limits, and 4-Bit Failure Monitors**
   - **Problem:** MT automatic metrics (`MetricX-24`, `XCOMET-XL`, `CometKiwi-23`) and judges (`judge_mqm.py`, `judge_pairwise.py`) operate at the isolated segment level without discourse context, caption readability constraints (characters per second / length ratios), or dedicated catastrophic-failure checks for quantized 4-bit LLMs.
   - **Why it matters:**
     - Sermons depend heavily on cross-sentence anaphora (*he/it/this grace*), split multi-verse quotes, and rhetorical parallels; judging isolated segments mislabels contextually correct pronouns as errors and misses cross-turn contradictions.
     - LLM judges strongly favor longer, literary phrasing (verbosity bias), which pushes live captions above readable speeds (>17–21 CPS) and causes UI overflow/scroll thrashing.
     - Quantized models (`IQ4_XS`, `imatrix`) fail in sharp low-frequency tails—**token looping, prompt/tag leakage, wrong-language output, abrupt truncation, and clause omission on >40-word segments**—which 200-sample judging and mean COMET scores routinely wash out.
   - **Concrete fix:**
     - Provide a **sliding context window (preceding 3–5 source/target turns)** to LLM judges (and context-aware MT scoring where supported) to evaluate pronoun resolution, tense, and theological continuity.
     - Run deterministic **full-set tail-failure detectors** on every `screen`: n-gram repetition/looping rate, source-copy/untranslated-token rate, length-ratio extremes (omission vs. bloat), CPS readability violations, and non-target script/markup leakage.
     - Embed explicit live-caption conciseness and plain-text rules into pairwise and MQM judge rubrics to counter verbosity bias.

8. **`mt_sermon_es_en` Is Dominated by Back-Translated "Translationese" Without Cascade Inputs**
   - **Problem:** `mt_sermon_es_en` (~400 segments) sources its Spanish inputs from **back-translation of held-out EN segments** ("plus real Spanish speech text where it exists"), merely attaches a `translationese` flag with no specified usage, and omits Spanish ASR-noisy cascade inputs.
   - **Why it matters:** Scoring `ES->EN` on back-translated English sermons creates a synthetic inversion loop: models matching the back-translator's literal phrasing score artificially high, while authentic Spanish sermon features—Latin American vs. Peninsular register, *ustedes/vos* morphology, spontaneous disfluencies, evangelical terminology, and Spanish–English code-switching—are unrepresented. Pooling unknown shares of synthetic and real speech skews CIs, and omitting `stt_es` ASR outputs leaves `ES->EN` cascade quality untested.
   - **Concrete fix:**
     - Build `mt_sermon_es_en` primarily from **authentic Spanish sermon recordings and transcripts** (paired with multi-family `EN` references and real `stt_es` outputs for cascade scoring).
     - Quarantine any remaining back-translated segments in a separate diagnostic slice, never pooled with real Spanish speech in gate CIs.

9. **Memorization and Leakage Blind Spots in `mt_scripture`, `decontam.py`, and Pretrained Corpora**
   - **Problem:** `mt_scripture` holds out Bible verses "by chapter (`verse_split.json`)", `decontam.py` only enforces sermon-disjoint splits without defining fuzzy/speaker-level checks, and `stt_es` relies on public FLEURS/Common Voice data.
   - **Why it matters:** Every LLM under evaluation (`Gemma 4`, `hydrogen`, `neon`, `codex`) has memorized standard Bible editions (KJV, NIV, ESV, RVR60, NVI) verbatim during pretraining; chapter-level holdouts test **Bible memorization**, not live sermon translation when speakers paraphrase, truncate, or blend verses mid-sentence. Likewise, a pastor's recurring liturgy, prayers, and illustrations repeat across different sermons, leaking n-grams across `train`/`dev`/`test` unless checked beyond sermon IDs.
   - **Concrete fix:**
     - Split `mt_scripture` into: (a) **in-sermon scripture quotes/paraphrases** drawn from disjoint sermons (testing fidelity to what the speaker *actually said* rather than hallucinating a memorized canonical verse), and (b) **canonical verse tests** anchored to the explicitly cited Bible version.
     - Upgrade `evals/decontam.py` with **speaker/church-disjoint split constraints** where possible plus automated **fuzzy n-gram (e.g., 8-gram) and embedding-similarity checks** across `train`/`dev`/`test`.

10. **Toy-Sized `stream` Benchmark and Unmeasured Hardware Contention**
    - **Problem:** The `stream` evaluation uses **2 frozen replay clips per language** to report `p50/p95/p99` final latency, `partial stability`, `flicker/s`, and `StreamLAAL`, while hardware targets require concurrent STT + MT execution on 8–16 GB GPUs.
    - **Why it matters:** Two clips cannot support `p95`/`p99` estimates (`p99` collapses to a single outlier utterance), give zero variance estimates across speaking rates, pauses, overlapping music/singing, or long utterances, and fail to exercise **VRAM contention, KV-cache accumulation, CPU/GPU scheduling stalls, or thermal throttling** when Whisper/Nemotron, Gemma 4, and caption rendering run concurrently over a 30–60 minute service on an 8 GB GPU. In addition, `partial stability` and `flicker/s` have no defined unit (character vs. word vs. rendered line reflow).
    - **Concrete fix:**
      - Expand `stream` to **$\ge 10$–$15$ diverse audio clips/segments per language** ($\ge 60$–$90$ minutes total per language covering fast/slow cadence, pauses, singing/music, and >40-word turns).
      - Formally define flicker at the **rendered caption level** (word-level edit distance and line-reflow rate per second on visible UI lines) alongside quality-paired `StreamLAAL` / `LAAL`.
      - Benchmark streaming inside an **end-to-end concurrent soak test** (STT + MT + display active simultaneously on the target 8–16 GB GPU) over a continuous $\ge 30$-minute stream, tracking peak VRAM, OOM/fallback events, and `p95`/`p99` latency drift over time.

11. **Uncalibrated LLM Judges and Single-Model Display Scoring**
    - **Problem:** There is no calibration or synthetic validation suite for `hydrogen`, `neon`, `codex`, or `judge_display.py`, no rule for handling pairwise position-swap disagreements (`A>B` in order 1, `B>A` in order 2), and display evaluation relies solely on `hydrogen` inspecting Playwright screenshots/recordings.
    - **Why it matters:** Without human spot-checks, an uncalibrated LLM judge can systematically miss critical church-caption failures (dropped negations, wrong scripture numbers, subject/object inversions), flip scores under position bias, or fail silently when models become close in quality. Dropping vs. collapsing order-disagreements into ties alters sign-test sample sizes and p-values. And evaluating UI display via one model (`hydrogen`) from static/recorded media misses audio-to-caption synchronization lag, burst reading-speed spikes, and layout thrashing.
    - **Concrete fix:**
      - Build a **synthetic perturbation calibration set** (~200–300 controlled corruptions: flipped negations, swapped entities, altered verse numerals, wrong doctrinal terms, truncated clauses, verbosity bloat) and gate judge prompts/models on minimum **error-detection recall, severity monotonicity, and inter-judge $\kappa$/correlation**.
      - Specify deterministic pairwise tie handling: **collapse position-swap disagreements to ties** and log position-consistency rate as a mandatory judge health check.
      - Pair `judge_display.py` with **deterministic DOM/timing telemetry** (actual rendered CPS, line-reflow count, dwell time, A/V sync offset) and validate with cross-family judge checks on synthetic UI failure recordings.

12. **Fragile Terminology Matching (`es_core_news_md`) and Punctuation-Blind STT Metrics**
    - **Problem:** `terms` depends on **spaCy `es_core_news_md` lemma matching** (with no EN checking specified for `ES->EN`), underpowers `ambiguity` at ~60 items, and leaves `document consistency` undefined. Meanwhile, `stt_en`/`stt_es` rely on Whisper normalizers and raw cased WER without formatting or punctuation metrics.
    - **Why it matters:**
      - `es_core_news_md` frequently mis-lemmatizes Biblical proper names, rare theological morphology, and multi-word idioms (*born again*, *Holy Spirit*, *grace* vs. *elegance*), and bag-of-lemmas matching fails when an accepted lemma appears alongside a forbidden term or wrong syntactic sense. With ~60 items, `ambiguity` cannot detect meaningful regressions via McNemar.
      - Whisper text normalizers strip punctuation, casing (*God* vs. *god*, *Lord* vs. *lord*), and scripture formats (*John 3:16* vs. *john three sixteen*), hiding STT formatting defects that directly break downstream MT and user comprehension.
    - **Concrete fix:**
      - Upgrade `terms` to **bidirectional (`EN->ES` and `ES->EN`) phrase-aware morphological matching + targeted contextual LLM-judge verification** on flagged spans and forbidden-variant co-occurrences, and expand `ambiguity` to **$\ge 200$–$250$ items**.
      - Define `document consistency` explicitly (e.g., per-sermon dominant-translation adherence rate across repeated occurrences of a key term).
      - Add **punctuation/sentence-boundary F1, scripture-citation exact match, and cased proper-noun/title recall** to both `stt_en` and `stt_es`.

