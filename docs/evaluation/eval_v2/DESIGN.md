# Eval v2 — design (2026-12-16)

Eval v2 replaces the evaluation that judged every model decision through 2026-12.
It is the first step of the [push plan](../push_20261216/PLAN.md). Each later
model screen, fine-tune and default change uses it.

## Why the old evaluation is not sufficient

| Problem | Evidence |
| --- | --- |
| The translation gate is an 8-sentence substring canary. One flip moves the score 12.5 points, and a correct synonym fails. | `training/benchmark_gemma4.py` `CANARY_SENTENCES`; v2026.10/11 decisions on 1–3 words |
| The sermon references are DeepL output and are in the training data (210 of 480 strings, all 32 bench sermons) | eval audit 2026-12-16; `bible_data/synthetic/deepl_sermon_benchmark_500.jsonl` |
| The verse holdout is a random draw from the train pool, single reference, formal register | `bible_data/eval_registry.json` |
| STT gate: 41 short EN clips, 5 with Tier-1 terms; no Spanish STT set | `tools/stt_bench_manifest.json` |
| No confidence interval or significance test anywhere | `tools/score_comet22.py`, both engine benches |
| MT is scored on clean text only, never on ASR output | no cascade tool |
| The only preview metric is coverage; flicker is not measured | `tools/tail_screen_report.py` |

## Split facts (E1, 2026-12-16)

- Only 4 sermons are clean for STT `test`. Whisper W12–W17 trained on nearly every other sermon, including all 14 `dev` sermons, so `dev` STT scores are clean only after a retrain that excludes them.
- About 300 transcribed sermons are in no MT corpus. MT gets its own larger split.
- All 500 rows of the old verse holdout share a chapter with the train pool; `verse_split.json` holds out whole chapters.

## Rules

1. **No human evaluation.** LLM judges do every step a person did before:
   Gemini **hydrogen** and **neon** through `agy` (`evals/llm.py`). `codex` is
   a small-sample cross-check for Google-family bias.
2. **Sermon-disjoint splits.** A sermon is in exactly one of `train`, `dev`,
   `test` (`evals/registry/sermon_splits.json`). Test is frozen. Training
   builders call `evals.decontam.assert_no_eval_leak`.
3. **Frozen and hashed.** Each set is a JSONL under `$STARK_EVAL_DATA` with a
   sha256 in `evals/registry/sets.json`. Never tune a prompt or a threshold on
   `test`; use `dev`.
4. **Paired statistics.** Every comparison is paired against a control on the
   same segments: bootstrap (cluster by sermon for STT), Holm across metrics,
   effect size and 95 % CI in every report.
5. **Two metric families must agree.** No candidate wins on one metric alone.
6. **Quality with latency.** Each report places the system on a
   quality–latency–memory frontier for its hardware tier.

## Data sets

| Set | Size (initial) | Source | References | Strata |
| --- | --- | --- | --- | --- |
| `mt_sermon_en_es` | ~700 segments, ≥ 25 sermons from a task-specific MT split: sermons with a Deepgram transcript that are in no MT, preference or verse corpus (STT training on their audio does not matter here) | Deepgram gold transcript, with the previous segment as context | exactly k = 2 references for neural metrics: one Gemini (hydrogen draft post-edited by neon) and one **non-Google** (codex); meaning disagreements adjudicated or dropped | scripture quote, name, idiom/assembly term, long (> 40 words), ASR-noisy, plain |
| `mt_sermon_es_en` | ~400 | Spanish source from back-translation of held-out EN segments (flag `translationese`) plus real Spanish speech text where it exists | original English | same |
| `mt_scripture` | 500 | verses held out by chapter (`evals/registry/verse_split.json`) | Bible translations | book genre |
| `terms` | ~400 sentences + ~60 ambiguity items | real test-sermon sentences that contain `tier2_master` terms | accepted and forbidden variants per term, lemma match (spaCy `es_core_news_md`) | term class: name, sacrament, doctrine, book, ambiguity |
| `stt_en` | 2,706 chunks from the 4 clean fresh sermons + long-form; plus sermons published after 2026-03-29, downloaded new | fresh eval sermons (no training file holds them; E1 found only 4, not 16); new sermons get **silver** references from hydrogen and neon transcribing the audio (`agy` reads audio: a 30 s clip took 7 s), with disagreements adjudicated | Deepgram Nova-3; neon audits the high-error clips to estimate the oracle error | per sermon |
| `stt_es` | FLEURS-es + Common Voice es test slices + Spanish service audio | public sets; service audio gets a "silver" 3-system consensus (Nemotron 3.5, Whisper, hydrogen) with neon adjudication | as stated | source |
| `stream` | ≥ 10 clips per language + one 45–60 min endurance replay | existing replay clips and test sermons | event logs | speaker rate, pauses, music |

The sizes come from a power estimate: with a segment-delta SD of 5–8 points, n ≈
300–600 finds a 1-point MetricX/COMET change at 80 % power. A pilot run measures
the real SD, and `evals/stats.min_detectable_effect` resizes the sets.

## Metrics

| Family | Metric | Use |
| --- | --- | --- |
| MT, reference-based | MetricX-24 Hybrid (XL bf16 screen, Large smoke), XCOMET-XL | primary pair; both must agree |
| MT, reference-free | CometKiwi-23-XL, MetricX-24 QE mode | cascade (ASR source), QE; never also used to select training data |
| MT, surface | chrF++, BLEU | sanity |
| MT, legacy | COMET-22 | continuity with older numbers only |
| Terminology | term accuracy k/n (Wilson CI), McNemar paired, document consistency | replaces the canaries as a gate |
| Judges | hydrogen + neon MQM spans; hydrogen + neon blinded pairwise (both orders) | screen (pairwise, 200 segments) and release (MQM, ~300 segments) |
| STT | normalized WER (Whisper normalizers), raw cased WER, term and name recall | per sermon, cluster bootstrap |
| Streaming | time to first partial, final latency p50/p95/p99, partial stability, flicker/s, StreamLAAL | latency side of the frontier |
| Display | hydrogen rubric on Playwright screenshots/recordings + flicker numbers | display defaults |

The old canaries stay in `smoke` only, as a fast regression alarm.

## Revisions after the hydrogen and neon critique (2026-12-16)

Both judges reviewed the first draft independently. Their main findings and
the fixes:

1. **Gate logic.** "Not significantly worse" is not proof of equivalence, and
   Holm across guardrails hides regressions. Fix: the margins and promotion
   claim above.
2. **Model-family circularity** (Gemini references, Gemini judges, Gemma
   candidate). Fix: one non-Google reference per segment, the codex bias
   guard, and the judge calibration below.
3. **Unclustered inference.** Segments from one sermon are correlated. Fix:
   cluster the bootstrap by sermon for every metric. The pilot measures the
   ICC and the effective n. Set sizes scale by sermon count (target ≥ 25), not
   by segment count.
4. **Test overfitting.** Fix: `screen` runs on `dev`. `test` runs only at
   `release`, and each run is logged in `evals/registry/test_ledger.jsonl`. A
   sealed 20 % of `test` is kept for milestone audits.
5. **Cascade.** Static W16 transcripts do not test a new STT. Fix: the
   end-to-end cascade feeds the audio through the candidate's own STT. The
   hypothesis stream is aligned to the gold references with mwerSegmenter
   (IWSLT protocol). Clean-source MT always uses the gold transcript.
6. **Segment tunnel vision.** Fix: judges see the previous segment. Add a
   caption reading-speed metric (characters per second on screen) and the
   4-bit failure monitors.
7. **ES→EN translationese.** Fix: back-translated segments are a diagnostic
   slice only and never gate. Real Spanish sermon text is TBD (source to find).
8. **Reference protocol.** Fix: fixed k = 2, aggregation is the mean of the
   per-reference scores (tested). The metric code logs the truncation rate
   above the 512-subword budget.
9. **Judge calibration (replaces human calibration).** A perturbation suite
   injects known errors into correct translations: term swap, negation flip,
   omission, wrong name, register change. Each judge must flag ≥ 90 % of the
   critical perturbations and ≤ 10 % of the unperturbed controls, or it is not
   used as a gate.
10. **Leakage.** Fix: `decontam` adds 10-gram and near-duplicate checks across
    train/dev/test on source and target, and reports speaker overlap.
11. **Terms.** Fix: when the lemma matcher is unsure (no accepted and no
    forbidden variant found), hydrogen checks sense, agreement and negation.
    The ambiguity set grows to ≥ 200 items per direction.
12. **Streaming coverage.** Fix: the `stream` set above, with the full
    pipeline running concurrently on the target hardware.

## Tiers

| Tier | When | Content | Budget |
| --- | --- | --- | --- |
| smoke | eval-code commits, quick checks | 80 MT segments (MetricX-L), 150 term items, 8 STT clips, latency p50 | ≤ 5 min |
| screen | each candidate (on `dev`) | all sets, MetricX-XL + XCOMET-XL, terms, `stt_en`/`stt_es`, cascade, bootstrap, judge pairwise on 200 segments | 20–40 min GPU |
| release | before a default change (on `test`, ledgered) | screen + judge MQM on ~300 segments + ~300 STT segment audits | hours |

## Automatic default gate

The gate separates **guardrails** (the candidate must not be worse) from a
**promotion claim** (the candidate must be better at something).

Guardrails are one-sided non-inferiority tests at α = 0.05. They have no Holm
correction, because Holm widens the interval and hides regressions. The
bootstrap clusters by sermon.

| Guardrail | Margin (candidate − control) |
| --- | --- |
| MetricX-24 (lower is better) | 95 % upper bound of Δ ≤ +0.3 |
| XCOMET-XL | 95 % lower bound of Δ ≥ −0.01 |
| Term accuracy, each class and the ambiguity set | lower bound ≥ −2 pp |
| Judge MQM, severity-weighted (minor 1, major 5, critical 10, per 100 words) | upper bound of Δ ≤ +0.5 |
| Judge pairwise (hydrogen and neon separately) | lower bound of the win rate ≥ 0.45 (ties split) |
| 4-bit failure monitors: empty, truncated, repeated n-grams, wrong language | not above the control rate + 0.5 pp |
| Latency p95 and peak memory | inside the hardware-tier budget |

**Promotion claim:** at least one of these holds, with Holm across the claimed
metrics:
- a significant gain on MetricX or XCOMET;
- a significant gain on term accuracy;
- a judge pairwise win rate > 0.5;
- a latency or memory gain of ≥ 15 % with all guardrails held.

**Bias guard:** codex (OpenAI) judges a 20 % sample. If it reverses the
pairwise verdict with a 95 % CI, the gate fails.

The run writes `report.json` with the verdict. The orchestrator changes the
default and merges.

## Lanes

| Lane | Output |
| --- | --- |
| E1 | `evals/splits.py`, `evals/decontam.py`, registries, contamination report |
| E2 | `evals/build_mt_sets.py`, `mt_sermon_*`, `mt_scripture` |
| E3 | `evals/terms.py`, `terms` set |
| E4 | `evals/build_stt_sets.py`, `stt_en`, `stt_es` |
| E5 | `evals/stats.py`, `evals/metrics_*.py`, `evals/run.py` |
| E6 | `evals/judge_mqm.py`, `evals/judge_pairwise.py`, `evals/judge_calibration.py` |
| E7 | `evals/judge_display.py` |
| L0b | `evals/llm.py` (judge client) |

## Re-baseline

When the screen tier runs, it scores every existing artifact (12 GGUFs in `models/`,
W16 CT2, stock turbo, Marian). Earlier IQ4_XS, imatrix and v2-cpo decisions
rested on 1–3 canary words. The corrected ranking is appended to the
[registry](../../latency_next_experiments.md). This scores existing artifacts.
It does not re-run a closed arm.

## Known limits

- LLM references and judges can prefer Google-style output. The codex
  cross-check measures this; it does not remove it.
- `mt_sermon_es_en` source is partly translationese.
- `stt_es` service audio has silver references only.
- The Deepgram references for `stt_en` have their own error; the neon audit
  estimates it.

## Addendum 2026-12-17: STT WER guardrail

DESIGN gave no margin for word error rate (WER). The automatic gate now uses a
guardrail on normalized WER: the one-sided 95 % upper bound of the delta
(candidate − control, absolute) must be ≤ +0.5 pp, with no Holm. This is about
10 % relative to the W16 control's 5.19 %. A significant one-sided WER reduction
is a promotion claim. Raw WER stays report-only. The orchestrator decided this;
no screen produced it.

## Addendum 2026-12-17 (night): term rows per direction

The term report also has a row for each class in each direction (`en-es:<class>`
and `es-en:<class>`). These rows came after the original design (#277). They
exist because SFT v3 trains en-es only and one Gemma model serves both
directions. Each direction row holds about half of the class items (33 to 376
on the dev term suite), which is too few to show non-inferiority at −2 pp.
A direction row therefore fails only on a significant loss: the one-sided 95 %
upper bound of the delta (candidate − control) is below 0. Direction rows never
make a promotion claim. The pooled class rows and the ambiguity set keep the
−2 pp margin from the guardrail table.

This rule was set before any dev_v2 term gate ran. The trigger was the Gemini
Carbon review 20261217_2057, which noted that two arms failed a direction row
(`es-en:office`, n = 57) on unjudged outputs with a positive delta.

Open: the pooled `place` class (66 items) and `office` class (115 items) may
also be too small for the −2 pp margin. They keep the margin until a dated
addendum changes it.

## Addendum 2026-12-18 (morning): overlong monitor and glossary block order

- A fifth 4-bit failure monitor, "overlong", flags an output longer than twice
  its source plus 40 characters. It has the same guardrail as the other monitors
  (not above the control rate + 0.5 pp).
- Reason: in the first glossary screen (dev_v2, job 57) the glossary block sat
  between the instruction and the source text. E4B translated the block into its
  output on 14 of 866 sermon rows (E4B QAT: 1 of 866). The four monitors did not
  flag these rows. "Overlong" flags all 15, and 0 rows of the clean arms.
- The glossary block now comes before the instruction, as in the Riva prompt (0
  echo rows).
- The two E4B glossary arms of that screen are void (harness defect, not a
  rejection). Their folders keep the suffix `.void_prompt_echo`. The re-run uses
  new arm names. The Riva glossary arm stays valid.

## Addendum 2026-12-18 (afternoon): tier budgets

- The gate now checks peak VRAM against the budget of a hardware tier. Use
  `--hw-tier` (default `heavy`, the 16 GB A2000). The report records the tier.
- VRAM budgets come from the ceilings in `stark_translate/profiles.py`
  (mini 8 GB, standard 12 GB, heavy 16 GB). A tier with no ceiling has no
  VRAM budget.
- Latency p95 budgets are not set. No one has agreed numbers. The latency row
  is report-only until Willem sets a budget. It does not fail the gate and it
  does not make the verdict incomplete.
- The "latency or memory gain >= 15 %" claim is unchanged. It can hold only
  when all guardrails hold, because a failed guardrail gives a "fail" verdict.
- Input: `meta.json` of each arm folder. The gate reads
  `sets.<set>.latency_ms_p95` and `sets.<set>.vram_peak_gb`. If the set has no
  VRAM value, it reads the top-level `vram_peak_gb`. A missing VRAM value with a
  configured budget gives "incomplete", not a crash.

## Addendum 2026-12-18 (evening): STT measurements and the efficiency claim

- An STT screen writes `<tag>.summary.json`, not `meta.json`. The gate now reads
  it when `meta.json` is missing. `peak_mem_mb` is `vram.delta_mib` (the
  `latency_b1` block's vram if it has one). `latency_p95_ms` is the batch-1 p95.
  The batch-8 quality-pass p95 is only a fallback.
- The claim "latency or memory gain >= 15 %" now needs a latency check. It
  fails when the system p95 is worse than the control p95 by more than
  max(5 %, 100 ms). This applies only when both latencies are known. The rule
  makes promotion harder. It never fails a guardrail.
- Open point: the VRAM budgets are whole-card ceilings. The measurements are the
  delta of one component (the MT server or the STT model alone). The memory check
  is lax until per-component budgets exist. This is a decision for Willem.

## Addendum 2026-12-18 (late): STT WER is corpus WER

The STT gate now reports corpus WER for `wer` and `raw_wer`. Corpus WER is the
total word errors divided by the total reference words. The point estimates
`system_mean` and `control_mean` use it, also for each stratum. The paired
bootstrap resamples segments (or sermon groups) and recomputes the ratio. The
delta is still control minus system, so an improvement is positive. The margins
did not change.

Before this change, the gate used the mean of the per-clip WER values. A short
clip with many inserted words then dominated the result. STT gate results
written before this addendum used the per-clip mean. They are not comparable
with corpus WER. Do not compare the two.

## Addendum 2026-12-18 (night): promotion claims are Holm-controlled

The gate promotes a candidate when any one promotion claim holds. Before this
change, two of these claims were not corrected for that choice. The WER claim
used a one-sided bound with no Holm. The term claim held if any term class
showed a gain. The family-wise false-promotion rate was therefore above 5 %.

The gate now applies Holm at alpha 0.05 across the claims that can promote
alone:

- WER reduction. Its p-value is the stored two-sided bootstrap p halved, when
  the delta is positive.
- Term gain. The p-value is the smallest Holm-adjusted one-sided p over the
  pooled term classes. Direction rows (`en-es:...`) never count. Holm across
  the classes is inside the claim, so one good class out of eight does not
  promote.
- MetricX and XCOMET together count as one claim. Its p-value is the larger
  Holm p of the pair (two-sided, so it is conservative).

A claim holds only if it held before and its adjusted p is below 0.05. A claim
with no usable p-value does not hold. The change can only make promotion
harder. Guardrails did not change.

Two claims stay outside the family. The latency and memory claim is
deterministic (a 15 % gain on a measured value), so it has no p-value. The
judge win-rate claim has a bootstrap lower bound and no p-value in the report,
so it is unchanged. It still promotes alone. Adding a p-value to the judge
report is open work.

A claim that is present but does not hold still counts in the Holm family
size. For an STT run with the term suite, the WER claim now needs a
one-sided p below 0.025 when the term claim is also scored, unless the term
p is small. Results written before this addendum are not comparable.

## Addendum 2026-12-18 (late): term improvement flags use the one-sided claim rule

The per-class `improvement` flags (`evals.run.stt_term_results`, `evals.terms.compare_systems`) used a Holm
correction over the two-sided p of every class, losses included. So a significant loss in one class took a Holm
rank and made a real gain in another class harder to claim. This disagreed with `gate.term_claim_p`, which uses
the one-sided p of a gain (a loss or tie is p 1). The flags now use the same rule: Holm over `gate.one_sided_p` of
the pooled classes. Direction rows still never claim. In `compare_systems`, `p_holm` of a pooled class now holds
this one-sided Holm p. Guardrails (`regression`), margins and ALPHA do not change. A past verdict can change only
when a class had a significant loss and another class had a gain that was denied by the old rank.

## Addendum 2026-12-18 (night, late): MT term claim p is sermon-clustered

Rule 3 says to cluster the bootstrap by sermon for every metric. The MT term claim did not. `compare_systems`
clustered the guardrail bounds by `doc`, but its `p_value` came from the exact McNemar test on single items.
That p feeds `p_holm`, `improvement` and `gate.term_claim_p`. It is now the two-sided paired bootstrap p,
clustered by `doc` (2000 resamples, seed 0). A class with one cluster has p 1. McNemar stays in each row as
`mcnemar_p`, for the report only. Earlier MT term claims used the unclustered McNemar p. They are not
comparable with claims from this date. Guardrails, margins and ALPHA do not change.

## Addendum 2026-12-19: STT memory input

This addendum states the rule for the STT gate input `peak_mem_mb` as merged.
It adds to the text above. It changes no earlier text.

- #307: the batch-1 pass uses the pre-load baseline. The summary records
  `batch1_valid` and `reserved_before_mib`. The gate reads the batch-1 delta
  only when `batch1_valid` is true.
- #310 and #311: one sampler thread gives the batch-1 window (marks and
  windows). `--system-summary` and `--control-summary` name the summaries that
  the gate reads for each side.
- #316: one `nvidia-smi -lms` child sets the sample cadence. `batch1_valid`
  needs n >= max(10, 0.5 x expected samples). `VRAM_SCHEMA` is 4.
- #322: each mark has its own id. A batch-1 block with `batch1_valid` false
  gives no `peak_mem_mb`, so the verdict is `incomplete`. `release_cached_cuda`
  calls `gc.collect()` before `empty_cache()`.
- #328: the load phase is its own window, `vram.load`, with `max_mib`,
  `delta_mib` and `n_samples`. It uses the same pre-load baseline and ends
  before any cache release. `VRAM_SCHEMA` is 5. When the batch-1 block is valid
  and `vram.load` exists, `peak_mem_mb = max(load delta, batch-1 delta)`. A
  schema-4 summary keeps the batch-1 delta alone. The NeMo adapter option
  `cpu_restore` (default true) restores the weights on the CPU and then moves
  them to the GPU. `cpu_restore=false` restores onto the device as before.

## Correction 2026-12-20: STT term recall counts accepted variants

What was wrong: `evals/metrics_stt.py::clip_term_hits` counted a glossary term
only by its English key (lang "en") or its `default_es` (lang "es"). It ignored
the accepted surface variants in `evals/registry/term_table.json`
(`en_accepted`, `es_accepted`). A hypothesis "first Peter" was a miss for the
reference "1 Peter". A Cohere LoRA screen failed its `term accuracy: book`
guardrail on 39 clips that differ only by "first/1" and "second/2".

What changed: the surfaces of a term are now its key plus `en_accepted`, or
`default_es` plus `es_accepted`. A `*_forbidden` surface never counts.
Occurrences on each side are non-overlapping spans. The longest match wins a
stretch of text, across terms. Terms that share the exact same span each get
credit. Hits are still min(reference count, hypothesis count).

Effect on earlier results: every STT term-class verdict written before this
date used the key-only rule. They are not edited here. They are re-gated with
the new rule in new folders.

## Correction 2026-12-20 (2): STT term variants are orthographic only

PR #351 made STT term recall count every `en_accepted` and `es_accepted` entry of the term table. Those lists are
translation alternatives for MT, not spelling variants. STT does not translate. So "belief" counted as "faith",
and "fellowship" counted as a sacrament term (dev_fresh sacrament n rose from 7 to 16). #351 also let the longest
span win across terms, which changed the denominators of nested terms ("sin" in "original sin").

The rule now:

- Each term is counted on its own. Terms do not compete for text. Hits are min(reference count, hypothesis count).
- The surfaces of a term are its key (en) or `default_es` (es). An accepted variant is added only if it is an
  orthographic variant: after lower-casing, accent folding and mapping ordinals to digits (first, 1st, primera,
  1.ª and so on up to 3, and a "de" after an ordinal dropped), it equals the normalized key. Example: "First
  Samuel" for "1 Samuel", "Primera de Corintios" for "1 Corintios".
- Variants in `*_forbidden` are never surfaces.

The re-gate folder `stt_screen/regate_termfix_20261220` used the #351 rule. It is superseded. The re-gate runs
again into a new folder.

## Addendum 2026-12-20: judge pair and paired latency in the default gate

Two gaps in the automatic default gate are closed. This addendum changes the
rules above where they disagree.

- **Judge pair.** AGENTS.md needs the Gemini hydrogen and neon judges for a
  default change. A judge verdict now gates a default only when its `judges`
  list has `hydrogen` and a neon variant (a name that starts with `neon`), and
  each is calibrated. Terra (codex) may be present as well, so the agy and
  Terra split of the judging load still works. Terra never replaces hydrogen or
  neon. Without the pair the gate is `incomplete` and the reason names the
  missing judge. Code: `evals/run.py` (`judge_pair_gap`, `gate_verdict`).
- **Latency claim.** The claim "a latency or memory gain of 15 % or more" now
  counts a latency gain only when two conditions hold. The tier has a latency
  budget (`budgets.latency_p95_ms`), and the system and the control timed the
  same batch-1 clip sample. The gate reads the sample from `latency_b1`
  (`n`, `seed`) and `set` in the two `summary.json` files. If they differ, or
  a summary does not record them, the gain is listed as report only and cannot
  promote. A memory gain is not changed: `peak_mem_mb` is the VRAM delta of
  the run, not a per-clip statistic. Code: `evals/gate.py`
  (`evaluate`), `evals/run.py` (`latency_from_meta`, `stt_summary_side`).
- **Evidence.** The report
  `/mnt/e/data/stt_screen/regate_termfix2_20261220/default__cohere-bk__dev_fresh_dev/report.md`
  said "Default gate: pass" with only `latency_p95_ms` at 76 %, and the same
  report lists `latency_p95_ms` as report only (no budget set). The system
  summary used n=300 clips and the control n=100
  ([cohere_speed_lora_20261220.md](cohere_speed_lora_20261220.md)). Under the
  new rule its verdict is `no-promotion`. Earlier reports are not rewritten.

### Addendum 2026-12-20 (2): latency pairing needs the same ordered clip list

The gate counted a latency gain when both sides had the same n, seed and set.
But the STT screen applies `--stride` and `--limit` before it draws the batch-1
sample. Two runs with the same n and seed could time different clips. The
latency pass now writes `clip_ids_sha256`, a SHA-256 of the ordered clip ids it
timed. The gate pairs two sides only when this hash is present and equal.
Older summaries have no hash, so they are unpaired. Earlier reports are not rewritten.

### Addendum 2026-12-20 (3): release needs both judge verdicts

DESIGN says the release tier is the screen plus the MQM verdict. The screen includes the pairwise verdict. The gate
did not check this. One verdict of either mode could fill the judge slot, and a verdict made for another system
could too. The release tier now has `judge_modes: ["pairwise", "mqm"]`. Give `--judge-verdict` twice, once for each
mode. A missing mode, a verdict with no `mode`, or a verdict that names a different system or control is
`incomplete`. A `fail` in either verdict fails the gate. Verdicts from `--run-judges` carry `system` and `control`;
a verdict file written by hand may not, and then only the mode is checked (open item). An STT release run is
`incomplete` because no STT judge path exists yet (open item). Earlier reports are not rewritten.

### Addendum 2026-12-20 (4): judge results, not judge names

The gate checked the `judges` name list of a verdict for hydrogen and a neon variant. But the guardrail rows and the
claim come from the per-judge summaries in the verdict report. A verdict could name both judges and hold results for
only one. A judge now counts only when the report has its summary: a pairwise `win_rate` with `lower_1s` or `ci_low`,
or an MQM `delta.upper`, for hydrogen and for a neon variant, in each mode the tier needs. A missing result is
`incomplete` and names the judge and the mode. Only a verdict value `pass` supports promotion; a missing or other
value (not `fail` or `incomplete`) is `incomplete`. Open item: the verdict does not carry hashes of the candidate,
control or set, so the gate still checks only the `system` and `control` file names. Earlier reports are not rewritten.

## Addendum 2026-12-20 (judge verdicts match the tier exactly)

Four gaps in the judge gate are closed. Each one let a verdict pass that did not match the run.

- The gate reads the required verdict modes from `judge_modes`, or else from `judge_mode`. A screen
  needs a pairwise verdict, so an MQM verdict is incomplete. A tier that needs a judge and declares no
  mode is incomplete.
- The judges that have usable results in the report must be the same set as the declared hydrogen and
  neon judges. A verdict that declares `neon-a` but reports `neon-b` is incomplete. Calibration is
  checked on the names that carry results.
- A pairwise summary with only `lower_1s` is valid. The guardrail and the win claim use `lower_1s`
  when present, else `ci_low`.
- A verdict carries `inputs` with `candidate_sha256`, `control_sha256` and `set_sha256`. When the run
  knows these hashes, a verdict without them, or with other values, is incomplete. The release tier
  (`require_input_hashes`) needs them even when the run gives none. Old verdicts without `inputs` stay
  readable, and are incomplete.

## Addendum 2026-12-20 (term and judge evidence must be complete)

Two more gaps are closed. Before this change, a term report or a judge verdict could be too small
and still pass the presence check.

- **Term report.** `terms.run_terms` writes `_meta` inside its `gate` input. It holds the scored
  `subset`, `n_items`, and `expected_classes`. The expected classes are the `cls` values of the whole
  items file (same split filter, full subset), plus `ambiguity_set` when an item is ambiguous. The
  gate marks the term suite `incomplete` when the report has no class row, has no `_meta`, scored a
  subset other than the tier's `term_subset`, scored no items, or lacks an expected class. A smoke
  report at screen or release is therefore incomplete. An old report without `_meta` is incomplete.
  STT term recall comes from the glossary table, so for STT the gate checks only that a class row
  exists. The gate removes `_meta` before it scores the classes.
- **Judge coverage.** `run_judges` records `n_segments` (segments judged) and `n_set` (size of the
  set). The gate needs `judge_n_<mode>`, else `judge_n`, judged segments for each verdict. When the set
  is smaller, the gate needs all of its segments. The run passes the real set size to the gate, so a
  verdict cannot lower the bar with its own `n_set`. A verdict without `n_segments` counts its distinct
  `ids`. A verdict with neither is incomplete.
- `--judge-n` now sets only how many segments the run judges (`judge_n_run`). The gate still needs the
  tier's number. A `--judge-n` below the tier value gives an `incomplete` verdict. A `--tier-config`
  file can still change the tier's own number on purpose.
- `rebaseline --judge-n` now sets only `judge_n_run`, like `evals.run`. Its re-gate needs the screen
  tier's `judge_n`. A re-gate knows no item or hypothesis hashes, and the screen tier does not need them.
  Earlier reports are not rewritten.
- **Term split and items (follow-up).** `_meta` also holds `excluded_splits` and `items_sha256` (sha256
  over the sorted ids of the scored items). The tier names its splits in `term_exclude_splits`
  (`tiers.py`: release `[]`, other tiers `["test"]`). `main` and the gate both read it through
  `term_exclude_splits`, so they cannot drift. A screen report is incomplete at release, and the reverse.
  When the run can read the items file, the gate also compares `items_sha256` with the ids that the
  tier's subset and split filter select. A report without these fields is incomplete.
- **Per-judge count (follow-up).** This rule replaces the single `n_segments` count above. Willem
  decided that the Gemini family (hydrogen, neon) and the terra family share the judge segments, so in
  a split run hydrogen and neon cannot each judge the full sample. `run_judges` records `n_by_judge`
  (segments each judge scored) and, in split mode, `n_assigned_by_judge` (segments assigned to the
  judge's family, from the same `assign_families` and `family_ids` as the split). The gate needs
  `judge_n_<mode>`, else `judge_n`, capped at the set size.
  - Non-split verdict: hydrogen and the declared neon variant each need `n_by_judge` at the tier count.
  - Split verdict: the union of judged segments (`n_segments`) must reach the tier count. Hydrogen and
    the declared neon must each have `n_by_judge` equal to `n_assigned_by_judge`, and above 0.
  - `n_by_judge` comes from the split report when it has the count: the pairwise `judges[family][judge]["n"]`
    and `combined["n"]`, or the MQM `family[family]["n"]`. MQM keeps no per-judge count. If the report has no
    count for a judge, it gets `None` and the verdict is incomplete (see the follow-up below).
  - A verdict without these counts is incomplete. The `ids` fallback is removed.
- **Term evidence bound to the model pair (follow-up).** `_meta` also holds `system_sha256` and
  `control_sha256`, the sha256 of the term output files that `run_terms` scored. `main` takes the
  expected hashes from `--terms-system` and `--terms-control`. With `--term-results` and those paths,
  `main` does not re-score: it compares the saved report with the files. A mismatch, or a report
  without the hashes, is incomplete when the run knows the hashes. The release tier
  (`require_input_hashes`) fails closed: it is incomplete when the run knows no hypothesis hashes, or
  cannot compute the expected items hash (items file missing or unreadable). Other tiers check these
  hashes only when known.
- **No count fallback (follow-up).** In a split run, a judge for which the report has no judged count
  gets `None`, and the gate marks the verdict incomplete (the report has no judged count for that
  judge). The assigned count is no longer used in its place. The MQM report keeps a count per family,
  not per judge. This is sound because each judge of a family must score the whole family set: a judge
  that misses an id raises `MissingIdsError` (`evals/judge_common.py:84`), and `judge_mqm.judge_items`
  builds a result for every item (`evals/judge_mqm.py:144-145`).
- **Lemmatizer, item records, recounted judge counts (follow-up).**
  - `run_terms` records `_meta.lemmatizer`. The gate accepts only `spacy:es_core_news_md`, so a saved
    `--allow-stem` report, or an old report without the field, is incomplete on every path. Before, only
    the direct-scoring path checked spaCy.
  - `items_sha256` now hashes the full scoring records (canonical JSON, sorted by id), not only the ids.
    A changed variant, class or split under the same id gives another hash.
  - The gate no longer trusts the counts a verdict states. It recomputes the judged counts from the
    verdict's report, and the assigned counts from the verdict's `ids` and the overlap in the report.
    The stated `n_by_judge`, `n_assigned_by_judge` and `n_segments` must equal the recount. A split
    verdict is incomplete when its report gives no union (`combined["n"]`, else the report `n` when every
    family has a row). `run_judges` no longer fills `n_segments` with the sample size.
