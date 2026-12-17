# Re-baseline follow-ups (2026-12-17)

State: evidence only. No default changes. This file adds to
[rebaseline_20261216.md](rebaseline_20261216.md). The older files are not edited.

Three tasks: (1) decontamination of the spike arm and the other fine-tuned arms,
(2) the 35 term items that every arm fails, (3) a larger MT dev set.
Code: `evals/term_fixes.py`, `evals/mt_dev_v2.py`, `tests/test_evals_followups.py`.

## 1. Decontamination of the fine-tuned arms

Question: does the spike arm's MetricX gain (+0.39 on sermons) come from training
on dev sermons?

Training data (from each `training_manifest.json`, sha256 checked):

| Arm | Training file | Rows | sha256 (start) |
|---|---|---:|---|
| spike | `hybrid_runs/data/sermon_1800.jsonl` and `verse_1800.jsonl` | 1800 + 1600 | 608004d6, 0cb24fd4 |
| v1 | `bible_data/v1_corpus/mixed.jsonl` | 9233 | 40e40ae2 |
| v1.1 | `bible_data/v1_corpus/mixed_v1.1.jsonl` | 15000 | f151e667 |
| v2-cpo | `preference/v1.1_triples.jsonl` (starts from the v1.1 adapter) | 1384 | 213d9f02 |

### The guard check

`decontam.assert_no_eval_leak`, splits `MT_TRAIN_GUARD_SPLITS + ("dev",)`, `verses=True`,
run on the original 12 `mt_dev` sermons:

| Arm | Result | Hits |
|---|---|---|
| spike | **fails** | sermon file 35 rows, verse file 82 rows |
| v1 | passes | 9 text hits (limit 9): 1 test, 7 mt_test, 1 dev |
| v1.1 | passes | 6 text hits (limit 15) |
| v2-cpo | passes | 0 |

The spike failure does not touch the dev set that was scored. The 35 sermon rows split as follows
(8-word exact match):

- 33 rows match sermon `3ZYOpHcJ7_I`. This is an STT `dev` sermon, but it is **not** in `mt_dev`. The MT split
  excluded it because it is in the MT training corpora. The guard worked.
- 1 row matches an `mt_test` sermon (`d_5Zldtr80U`) and 1 row matches `IcUXduSee48`. `IcUXduSee48` is not in the
  original 12 dev sermons. It became a dev sermon in section 3 (see below).
- The 82 verse rows are Bible verses of the verse `dev` (32) and `test` (50) splits. They match
  `mt_scripture` only through 2 exact hits on `dev` (spike scripture delta is -0.02, so no sign of a gain).

### The direct check on the scored set

Every `src` of `mt_sermon_en_es/dev.jsonl` (269 segments) against each training file, 4-word minimum, exact and near:

| Arm | Hits on the 269 dev segments |
|---|---:|
| spike (both files) | 0 |
| v1 | 0 |
| v1.1 | 0 |
| v2-cpo | 0 |

Against every transcript segment of the 12 `mt_dev` sermons (7 743 segments, 4 words or more): spike 5 exact (all stock
phrases, for example "In that while we were yet sinners."), 0 at 8 words or more, plus 1 near match of Numbers 16:32
in the verse file. v1 5, v1.1 3, v2-cpo 1; none at 8 words or more.
`mt_test` was not used for any score. Its hits are John 3:16 and Romans 6:23 quotes.

**Verdict: no `mt_dev` sermon or segment is in the training data of spike, v1, v1.1 or v2-cpo. The +0.39 is not
inflated by a dev leak.** Open point: the spike data has no sermon id (`source: 12b`), so the proof is by text
match. A paraphrased leak would not show. The DeepL sermon pairs were built before the MT split existed.

## 2. The 35 term items that every arm fails

Source: full term set, 2194 non-test items, 6 arms
(control, E4B imatrix, spike, v1, 12B QAT, Marian). 35 items fail in all six. All 35 are `en-es`
(Marian has only `en-es`). 26 are class `name` (the word James must be Jacobo) and 9 are class `other` (the word Lord).
A count of the original 61 items that fail all five LLM arms shows the same two groups, plus
`es-en` items (Jacobo, Santiago, anciano, iglesia). Those are not in this review.

Method. Two judges from different families saw each item: **hydrogen** (agy, Gemini family) and **terra**
(codex, OpenAI family). Each got the source, the term, the class, the sense label, the accepted and forbidden lists,
and 3 arm outputs (control, spike, 12B QAT). Each gave `item_error` or `model_error`, a reason, and a fix.
The rule used for Spanish: Reina-Valera 1960 (Jacobo for the apostle and for the brother of the Lord in Acts and
Galatians; Santiago for the epistle). The call files are cached under `$STARK_LLM_JUDGE_CACHE`.

| | terra: item_error | terra: model_error |
|---|---:|---:|
| **hydrogen: item_error** | 9 | 0 |
| **hydrogen: model_error** | 20 | 6 |

Agreement: **15 of 35 (43 %)**. The two judges never disagree in the direction "hydrogen item_error, terra model_error".
Terra is the lenient judge. It treats "Santiago is a valid Spanish name for James" as enough. It does not apply the
project rule (RVR 1960 uses Jacobo). Hydrogen cites the verse (for example Galatians 1:19, Acts 15, 1 Corinthians 15:7).
Of the 20 disagreements, 17 are James and 3 are Lord.

Fixed (both judges say item error, 9 items):

| Items | Term | Fix | Reason |
|---|---|---|---|
| a-0911f78ce8, a-5cfb6e1335, a-bcb0696804, a-ef199b7e72, a-f30e4d3d9a, a-f334d7ebf2 | Lord (secular lord) | add `señor` to accepted, remove `Señor` from forbidden | A secular lord or noble is `señor` in Spanish. The item forbade the natural rendering. |
| a-0dc520d17b | James | add `Santiago` to accepted, forbidden empty | The sentence quotes James 1:1 ("siervo del Señor"). RVR 1960 uses Santiago for the author of the epistle. |
| a-2083b432ef | James | same | James the Just in church history: Santiago is common. |
| a-2ee3cfc875 | James | add `James` and `Santiago`, forbidden empty | James is the name of a modern child, not the apostle. |

Not changed:

- 6 items both judges call model error (all James: a-6cc6933ef1, a-71634505c0, a-a54469d331, a-cba6004ec4,
  a-e72268f17a, a-f94fc99d57). These are the known Santiago-for-Jacobo failure of every arm.
- 20 items on which the judges disagree. The rule is: fix only when both call it an item error.
  Most of the 17 James items name James the brother of the Lord (Galatians 1:19, Jerusalem council). Their sense label
  is `james_apostle`. RVR 1960 still uses Jacobo there, so hydrogen is right on the rule. But the label is not exact.
  A later pass could add a sense `james_brother`.

Outputs (new files, the old ones are not edited):

- `$STARK_EVAL_DATA/terms/terms_v1.1.jsonl` (2339 items, 9 changed; each changed item keeps `v1_accepted`, `v1_forbidden`,
  and has `v: "1.1"`). sha256 in `evals/registry/sets.json`, key `terms_v1.1`.
- `evals/registry/term_table_v1.1.json`: the v1 table, unchanged entries, plus `version`, `changelog` and `item_overrides`
  (with the two judges' reasons).

Effect on the full-set scores (matcher and cached hydrogen judge, same hypotheses):

| Arm | v1 items | v1.1 items |
|---|---:|---:|
| control | 93.71 % | 94.21 % |
| E4B Q4_K_M imatrix | 94.39 % | 94.76 % |
| spike | 93.44 % | 93.76 % |
| v1 | 90.06 % | 90.38 % |
| 12B QAT | 94.39 % | 94.80 % |
| Marian (en-es) | 91.49 % | 92.30 % |

The ranking does not change. After the fix, 26 items stay failed by all six arms (all James).
The six `Lord` items can now fail only when no accepted word appears. They are weak items. A later pass should
replace them with items that keep an English title (for example "Lord Byron").

## 3. MT dev set v2

Why: the pilot found a minimum detectable effect of 0.27 MetricX on sermons against a 0.3 margin, with 12 dev sermons.

Result: `$STARK_EVAL_DATA/mt_sermon_en_es/dev_v2.jsonl`, **866 segments, 25 sermons**.
sha256 `fe597951368d4a2d10b3c9d442fb8d75f0250753ef751a2c819d54e44dadcc42` in `evals/registry/sets.json`
(`mt_sermon_en_es` key `dev_v2`). `dev.jsonl` (269 segments, 12 sermons) and `test.jsonl` (637) are unchanged
(sha256 checked). `mt_splits.json` keeps its `mt_test` and `mt_dev` lists. The 13 new sermons are in a new
list `mt_dev_extra`. `decontam.load_mt_ids` adds that list to `mt_dev`, so every MT trainer guard now protects them.

Rows: 269 old (`ref_pipeline: v1`) and 597 new (`ref_pipeline: v2`). Strata: plain 396, term 129, scripture_quote 124,
long 121, name 96. Expected effect (an estimate, not measured: no GPU run): the sermon-clustered standard error
shrinks with the square root of the cluster count, so 0.27 becomes about 0.19 with 25 sermons.

### Sermon pick

- Clean pool: 288 clean sermons (`clean_sermon_check`, unchanged rules), minus 26 test and 12 dev = 250.
- **Conflict found.** All 250 are in the SFT v3 corpus (`/mnt/e/data/sft_v3`, 293 sermons, 3997 pair rows). A new dev sermon
  from this pool would be training data for every SFT v3 model.
- Mitigation: the 13 sermons are the ones with the fewest SFT rows (4 to 6 each, 61 rows in total), balanced over
  type. `python -m evals.mt_dev_v2 filter-sft` wrote filtered copies to `/mnt/e/data/sft_v3_dev2/`
  (pairs 3997 to 3936, records 3997 to 3936, labels 7996 to 7824, sample 8000 to 7828). The originals are not touched.
  **The orchestrator must train on the filtered copies, or the overnight SFT chain contaminates dev v2.**
  If the chain already trains on the original files, dev v2 is not valid for those models; use the old `dev.jsonl`.
- Types of the 13: gospel 4, ministry 4, throwback 4, gospel_2020 1.

### Reference pipeline (new rows only)

| Step | Family | Model |
|---|---|---|
| Ref A draft | Gemini | hydrogen |
| Ref A post-edit | Gemini | neon-high (changed 40 segments) |
| Ref B translation | OpenAI | terra (replaces the default codex model) |
| Meaning adjudication | both | split by segment hash |

Adjudication: a hash gives half the segments to hydrogen and half to terra. A second hash puts 20 % of the segments
(128) on both judges. A segment with one "different" goes to the other family for a second verdict.
It is dropped only when both say different.

- Segments sampled: 670. Missing references: 0. Length drops: 0.
- Judge calls (segments): hydrogen 438, terra 439. Second verdicts asked: 79.
- Dropped by two "different": 71 (10.6 %; the first dev set dropped 10.3 %). Kept: 599.
- Dropped by the arm-training overlap check (8 words, spike, v1, v1.1, v2-cpo files): 2 (scripture quotes). Final new rows: 597.
- Kept with a split verdict (`split_kept`): 24. Both agreed: 573.

Cross-family agreement on the overlap (128 segments judged by both):

| | terra same | terra different |
|---|---:|---:|
| **hydrogen same** | 112 | 6 |
| **hydrogen different** | 4 | 6 |

Agreement 92.2 % (118 of 128). Cohen kappa 0.50. Hydrogen says "same" on 92 % (118) and terra on 91 % (116).
The kappa is moderate because "different" is rare. In 10 of 128 cases the families disagree; those
segments are kept when either family says same. The old set used hydrogen and neon, both Gemini.

### Decontamination of dev v2

- Against the training files of spike, v1, v1.1 and v2-cpo (4 and 8 word minimum): 0 hits on the 866 segments
  (after dropping 2).
- Against `sft_v3/sermon_pairs_train_v3.jsonl`: 26 hits before the filter (all in the 13 new sermons). After
  `filter-sft`: no row of a dev v2 sermon remains; 2 text hits remain (stock scripture quotes, inside the guard tolerance).
- `mt_test` is unchanged. Its set of sermons is disjoint from `mt_dev` and `mt_dev_extra`.

### Caveats

- The 269 old rows keep their v1 references (hydrogen, neon, codex). Only the 597 new rows use the terra family. A score
  can be split by `ref_pipeline` to see an effect of the change.
- The new sermons were sampled with the same strata rules as the first set, with a higher cap per sermon (75).
- No arm was scored on dev v2 here (the GPU queue is busy). A re-score of the 15 arms is the next step.

## 4. Token report

Source: `evals.llm.summarize_log` (the dev v2 run has its own log, `/mnt/e/logs/llm_judge_mt_dev_v2.jsonl`).
The term review calls were found in the shared log by cache key.

| Task | Model (family) | Calls | Tokens |
|---|---|---:|---:|
| 1 Decontamination | none | 0 | 0 |
| 2 Term review | hydrogen (agy) | 3 | 67 351 |
| 2 Term review | terra (codex) | 3 | 50 498 |
| 3 Dev v2: Ref A draft and adjudication | hydrogen (agy) | 39 | 938 002 |
| 3 Dev v2: Ref A post-edit | neon-high (agy) | 23 | 774 231 |
| 3 Dev v2: Ref B and adjudication | terra (codex) | 43 | 734 398 |
| **Total agy** | hydrogen, neon-high | 65 | 1 779 584 |
| **Total codex** | terra | 46 | 784 896 |

Codex took 31 % of the tokens. The first MT set build used 3.57 M agy tokens (test and dev, en-es and es-en).
