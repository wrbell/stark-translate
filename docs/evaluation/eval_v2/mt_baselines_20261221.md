# MT reference points: Canary direct ST, the b10883 product build, score binding (jobs 173-176) (2026-12-21)

State: evidence only. No default changes. No judges ran (agy quota).

This board records GPU-queue jobs 173 to 176 of 2026-12-21. It adds to
[dev_v2_gates_20261218.md](dev_v2_gates_20261218.md). The older files are not
edited. Each number comes from the file named next to it.

## 1. Inputs

| Job | Script (`/mnt/e/tmp/gpu_queue/`) | Code (`main`) | Start | End |
| --- | --- | --- | --- | --- |
| 173 | `canary_ast_es.sh` | `3cde0a2` (#384) | 09:12:09 | 10:07:09 (3,300 s) |
| 174 | `b10883_baseline.sh` | `4838813` (#386) | 11:05:26 | 13:08:24 (7,378 s) |
| 175 | `rebind_rescore.sh` | `0ca0545` (#387) | 13:08:26 | 14:11:59 (3,813 s) |
| 176 | `b10883_aa.sh` | `0ca0545` (#387) | 14:15:27 | 15:24:38 (4,151 s) |

Times: `/mnt/e/logs/gpu_queue/runner.log`. Logs:
`/mnt/e/logs/gpu_queue/<job>.log`. Each job ran in a detached worktree of
`origin/main` (`qrun.sh`). The declarations are in
`/mnt/e/logs/reviews/STATE.md` and were written before each job started.

MT set: `mt_sermon_en_es/dev_v2.jsonl` (866 segments, 25 sermons). Term set:
`terms/terms_v1.1.jsonl`, the 2,194 non-test items, lemmatizer spaCy
`es_core_news_md`. No term judge ran (agy unavailable): items that the matcher
cannot decide count as not correct (`unsure_no_judge`). The dev_v2 gates of
[dev_v2_gates_20261218.md](dev_v2_gates_20261218.md) used the judged scorer,
so the term numbers in this board are not on the same scale as theirs. Paired statistics: bootstrap clustered by
sermon, 2,000 resamples, Holm over the 6 metrics of one comparison. In this
board a positive Δ means the arm is better, on every metric (MetricX is sign
flipped).

## 2. Job 173: Canary-1B-v2 direct EN→ES speech translation

Question: how does one model that maps English audio straight to Spanish text
compare with the cascade (W16 STT, then E4B Q4_K_M on b9022)? Reference
measurement only.

- Arm `canary_ast_es`: `canary-1b-v2` (lock entry `canary-1b-v2`),
  `target_lang` "es", batch 1, CUDA. Segmentation is oracle: the gold
  sentence spans from Deepgram word times, margin 0.3 s
  (`/mnt/e/data/eval_v2/runs/canary_ast_20261221/canary_ast_es/meta.json`).
- Control: `control_e4b_q4km_b9022` of the cascade run, copied from
  `cascade_v3_20261219` (`CONTROL_COPY.txt`, sha256 `541b3bd5a84fafbe`).
- Ids: the 848 ids of `dev_v2_cascade2.jsonl`, 25 sermons.
- Caveat: `meta.json` `control_stt_seen` lists the STT training sets that
  hold each sermon. All 25 sermons are in `whisper_sttdata_198k`, and 14 of
  25 are in `whisper_w16_mixed`. Which of these sets W16 trained on was not
  re-checked for this board. Canary saw none of them. This can favour the
  cascade.

Result (`scores/paired6_canary_ast_es_vs_control_e4b_q4km_b9022.json`, n 848,
25 clusters):

| Metric | Canary | Cascade | Δ (95 % CI) | p (Holm) |
| --- | --- | --- | --- | --- |
| chrF++ | 68.534 | 73.383 | -4.849 (-5.696, -3.859) | 0.006 |
| COMET-22 | 0.8280 | 0.8403 | -0.0123 (-0.0184, -0.0063) | 0.006 |
| XCOMET-XL | 0.8534 | 0.8645 | -0.0111 (-0.0201, -0.0036) | 0.012 |
| MetricX-24 XL ref (lower is better) | 3.916 | 3.345 | -0.571 (-0.843, -0.348) | 0.006 |
| MetricX-24 XL QE (lower is better) | 3.828 | 3.546 | -0.282 (-0.511, -0.087) | 0.012 |
| CometKiwi | 0.6897 | 0.7023 | -0.0126 (-0.0211, -0.0047) | 0.006 |

Latency and memory (`173.log` lines 1852-1875): Canary p50 545 ms, p95
1,162 ms for STT and translation in one pass, VRAM peak 6.547 GB. The control
row is the MT step only (its STT time is not in it): p50 554 ms, p95 1,250 ms,
VRAM 3.511 GB. The latency rows are not comparable as a cascade total.

Read-out: Canary direct ST is worse on all 6 metrics. It is closed as a
reference point. It is not an arm for a default.

Dated correction (2026-12-21): the `paired_*.json` written by job 173 has 5
metrics. CometKiwi was left out of its print. The orchestrator recomputed the
paired comparison with all 6 declared metrics on `main` `0ca0545`
(`paired6_*.json`, above).

## 3. Job 174: the product build b10883

Question: the dev_v2 MT control runs on llama.cpp b9022, the challengers on
v1.2.0, but `start_server.sh` pins b10883. Is the product build different
from the control?

Arm `control_e4b_q4km_b10883`: the same E4B Q4_K_M GGUF on
`/mnt/e/build/llama.cpp-b10883` (`0.4.0-dev (build 10883, commit 91f6a6cf3)`),
`--cache-ram 0`. Run root `/mnt/e/data/eval_v2/runs/dev_v2_b10883_20261221/`.
The b9022 control and `e4b_q4km_v120` were copied in read-only
(`CONTROL_COPY.sha256`).

Generation (`174.log` lines 6-9): 0 errors and 0 empty rows in all 4 sets.
VRAM peak 3.041 GB (b9022: 3.511 GB).

| Set | n | p50 ms | p95 ms |
| --- | --- | --- | --- |
| sermon_en_es | 866 | 590 | 1,325 |
| terms_full | 2,194 | 582 | 867 |
| scripture | 200 | 705 | 1,426 |
| sermon_es_en | 200 | 574 | 1,215 |

Identical hypotheses (`174.log` lines 107-148):

| Set | vs b9022 | vs v1.2.0 |
| --- | --- | --- |
| sermon_en_es | 720 / 866 | 725 / 866 |
| scripture | 158 / 200 | 164 / 200 |
| sermon_es_en | 185 / 200 | 184 / 200 |

Metrics (`scores/paired_control_e4b_q4km_b10883.json`): against b9022, no
metric differs after Holm in any set. On sermon_en_es, MetricX-ref Δ is
+0.0233 (-0.0063, +0.0536) and XCOMET-XL +0.0010 (-0.0007, +0.0027). Against
v1.2.0 on sermon_es_en, CometKiwi +0.0007 (+0.0002, +0.0015), p 0.006, and
XCOMET-XL +0.0010 (+0.0001, +0.0024), p 0.030. These are small gains on QE
and one reference metric; MetricX-ref does not agree, so no metric claim
holds. The es-en set is partly translationese and never gates (DESIGN.md,
item 7); it is a diagnostic here.

Terms against b9022
(`control_e4b_q4km_b10883/terms_full_report.json`): overall 1,947 / 2,194
against 1,954 / 2,194; 1 item only right in b10883, 8 only right in b9022.
Two rows are flagged as regressions:

| Class | n | Only b10883 | Only b9022 | Δ | One-sided bound | Rule |
| --- | --- | --- | --- | --- | --- | --- |
| en-es:all (direction row) | 1,104 | 0 | 5 | -0.45 pp | upper -0.17 pp | upper < 0 |
| sacrament (pooled class) | 192 | 0 | 2 | -1.04 pp | lower -2.12 pp | lower < -2 pp |

The rules are in `evals/terms.py:503-509` (DESIGN addendum 2026-12-17). The
direction-row rule uses the unadjusted one-sided bound: en-es:all is flagged
with p (Holm) 0.104, although the DESIGN text says "significant loss". Under
the unjudged scorer, the build that the product runs now flags 2 rows against
the b9022 control. Unsure items: 209 for b10883 and 202 for b9022
(`unsure_no_judge`). Whether the judged scorer (as in the dev_v2 gates) keeps
the flags is TBD until agy returns. The flags rest on 5 and 2 items. Section 5 tests
whether a second run of the same build moves items.

## 4. Job 175: score binding, determinism check

Since #385 and #387, every cached MT score carries a binding (sha256 of the
hypotheses, the ids and the inputs). The gate drops an unbound score as a
missing input. All dev_v2 scores before 2026-12-21 are unbound.

Job 175 re-scored the b9022 control into
`/mnt/e/data/eval_v2/runs/dev_v2_rebind_20261221/` (outputs copied and
checked with `sha256sum -c`), 6 metrics, 3 sets, and compared each value with
the legacy file.

Declared (before the run): PASS if max |new - old| <= 1e-3 for every metric
and set.

Result (`175.log`): 18 of 18 metric-set pairs (200, 866 and 200 rows) have
max |new - old| 0 and |Δmean| 0, and all are bound. WORST 0.0. PASS.
Scoring is exactly deterministic, so no verdict on the dev_v2 boards can
change by a re-score of the same outputs.

Bound control scores now exist for b9022
(`dev_v2_rebind_20261221/scores/`) and b10883
(`dev_v2_b10883_20261221/scores/`). New challengers are generated into
`dev_v2_b10883_20261221`, against the product build.

## 5. Job 176: b10883 A/A

Question: is dev_v2 MT generation deterministic from run to run on one build?
If not, the term flags of section 3 could be run noise.

Job 176 generated `control_e4b_q4km_b10883` a second time (run AA) into
`/mnt/e/data/eval_v2/runs/dev_v2_b10883aa_20261221/`, same model, build and
flags, generation only (no scoring). Declared read-outs (STATE.md 14:15):
"deterministic" if every set is identical in full; any term flag of AA
against run A (job 174) is a false alarm of the guardrail; check whether the
two flags against b9022 recur.

Result (`176.log`):

| Set | Identical AA vs A |
| --- | --- |
| sermon_en_es | 866 / 866 |
| terms_full | 2,194 / 2,194 |
| scripture | 200 / 200 |
| sermon_es_en | 200 / 200 |

- `terms_aa_vs_a.json`: 0 items only right in AA, 0 only right in A, no flag.
- `terms_aa_vs_b9022.json`: 1 gained and 8 lost; en-es:all and sacrament are
  flagged again.
- VRAM peak 3.042 GB (`meta.json`). A VRAM-sampler `nvidia-smi` child was
  stuck in I/O wait during the run, but samples were still recorded.

Read-out: generation is deterministic on one build. The two term flags of
section 3 are an effect of the build change from b9022 to b10883, not run
noise. They still rest on 5 and 2 items.

## 6. Open questions for Willem

- The term rule against the product build (section 3): the small-class margin
  of -2 pp and the unadjusted direction-row rule flag losses of 2 and 5 items. Keep the
  rule, or change it by a dated DESIGN addendum before the next screen.
- The control of later MT screens: b10883 (the product pin) from now on, as
  declared in STATE.md 12:19.
