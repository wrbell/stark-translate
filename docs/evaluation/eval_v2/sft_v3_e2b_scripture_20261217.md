# SFT v3 (E2B) scripture regression, analysis (2026-12-17)

Analysis only. No model was loaded and no GPU was used. This file is new and must not be edited after merge.

Run: `/mnt/e/data/sft_runs/20261217_e2b_sft_v3/` (`summary.json`, `gen/`, `screen/*/report.json`).
Control: `/mnt/e/data/eval_v2/runs/rebaseline_20261216/e2b_q4km_v120/`. Scripture set: `/mnt/e/data/eval_v2/mt_scripture/dev.jsonl` (200 rows). Sermon set: `mt_sermon_en_es/dev.jsonl` (269 rows).
The scripts ran in a scratch directory. They are not committed.

## Summary

- The scripture dev references are two public-domain texts, RVR1909 and Platense. They are not RVR1960 and not LLM text. Scoring takes the best of the two.
- The SFT model takes on 1909 spelling and the divine-name forms. It writes `á`, `Jehová` and `Yahvé`. The control writes none of these. This is a style change. It does not explain the metric loss.
- The largest losses are mistranslations and repetition loops. 6 of 200 SFT outputs are loops (control: 2). The 4 worst segments are loops or invented text.
- The sermon gain is not larger against the Gemini reference. It is larger against Ref B. There is no sign of Gemini family bias in chrF.
- The verse sample is 45.5 percent Platense (1820 of 3997 rows). The mix note says "KJV to RVR1909". That note is wrong for this run.

## Q1. Which Spanish Bible do the references follow?

`docs/evaluation/eval_v2/mt_sets_20261216.md` (Notes) says `mt_scripture` uses KJV as source, RVR1909 as Ref 1 and the realigned Platense as Ref 2. The data agree:

- Ref 1 of all 200 rows is an exact line in `bible_data/es/rvr1909.jsonl`. It is in no Platense line.
- Ref 2 of all 200 rows is an exact line in `bible_data/es/platense_realigned.jsonl`. It is in no RVR1909 line.
- No row is LLM-written. No row is RVR1960.
- The two references differ from each other (chrF of Ref 1 against Ref 2: 51.9).

| id | KJV source | Ref 1 (RVR1909) | Ref 2 (Platense) |
|---|---|---|---|
| scr-10674 | And enquired not of the Lord | Y no consultó á Jehová | en vez de consultar a Yahvé |
| scr-05834 | the blessing of the Lord | la bendición de Jehová | colmado de la bendición de Yahvé |
| scr-24445 | Give ye them to eat | Dadles de comer vosotros | «Dadles de comer vosotros» (quotes) |
| scr-24412 | A prophet is not without honour | Mas Jesús les decía: No hay profeta deshonrado | Mas Jesús les dijo: «No hay profeta sin honor |
| scr-16515 | Put away from thee a froward mouth | Aparta de ti la perversidad de la boca | Evita la perversidad de la lengua |
| scr-24456 | And he saw them toiling | Y los vió fatigados bogando | Y viendo que ellos hacían esfuerzos penosos |
| scr-11067 | The thirteenth to Shubael | La décimatercia á Subael | la decimotercia para Subael |

Markers in the 200 references: `á` 140 in Ref 1 and 0 in Ref 2; `fué/dió/vió` 18 and 0; `Jehová` 40 and 0; `Yahvé` 0 and 41.

## Q2. Does the SFT output move toward RVR1909?

Counts over the 200 dev outputs. Word-form counts are tokens, not segments.

| Marker | Ref 1 (1909) | Ref 2 (Platense) | Control | SFT v3 | Verse train sample |
|---|---:|---:|---:|---:|---:|
| `á` (old "a") | 140 | 0 | 0 | 73 | 1320 |
| `dió/fué/vió` | 18 | 0 | 0 | 2 | 178 |
| `Jehová` | 40 | 0 | 0 | 14 | 469 |
| `Yahvé` | 0 | 41 | 0 | 24 | 361 |
| `Señor` | 10 | 10 | 46 | 12 | 227 |
| `vosotros/vuestr-` | 31 | 30 | 20 | 24 | 463 |
| `he aquí` | 5 | 7 | 8 | 6 | 138 |
| `mas` (conjunction) | 14 | 9 | 0 | 17 | 282 |

- The SFT output moves toward 1909 spelling (`á`, `mas`) and toward the divine-name forms. It does so from a base of zero.
- The model mixes two versions. It writes `Yahvé` in 17 segments and `Jehová` in 12. It never writes both in one segment. The training sample gives the cause: 2177 rows are RVR1909 and 1820 rows are Platense.
- In the 33 segments where Ref 1 writes `Jehová`, the control writes `Señor` in all 33. The SFT model writes `Jehová` in 12 and `Yahvé` in 16. The match is close to the references. It is not away from them.
- Vosotros and "he aquí" do not change. Overall chrF to Ref 1 is 52.86 (control) and 52.78 (SFT). To Ref 2: 48.88 and 48.18. Per segment, 138 outputs are closer to Ref 1 and 62 closer to Ref 2, for both systems.
- The same leak is in sermon output. In the 37 `scripture_quote` rows of the sermon dev, the references have 0 `á` and Ref B has 8 `Jehová` (Ref A none). The SFT output has 5 `á`, 5 `Yahvé`, 1 `Jehová` and 1 `fué`. Over all 269 sermon outputs: 13 `á`, 8 segments with `Yahvé`, 2 with `Jehová`.

Conclusion: the SFT model is pulled toward archaic Bible style. That style is in the references. So archaism alone does not explain a loss.

## Q3. Where are the biggest losses?

Limit: the run did not keep per-segment MetricX or XCOMET for the SFT system (`screen/*` holds `report.json` and `report.md` only). The control has per-segment MetricX and COMET22 in `runs/rebaseline_20261216/scores/`. A re-score needs a GPU, so it was not done. This analysis ranks segments by multi-reference chrF loss (control minus SFT) instead. This is a proxy. My chrF means differ a little from the report (report delta +0.14; mine -0.09). The ranking is still valid.

Top 40 losses: chrF delta from -45.2 to -7.7. By stratum: epistles_rev 10, history 8, gospels_acts 8, pentateuch 6, poetry 4, prophets 4. The control MetricX of these 40 is 3.70 (all 200: 3.81). The losses are not on hard segments.

Classification. The 40 items are in rank order. Items at rank 0, 5, 10, 15, 20, 25, 30, 35 (8 items) went to both judges. The other 32 alternated between hydrogen and terra. Each judge saw 24 items. LLM use: 4 calls (2 hydrogen, 2 terra) of 12 items each. Category counts:

| Category | hydrogen (24) | terra (24) | Merged 40 (hydrogen label on overlap) |
|---|---:|---:|---:|
| mistranslation | 15 | 11 | 22 |
| omission/addition | 3 | 6 | 8 |
| Bible-version wording | 4 | 7 | 8 |
| register/archaism | 1 | 0 | 1 |
| formatting | 0 | 0 | 0 |
| other | 1 | 0 | 1 |

Agreement on the 8 shared items: 6 of 8 (75 percent). The two splits: scr-11067 (repetition loop: hydrogen "other", terra "omission/addition") and scr-16517 ("Ponder" becomes "Mide": hydrogen "mistranslation", terra "Bible-version wording"). Terra labels more items as wording or omission. Hydrogen labels more as mistranslation. Both rank mistranslation first.

Examples (ids in `/mnt/e/data/sft_runs/20261217_e2b_sft_v3/gen/scripture.jsonl`):

- scr-11067, scr-11066, scr-12239: output loops ("y de sus hermanos" repeated, or "los hijos de Sichem" repeated). Ranks 0, 2 and 7.
- scr-16516: "Let thine eyes look right on" becomes "mira a la derecha, y mira a la izquierda" three times.
- scr-29416: "I also myself shall come shortly" becomes "que me será concedido", and "the Lord" becomes "Yahvé".
- scr-20568: "altars" becomes "plataformas".
- scr-24430: "daughter of the said Herodias" becomes "la hija de aquel Herodes".
- scr-02178: "lest they make thee sin against me" becomes "no sea que me saques en engaño".

Repetition loops: 6 SFT outputs against 2 control outputs (a loop is a trigram seen 3 times, or an output over 2.5 times the source length plus 20 characters). Four of the six are in the top 7 losses. Without the 7 segments that are a loop in either system, the chrF delta is +0.65 over 193 segments. Sermon dev has 0 loops. The loops are an engineering fault, not a Bible-version effect. Whether they come from the data or from the decoder is not tested here.

Stratum view from `report.json`. A positive `delta` means SFT is better than the control (overall MetricX: system mean 4.33, control mean 3.81, `delta` -0.52). MetricX `delta` by stratum: history -1.19, poetry -0.91, pentateuch -0.67, prophets -0.64, gospels_acts +0.20, epistles_rev +0.34. XCOMET `delta`: history -0.072, poetry -0.056, prophets -0.030, gospels_acts -0.028, pentateuch -0.019, epistles_rev +0.011. History holds the repetition loops (scr-11066, scr-11067, scr-12239). Poetry holds the "look right on" loop. The loss follows these strata. The strata deltas are not re-derived here, because no per-segment SFT score exists.

## Q4. Family-bias check on the sermon gain

Data: `mt_sermon_en_es/dev.jsonl`, 269 rows, `refs[0]` = Ref A (hydrogen draft, neon post-edit), `refs[1]` = Ref B. These rows are the "v1" pipeline (`dev_v2.jsonl` marks them `ref_pipeline: v1`). In v1, Ref B comes from the `codex` alias, not terra (`evals/build_mt_sets.py`, `alt="codex"`; the mt_sets LLM table lists codex calls). Terra writes Ref B only in the v2 rows (597 rows, no system output yet). So this check compares Gemini against codex, not against terra. 20 rows have A equal to B.

Sentence chrF of the output against one reference, mean over 269 rows:

| | against Ref A (Gemini) | against Ref B (codex) |
|---|---:|---:|
| Control | 71.74 | 58.95 |
| SFT v3 | 74.05 | 62.78 |
| Gain | +2.31 | +3.83 |

- Gain against A minus gain against B: -1.52. A bootstrap over the 12 sermons (2000 resamples) gives a 95 percent interval of -2.43 to -0.75.
- Per segment, the gain is larger against B in 135 rows and larger against A in 98 rows.
- Both systems are closer to A than to B (SFT 80.7 percent of rows, control 86.6 percent). A and B are close to each other (chrF 74.2). The SFT model moved slightly away from A on this count.
- Excluding the 20 rows where A equals B: gain +1.43 (A) and +3.08 (B).
- By stratum, gain against A and B: plain +3.23/+4.79, term +4.69/+4.92, long +0.52/+1.47, name +2.07/+1.55, scripture_quote -1.14/+3.80.
- The `scripture_quote` stratum is the only one where SFT loses against A. This fits Q2: archaic forms leak into quoted verses.

Conclusion: no evidence that the sermon gain is a Gemini-family effect. The gain is larger against the non-Gemini reference. Limits: chrF measures word overlap, not meaning; Ref B is codex, not terra; terra's 0.51 judge win rate is a separate measure that this check does not explain. An unbiased check needs terra as Ref B on the v2 rows plus a new generation run, and a judge that did not write labels.

## Q5. Next arms for SFT v4 (not run)

Each arm changes one thing. Keep the sermon (3,932) and glossary (458) rows fixed.

1. **Verse-free mix.** Drops the 3,997 verse rows. Tests whether the sermon gain stands alone and whether scripture returns to control level. It is the clean reference arm.
2. **Fewer verse rows, one version.** Use about 500 verse rows, RVR1909 only. This removes the Platense rows and the `Yahvé`/`Jehová` mix. Expect smaller archaism but still some `á`.
3. **Normalised verse targets.** Keep 1909 text but apply a fixed rule set before training: `á` to `a`, `dió/fué/vió` to modern accents, `Jehová` and `Yahvé` to `el Señor`. This keeps the verse meaning signal and drops the old spelling. Check the rules on the 200 dev references first, because the references themselves contain these forms and the gate scores them.
4. **Modern-register verse labels written by the judge pipeline.** Use the sermon label method (hydrogen draft, neon edit, approval) on KJV verses, with a style line for modern Spanish. This avoids any copyright question. It adds Gemini-family labels. So pair it with a terra edit step.
5. **A 1960-style source.** RVR1960 is not public domain (rights held by the United Bible Societies), and this repository has no licence for it. Do not add it without written permission. Public-domain Spanish Bibles that I know of are older (Reina 1569 and 1602, Reina-Valera 1865, Scío 1793, Torres Amat 1825). They are more archaic than RVR1909, so they would increase the problem. I did not check the licence of any other modern text (for example RVG 2010 or Biblia Libre). Treat these as TBD and verify before use.
6. **Decoder guard.** Before any new training, test a repetition penalty and a length cap on the 6 loop segments (CPU or server replay). This is output-identical for the other 194 rows only if checked with a paired identity screen.
7. **Gate and references.** The scripture gate scores against 1909 and Platense. The congregation's Spanish Bible is not stated in this repository (TBD; ask Willem). If it is RVR1960, add a third reference or a modern-register judge rubric before the next verdict.

Open points: the effect of the loops on MetricX and XCOMET is not measured (no per-segment SFT scores); a re-score on a GPU would give it.
