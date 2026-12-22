# STT screen: Granite Speech 4.1 and Nemotron 3.5 streaming (2026-12-16 and 2026-12-17)

This board records a screen that had no board. Three candidates failed the
default gate at stride 5. The board exists so that a registry search finds them
and nobody runs them again. Rows are in
[`latency_next_experiments.md`](../../latency_next_experiments.md).

Status: CLOSED (fail) for all three. The quality numbers are valid for the
stride-5 subset. The latency and memory numbers are not valid for a speed
claim (see Validity).

## 1. Method

| item | value | source |
| --- | --- | --- |
| Stride | 5 (every 5th clip), `BATCH=8` | `/mnt/e/logs/gpu_queue/5.cmd`, `16.cmd` |
| EN set | `stt_en/dev_fresh/dev.jsonl`, n = 339, 7,593.02 s audio | `*.summary.json` |
| ES set | `stt_es/fleurs_dev.jsonl`, n = 82, 1,016.76 s audio | `*.summary.json` |
| ES Common Voice | not run in either job (no log line, no output file) | `5.log`, `16.log` |
| Control | `w16-ct2`: W16 CTranslate2 Whisper turbo (`whisper_ct2/W16_mixed_w7`), batch 8, beam 5, no prompt | `20261216/w16-ct2/*.summary.json` |
| Runner | `scripts/cuda/run_stt_screens.sh` (job 5: all candidates; job 16: `ONLY='nemotron-3.5 parakeet-v3 canary-v2'`) | `.cmd` files |
| Gate | `evals/gate.py` default gate, `SCORE=1`, 2,000 resamples, Holm p | `scores/*/report.md` |
| Code | granite at git `6b54f31`; nemotron at git `f1c26fa` | `*.summary.json` |

Pins (`models.lock.json`):

| candidate | lock entry | repo and revision |
| --- | --- | --- |
| `granite-2b` | `granite-speech-4.1-2b` | `ibm-granite/granite-speech-4.1-2b` @ `823ca793aa49925d4eb2e758709b7f2c98513e8e` |
| `granite-nar` | `granite-speech-4.1-2b-nar` | `ibm-granite/granite-speech-4.1-2b-nar` @ `2a43cb08122f9ec35ecfa12f67dc7d8a242dae6d` |
| `nemotron-3.5` | `nemotron-3.5-asr-streaming-0.6b` | `nvidia/nemotron-3.5-asr-streaming-0.6b` @ `ea30d66debe3740a08b573244286791d423d6b3e` |

Language settings (from the adapters, `evals/stt_candidates/`):

- Granite: one prompt for both languages,
  `<|audio|>transcribe the speech with proper punctuation and capitalization.`
  No language field is passed. The adapter keeps `lang_ids` as None.
  Granite NAR used `attn=sdpa` (recorded in its summary). `dtype` was the
  adapter default.
- Nemotron: locale per set, `en-US` for EN and `es-ES` for ES (`LOCALES`).
  `lang_mode` was the default (not `auto`), so the model got a fixed locale.
  The `summary.json` shows `lang_id: null`.

## 2. Results (WER is the normalized `wer`; delta is control minus system, so negative is worse)

Control WER on these subsets: EN 0.0519, ES FLEURS 0.0426
(`20261216/scores/*/report.json`; the nemotron report has the same control values).
This control differs from the live control of the later re-gates (EN 3.69 %),
which uses greedy decoding with the sermon prompt on the full dev sets
([live re-gate](stt_live_regate_20261219.md)).

| candidate | set | n | WER | control WER | delta | 95 % CI | p_holm | gate |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `granite-2b` | EN dev_fresh | 339 | 0.1967 | 0.0519 | -0.1448 | [-0.2401, -0.0685] | 0.002 | fail |
| `granite-2b` | ES FLEURS | 82 | 0.0627 | 0.0426 | -0.0201 | [-0.0357, -0.0046] | 0.024 | fail |
| `granite-nar` | EN dev_fresh | 339 | 0.1053 | 0.0519 | -0.0533 | [-0.0669, -0.0393] | 0.002 | fail |
| `granite-nar` | ES FLEURS | 82 | 0.0492 | 0.0426 | -0.0067 | [-0.0152, +0.0025] | 0.161 | fail (raw_wer) |
| `nemotron-3.5` | EN dev_fresh | 339 | 0.1343 | 0.0519 | -0.0823 | [-0.1007, -0.0645] | 0.002 | fail |
| `nemotron-3.5` | ES FLEURS | 82 | 0.0749 | 0.0426 | -0.0323 | [-0.0516, -0.0170] | 0.002 | fail |

Sources: `/mnt/e/data/stt_screen/20261216/scores_terms/<candidate>__<set>/report.md`
(granite) and `/mnt/e/data/stt_screen/20261217/scores/nemotron-3.5__<set>/report.md`.

Gate reasons:

- `granite-2b` EN: `wer` and `raw_wer` significantly worse (raw_wer delta
  -0.1349). Term recall classes `all`, `doctrine`, `name` regressed (`all`
  0.9456 vs 0.9696; `name` 0.8793 vs 0.9828; 250 and 58 clips).
- `granite-2b` ES: `wer` significantly worse. `raw_wer` is not (delta -0.0053,
  p_holm 0.702).
- `granite-nar` EN: `wer` and `raw_wer` significantly worse (raw_wer delta
  -0.1242). Term classes `all`, `doctrine`, `name`, `other` regressed (`all`
  0.9600 vs 0.9696; `name` 0.9282 vs 0.9828). `book` improved (0.9945 vs 0.9396).
- `granite-nar` ES: `wer` is not significantly worse (delta -0.0067, CI
  includes 0), but `raw_wer` is (delta -0.0566, p_holm 0.002). This is the
  closest result. It still fails the gate, and the EN result fails by a wide margin.
- `nemotron-3.5` EN: `wer`, `raw_wer` and term classes `all`, `book`,
  `doctrine`, `name`, `other` fail (`all` 0.9206 vs 0.9696).
- `nemotron-3.5` ES: `wer` significantly worse. Term classes have only 5 clips
  and all pass.

Granite reports in `scores/` (first pass) list `missing input: term_suite`.
The `scores_terms/` reports re-scored the same outputs with the term suite. The
WER rows are identical in both.

The Nemotron job also ran the simulated live stream at 80, 320, 560 and
1,120 ms chunks. The hypotheses and events are in
`20261217/nemotron-3.5/*@<ms>ms.jsonl` and `*.events.jsonl`. No score of the
stream pass was found in the evidence files, so this board gives none.

## 3. Latency and memory (batch 8; do not quote for speed)

| candidate | set | p50 ms | p95 ms | RTF | VRAM max MiB | VRAM delta MiB |
| --- | --- | --- | --- | --- | --- | --- |
| `granite-2b` | EN | 3,494 | 4,775 | 0.1608 | 6,012 | 4,834 |
| `granite-2b` | ES | 2,175 | 2,814 | 0.1808 | 5,858 | 4,680 |
| `granite-nar` | EN | 187 | 238 | 0.0092 | 16,072 | 14,894 |
| `granite-nar` | ES | 106 | 150 | 0.0089 | 6,860 | 6,755 |
| `nemotron-3.5` | EN | 188 | 226 | 0.0084 | 3,890 | 3,728 |
| `nemotron-3.5` | ES | 113 | 186 | 0.0099 | 7,624 | 7,460 |
| `w16-ct2` (control) | EN | 751 | 940 | 0.0348 | 2,372 | 1,191 |
| `w16-ct2` (control) | ES | 523 | 614 | 0.0434 | 2,340 | 1,159 |

Source: `*.summary.json` in the run folders. Latency is batch time divided by 8
for candidates, while the control ran one clip at a time. The
[fair rerun](stt_fair_rerun_20261217.md) says the speed claims of this screen
must not be quoted. The VRAM figures mix batch 8 with a sampled peak. The
`granite-nar` EN peak of 16,072 MiB fills the 16 GB card, but its median was
4,784 MiB (501 samples), so the peak is a transient. Do not use these figures
as a memory budget.

## 4. Validity

- Complete: granite-2b, granite-nar, and nemotron-3.5 each have both sets
  (EN n = 339, ES n = 82) with a scored report.
- The first Nemotron run (job 5, 2026-12-16 23:21 to 23:24) crashed on both
  sets: `RuntimeError: stft(... [1, 0] ... expected 0 < n_fft < 0` in
  `5.log` lines 177 and 287. `20261216/nemotron-3.5/` is empty. The adapter was
  fixed and Nemotron was run again as job 16 (git `f1c26fa`, 03:30 to 03:52).
  Only the job 16 output is a result. Job 5 and job 16 are both marked
  `.failed` in `/mnt/e/logs/gpu_queue/`, because Parakeet v3 and Canary v2
  crashed with `CUDA driver error: unknown error` in the same jobs. That
  failure does not affect the Granite or Nemotron outputs.
- The Nemotron score command is not in the queue logs. Its report uses the same
  control values as the Granite reports (EN 0.0519, ES 0.0426), so the control
  is the job 5 `w16-ct2` output.
- Stride 5 is a subset screen. Only 1 in 5 clips was scored. The quality gap is
  large enough (p_holm 0.002 on EN for all three) that STATE judged a
  stride-1 re-run unnecessary.

## 5. Decision (STATE only)

`/mnt/e/logs/reviews/STATE.md` records, and the files above do not show:

- line 7: "Granite 2B / NAR and Nemotron 3.5 fail."
- line 25: the screens used STRIDE=5 and batch-8 latency against a batch-1
  control, so speed claims are invalid (supported by the fair rerun board).
- line 82: "REJECTED: re-running Granite/Nemotron at stride 1 (they failed WER by
  5-15 pp at stride 5; rejected arms are not re-run)." The files show EN WER
  gaps of 5.3, 8.2 and 14.5 pp, which agree with that range.

These arms are closed. No re-run as confirmation, and no combination with
another arm.

## 6. Other candidates of the same run (context only)

| candidate | where the result is |
| --- | --- |
| Cohere Transcribe 2.0 and Nano | [live re-gate](stt_live_regate_20261219.md), [fair rerun](stt_fair_rerun_20261217.md) |
| Parakeet TDT v3 and Canary-1B-v2 | crashed here; results in [NeMo screen](stt_nemo_and_corpus_wer_20261218.md) and [live re-gate](stt_live_regate_20261219.md) |
