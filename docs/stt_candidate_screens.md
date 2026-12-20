# STT candidate screens (Eval v2, Phase 2)

This page tells you how to run the STT candidate screens. The screens are
screen-only. No model on this page is part of the live pipeline, and no default
changes from a screen alone (see `AGENTS.md`, "Standing constraints").

## Candidates

| Name | Model | Stack (venv) | Licence |
|---|---|---|---|
| `w16-ct2` | W16 CTranslate2 Whisper turbo (CUDA STT default): the control | `stark-cuda312` | local |
| `nemotron-3.5` | `nvidia/nemotron-3.5-asr-streaming-0.6b`: cache-aware streaming, EN and ES, language ID | `stark-hfasr` | OpenMDW-1.1 |
| `cohere` | `CohereLabs/cohere-transcribe-2.0` | `stark-hfasr` | Apache-2.0 |
| `cohere-nano` | `CohereLabs/cohere-transcribe-2.0-nano` | `stark-hfasr` | Apache-2.0 |
| `granite-2b` | `ibm-granite/granite-speech-4.1-2b` (autoregressive) | `stark-hfasr` | Apache-2.0 |
| `granite-nar` | `ibm-granite/granite-speech-4.1-2b-nar` (non-autoregressive) | `stark-hfasr` | Apache-2.0 |
| `gemma4-e2b-audio` | `google/gemma-4-E2B-it` with audio input (exploratory smoke) | `stark-gemma-audio` | see model card |
| `gemma4-e4b-audio` | `google/gemma-4-E4B-it` with audio input; per-layer embeddings on the CPU (exploratory smoke) | `stark-gemma-audio` | see model card |
| `parakeet-v3` | `nvidia/parakeet-tdt-0.6b-v3` | `stark-nemo` | CC-BY-4.0 |
| `canary-v2` | `nvidia/canary-1b-v2` | `stark-nemo` | CC-BY-4.0 |

Revisions are pinned in `models.lock.json` (entries marked `screen_only`). The
adapters load only these pinned snapshots from the local cache.

Nemotron 3.5 is not the closed `streaming_stt` arm
([registry](latency_next_experiments.md)). It is a different model, trained for
chunked input.

## Set up

1. `scripts/cuda/make_stt_screen_venvs.sh` builds `stark-hfasr` and `stark-nemo`
   in `/mnt/e/venvs` with `uv`, Python 3.12 and a CUDA 12.8 PyTorch wheel. It
   writes `<venv>.freeze.txt` next to each venv.
2. Granite NAR asks for `flash_attention_2`. Run
   `FLASH_ATTN=1 scripts/cuda/make_stt_screen_venvs.sh hfasr` to build it
   (it needs `nvcc`). Without flash-attn, the adapter uses `sdpa` and records
   that in the summary file.

## Run

`scripts/cuda/run_stt_screens.sh` runs each candidate, one at a time, on one EN
set and one ES set. Use the GPU only when no other job runs. Settings are in the
header of the script (`STRIDE`, `BATCH`, `CANDIDATES`, `SCORE`).

To run one candidate by hand:

```bash
/mnt/e/venvs/stark-hfasr/bin/python -m evals.run_stt_screen --candidate cohere-nano \
    --set $STARK_EVAL_DATA/stt_es/fleurs_dev.jsonl --out /mnt/e/data/stt_screen/x --batch-size 8
```

For each run, the runner writes these files to the output directory:

- `<tag>.jsonl`: `{id, hyp}` lines. This is the `--system` file for `python -m evals.run --task stt`.
- `<tag>.set.jsonl`: the rows that were run. Use it as `--set`, because a stride gives a subset.
- `<tag>.clips.jsonl` and `<tag>.summary.json`: latency per clip, RTF, VRAM peak, language-ID accuracy.

The VRAM figure is the whole-GPU peak from `nvidia-smi`, with the use before the load as `baseline_mib`. Run with no other GPU job, or the figure includes that job.

Quality (WER, term recall) may use a batch (`--batch-size`). Latency is a separate pass, the same for every
candidate and the control: batch size 1, one clip at a time, after a warm-up, on a seeded sample of
`--latency-n` clips (default 100). The summary holds it as `latency_b1` (p50, p95, RTF) with the decoding
settings in `decoding` (beam, batch sizes). The per-clip time of the batched pass is `batch_latency_ms`
(batch time / batch size): do not compare it between candidates. The default `STRIDE` is 1 (the full dev
set). A larger `STRIDE` is a smoke run and the summary then holds a `stride_warning`.

The batch-1 VRAM footprint is `latency_b1.vram` (`vram_schema` 4). One `nvidia-smi -lms` child process (a reader thread parses it) runs for the
whole run. The batch-1 block holds only the samples that thread took inside the batch-1 pass
(`VramSampler.mark()` and `window(start_id, end_id)`), so no second thread adds load to the timed pass. The block has
`baseline_mib` (use before the model load), `max_mib`, `delta_mib`, `n_samples`, `reserved_before_mib` and
`batch1_valid` (true with a baseline above 0 and at least max(10, half of `expected_samples`) samples).
When it is false, the gate gets no `peak_mem_mb` for that side (verdict `incomplete`), not the batch-8 whole-run figure.
Schema 4 adds the sampling health keys `n_failed`, `elapsed_s`, `interval_s`, `expected_samples` and `mode`
(`lms`, or `poll` if the child cannot start). Schema 3 polled `nvidia-smi` from a Python thread and lost samples under load.

Test sets are guarded (Eval v2 DESIGN rule 4). `python -m evals.run` refuses a test set unless `--tier release`. A test set has `split: test` in a row, a file name `test.jsonl`, `test_*.jsonl` or `*_test.jsonl`, or a folder `test`. `python -m evals.rebaseline score|judge|regate` needs `--release` for the same sets. A permitted run adds one line to `evals/registry/test_ledger.jsonl` (time, set path and sha256, system, git sha, command) before scoring. The generation scripts do not check this.

Set `SCORE=1` to score each run against the control with `python -m evals.run --task stt`. The scoring step needs `whisper-normalizer`: it uses `/mnt/e/venvs/stark-eval` by default.

To gate with the batch-1 numbers of a newer run, give `python -m evals.run --task stt` the summaries:
`--system-summary PATH` and `--control-summary PATH` (each a `<tag>.summary.json`). They replace the file beside
`--system` or `--control`. A run with `--no-offline` writes a summary but no hypotheses, so use the old
hypotheses for `--system`/`--control` and the new summaries here. `report.json` then holds `latency_summaries`
with the two paths. Without the flags nothing changes.

Set `ONLY="nemotron-3.5 parakeet-v3 canary-v2"` to run only those candidates, and `DRY=1` to print the commands without running them.

The STT gate gets its term input from glossary-term recall (`evals.run.stt_term_results`): the tier2 terms in the
reference that the hypothesis also holds (lemma match), per clip, paired with the control, cluster bootstrap by sermon.
The guardrail is a one-sided lower bound of the delta of at least -2 pp. The report has a "Glossary-term recall" table.

The NeMo adapters (`parakeet-v3`, `canary-v2`) run the audio preprocessor (STFT and mel features) on the CPU and move
the features to the GPU. This is the default; pass `--opt cpu_preprocessor=false` for GPU features.

Both NeMo adapters also call `model.change_subsampling_conv_chunking_factor(1)` after load (auto chunking: split the
FastConformer subsampling convolution only when needed). NeMo documents that this layer can exceed cuDNN and int32 limits on long or
batched audio (`CUDA driver error: unknown error` in `conv.py`). The text output does not change. Pass
`--opt subsampling_chunking=false` to skip the call, or `--opt subsampling_chunking=4` to always split the batch in 4
(a power of 2). Do not use -1: NeMo 2.x then calls the convolution without `lengths` and raises a TypeError. Pass `--opt nemo_batch_size=2` to make NeMo use a smaller batch
inside each `transcribe` call (the screen batch is `BATCH`, default 8).

## Streaming simulation (Nemotron)

`transcribe_stream(path, chunk_ms, lang)` feeds a clip in chunks of 80, 320, 560
or 1120 ms. It does not sleep. A virtual clock replays a live session: a chunk is
ready when its audio ends, and the model starts it when the earlier chunk is done.
A model that is slower than real time falls behind, as it would live. The events
(`speech_start`, `partial`, `speech_end`, `final`) have the format that
`evals/metrics_stream.py` reads, so time to first partial, final latency,
stability and flicker come from `stream_metrics`.

The model card lists a 160 ms setting for the NeMo script. The transformers
runtime supports a right context of 0, 3, 6 and 13 frames only, so the adapter
uses 80 and 320 ms in place of 160 ms.

## Limits

- The FLEURS ES set file repeats ids (908 rows, 348 ids). The runner stops on
  it, because outputs are keyed by id.
- A screen result does not change a default. The Eval v2 gate does that
  (`docs/evaluation/eval_v2/DESIGN.md`).
