# Eval v2 re-baseline of every MT artifact (2026-12-16)

State: evidence only. No default changes. The screen ran on `dev` sets. No `test`
item was used. XCOMET-XL and CometKiwi-XL are not available (gated, HTTP 401), so
the screen gate is **incomplete** by design: see [metric self-test](metric_selftest_20261216.md).

## What was run

- Generator: `evals/gen_mt.py`. It sends each source to `LlamaCppEngine.translate` on a
  llama-server, one request at a time, with no previous-segment context and
  `enable_thinking:false`. This is the live CUDA call path (`engines/factory.py`,
  `engines/llamacpp_engine.py`). Server flags are those of `start_server.sh`
  (`-ngl 999 -c 512 -ctk q8_0 -ctv q8_0`, no draft, flash attention off).
- Control: `gemma-4-e4b-it-q4km.gguf` on llama.cpp 9022 (`~/llama.cpp`). This is the
  production CUDA finals model (`start_server.sh` default) on the production build.
- 15 llama.cpp arms on 1.2.0 (`/mnt/e/build/llama.cpp-v1.2.0`): the 12 GGUFs in
  `models/` (one of them is the control model, so the pin jump is an arm) and the 3 official QAT GGUFs (E4B, E2B, 12B).
  One Marian CT2 arm on CUDA (`adapters/marian_ct2`, int8_float16): the production
  **preview** engine, en-es only, not a finals candidate.
- Sets (dev only): `mt_sermon_en_es` 269 (12 sermons), `mt_scripture` 200 (21 groups),
  `mt_sermon_es_en` 200 (13 sermons, diagnostic only), term items. The term file has
  145 `test` items: they were dropped. Smoke subset = 129 non-test items (not 150).
  Full set = 2194 non-test items (1104 en-es, 1090 es-en).
- Scoring: venv `stark-eval`, GPU. MetricX-24 XL (reference and QE), COMET-22, chrF++ (and BLEU in the
  data file). Two references per segment; neural metrics keep the best reference.
  Bootstrap: 2000 resamples, clustered by sermon (scripture: by group). Holm across the 4 shown metrics.
  Delta sign: **positive = better than control**, also for MetricX.
- Terms: `evals/terms.py` matcher; unsure items were decided by hydrogen (cached).
  Smoke subset for every arm. Full set for the control, the 3 best arms by MetricX
  (12B QAT, spike, E4B Q4_K_M imatrix) and the weakest (v1), plus Marian (en-es).
- Judges: pairwise, hydrogen and neon-high, both orders, 200 segments of `mt_sermon_en_es`
  (the sample evenly spaced). Win rate counts ties as half.
- Raw outputs: `$STARK_EVAL_DATA/runs/rebaseline_20261216/<arm>/` (not in git). Commands:
  `python -m evals.gen_mt`, `python -m evals.rebaseline score|report|judge|pairs`,
  `python -m evals.rebaseline_report`.

Caveats that apply to every number:

- Only 12 sermons are in the sermon set. A cluster bootstrap with 12 clusters is fragile.
- VRAM is the nvidia-smi peak above the idle baseline, from the first run of each arm
  (the baseline drifts by about 0.4 GB between runs; five arms ran twice, see `vram_peak_gb_rerun` in each `meta.json`).
- Latency is wall time per request at batch 1 on an RTX 2000 Ada, other work on the box was light.
- References and judges are partly Google-family (hydrogen, neon, Gemma). The codex cross-check (34 segments, in each judge JSON) reversed none of the four comparisons.

## Per-arm results (`mt_sermon_en_es` dev, 95 % CI, sermon-clustered)

| arm | build | model sha256 | VRAM peak (GB) | p50 (ms) | p95 (ms) | chrF++ | COMET-22 | MetricX ref | MetricX QE |
|---|---|---|---|---|---|---|---|---|---|
| control_e4b_q4km_b9022 (control) | 9022 (d8794eecd) | 82a735b9e9d4 | 3.51 | 612 | 1294 | 72.87 [71.49, 74.24] | 0.84 [0.83, 0.85] | 3.41 [2.99, 3.87] | 3.74 [3.25, 4.24] |
| e2b_iq4xs_imatrix_v120 | 1.2.0-dev (build 13368; 7b923e60a) | 1aa0832065cd | 1.49 | 329 | 664 | 71.19 [69.43, 72.74] | 0.83 [0.82, 0.85] | 3.66 [3.24, 4.10] | 3.85 [3.39, 4.30] |
| e2b_iq4xs_v120 | 1.2.0-dev (build 13368; 7b923e60a) | dd94faaebdec | 1.49 | 317 | 646 | 71.18 [69.82, 72.51] | 0.83 [0.82, 0.85] | 3.63 [3.20, 4.07] | 3.83 [3.35, 4.29] |
| e2b_q4km_imatrix_v120 | 1.2.0-dev (build 13368; 7b923e60a) | bd0732b1782a | 1.60 | 334 | 680 | 70.99 [69.16, 72.81] | 0.83 [0.82, 0.84] | 3.70 [3.29, 4.13] | 3.87 [3.40, 4.34] |
| e2b_q4km_v120 | 1.2.0-dev (build 13368; 7b923e60a) | 62adb571af12 | 1.60 | 328 | 669 | 70.80 [68.93, 72.65] | 0.83 [0.81, 0.84] | 3.74 [3.30, 4.20] | 3.97 [3.51, 4.42] |
| e2b_qat_v120 | 1.2.0-dev (build 13368; 7b923e60a) | fa401b55b07e | 1.53 | 303 | 618 | 70.62 [69.02, 72.14] | 0.83 [0.82, 0.85] | 3.54 [3.18, 3.91] | 3.71 [3.33, 4.09] |
| e4b_iq4xs_imatrix_v120 | 1.2.0-dev (build 13368; 7b923e60a) | 0368937fae72 | 2.83 | 531 | 1118 | 74.13 [72.82, 75.36] | 0.84 [0.83, 0.86] | 3.29 [2.87, 3.71] | 3.67 [3.20, 4.09] |
| e4b_iq4xs_v120 | 1.2.0-dev (build 13368; 7b923e60a) | 656fa4ee8829 | 2.85 | 567 | 1138 | 73.06 [71.78, 74.19] | 0.84 [0.83, 0.86] | 3.30 [2.89, 3.72] | 3.64 [3.21, 4.06] |
| e4b_q4km_imatrix_v120 | 1.2.0-dev (build 13368; 7b923e60a) | 5e5aadfcb83b | 3.08 | 584 | 1201 | 74.43 [72.79, 76.02] | 0.84 [0.83, 0.86] | 3.27 [2.82, 3.76] | 3.67 [3.17, 4.15] |
| e4b_q4km_spike_v120 | 1.2.0-dev (build 13368; 7b923e60a) | dd13d21b9963 | 3.07 | 580 | 1237 | 71.25 [69.54, 73.02] | 0.85 [0.83, 0.86] | 3.01 [2.62, 3.42] | 3.24 [2.83, 3.64] |
| e4b_q4km_v11_v120 | 1.2.0-dev (build 13368; 7b923e60a) | cb90a0c7fc46 | 3.08 | 567 | 1269 | 67.59 [66.17, 69.19] | 0.83 [0.82, 0.84] | 3.61 [3.22, 4.05] | 3.79 [3.38, 4.23] |
| e4b_q4km_v120 | 1.2.0-dev (build 13368; 7b923e60a) | 82a735b9e9d4 | 3.07 | 587 | 1225 | 73.23 [71.87, 74.58] | 0.84 [0.83, 0.85] | 3.40 [2.99, 3.85] | 3.78 [3.27, 4.29] |
| e4b_q4km_v1_v120 | 1.2.0-dev (build 13368; 7b923e60a) | 7151ba533202 | 3.08 | 566 | 1178 | 67.91 [66.37, 69.47] | 0.83 [0.81, 0.85] | 3.57 [3.08, 4.09] | 3.77 [3.26, 4.26] |
| e4b_q4km_v2cpo_v120 | 1.2.0-dev (build 13368; 7b923e60a) | 062592e9d0d8 | 3.07 | 585 | 1224 | 67.73 [66.35, 69.40] | 0.83 [0.81, 0.84] | 3.71 [3.29, 4.17] | 3.87 [3.45, 4.32] |
| e4b_qat_v120 | 1.2.0-dev (build 13368; 7b923e60a) | 676c35070db6 | 2.91 | 547 | 1136 | 73.54 [72.25, 74.93] | 0.84 [0.83, 0.86] | 3.30 [2.87, 3.77] | 3.65 [3.16, 4.14] |
| g12b_qat_v120 | 1.2.0-dev (build 13368; 7b923e60a) | 93567e57a8fe | 6.84 | 1180 | 2503 | 77.37 [75.93, 78.73] | 0.86 [0.85, 0.87] | 2.78 [2.39, 3.19] | 3.31 [2.89, 3.73] |
| marian_ct2_cuda | CTranslate2 4.9 CUDA | n/a | 0.23 | 65 | 159 | 71.43 [68.99, 74.05] | 0.82 [0.81, 0.84] | 4.10 [3.55, 4.57] | 4.41 [3.86, 4.89] |

Deltas against the control on all three sets (positive = better). `mt_sermon_es_en` is diagnostic only.

### mt_sermon_en_es

| arm | chrF++ | COMET-22 | MetricX ref (lower better) | MetricX QE (lower better) |
|---|---|---|---|---|
| control_e4b_q4km_b9022 (control) | 72.87 [71.49, 74.24] | 0.84 [0.83, 0.85] | 3.41 [2.99, 3.87] | 3.74 [3.25, 4.24] |
| e2b_iq4xs_imatrix_v120 | 71.19 [69.43, 72.74] | 0.83 [0.82, 0.85] | 3.66 [3.24, 4.10] | 3.85 [3.39, 4.30] |
| e2b_iq4xs_v120 | 71.18 [69.82, 72.51] | 0.83 [0.82, 0.85] | 3.63 [3.20, 4.07] | 3.83 [3.35, 4.29] |
| e2b_q4km_imatrix_v120 | 70.99 [69.16, 72.81] | 0.83 [0.82, 0.84] | 3.70 [3.29, 4.13] | 3.87 [3.40, 4.34] |
| e2b_q4km_v120 | 70.80 [68.93, 72.65] | 0.83 [0.81, 0.84] | 3.74 [3.30, 4.20] | 3.97 [3.51, 4.42] |
| e2b_qat_v120 | 70.62 [69.02, 72.14] | 0.83 [0.82, 0.85] | 3.54 [3.18, 3.91] | 3.71 [3.33, 4.09] |
| e4b_iq4xs_imatrix_v120 | 74.13 [72.82, 75.36] | 0.84 [0.83, 0.86] | 3.29 [2.87, 3.71] | 3.67 [3.20, 4.09] |
| e4b_iq4xs_v120 | 73.06 [71.78, 74.19] | 0.84 [0.83, 0.86] | 3.30 [2.89, 3.72] | 3.64 [3.21, 4.06] |
| e4b_q4km_imatrix_v120 | 74.43 [72.79, 76.02] | 0.84 [0.83, 0.86] | 3.27 [2.82, 3.76] | 3.67 [3.17, 4.15] |
| e4b_q4km_spike_v120 | 71.25 [69.54, 73.02] | 0.85 [0.83, 0.86] | 3.01 [2.62, 3.42] | 3.24 [2.83, 3.64] |
| e4b_q4km_v11_v120 | 67.59 [66.17, 69.19] | 0.83 [0.82, 0.84] | 3.61 [3.22, 4.05] | 3.79 [3.38, 4.23] |
| e4b_q4km_v120 | 73.23 [71.87, 74.58] | 0.84 [0.83, 0.85] | 3.40 [2.99, 3.85] | 3.78 [3.27, 4.29] |
| e4b_q4km_v1_v120 | 67.91 [66.37, 69.47] | 0.83 [0.81, 0.85] | 3.57 [3.08, 4.09] | 3.77 [3.26, 4.26] |
| e4b_q4km_v2cpo_v120 | 67.73 [66.35, 69.40] | 0.83 [0.81, 0.84] | 3.71 [3.29, 4.17] | 3.87 [3.45, 4.32] |
| e4b_qat_v120 | 73.54 [72.25, 74.93] | 0.84 [0.83, 0.86] | 3.30 [2.87, 3.77] | 3.65 [3.16, 4.14] |
| g12b_qat_v120 | 77.37 [75.93, 78.73] | 0.86 [0.85, 0.87] | 2.78 [2.39, 3.19] | 3.31 [2.89, 3.73] |
| marian_ct2_cuda | 71.43 [68.99, 74.05] | 0.82 [0.81, 0.84] | 4.10 [3.55, 4.57] | 4.41 [3.86, 4.89] |

Delta against the control `control_e4b_q4km_b9022` (positive = better than control), 95% CI, Holm p.

| arm | chrF++ | COMET-22 | MetricX ref | MetricX QE |
|---|---|---|---|---|
| e2b_iq4xs_imatrix_v120 | -1.68 [-2.60, -0.82] p=0.005 | -0.01 [-0.01, +0.00] p=0.19 | -0.25 [-0.47, -0.11] p=0.005 | -0.11 [-0.35, +0.07] p=0.26 |
| e2b_iq4xs_v120 | -1.69 [-2.52, -0.86] p=0.005 | -0.01 [-0.01, -0.00] p=0.012 | -0.22 [-0.43, -0.05] p=0.012 | -0.09 [-0.33, +0.09] p=0.35 |
| e2b_q4km_imatrix_v120 | -1.88 [-2.93, -0.76] p=0.005 | -0.01 [-0.01, -0.00] p=0.005 | -0.29 [-0.47, -0.16] p=0.005 | -0.12 [-0.27, -0.01] p=0.03 |
| e2b_q4km_v120 | -2.07 [-3.02, -1.08] p=0.005 | -0.01 [-0.02, -0.01] p=0.005 | -0.33 [-0.63, -0.13] p=0.005 | -0.23 [-0.53, -0.01] p=0.037 |
| e2b_qat_v120 | -2.25 [-3.33, -1.07] p=0.01 | -0.00 [-0.01, +0.00] p=0.46 | -0.14 [-0.36, +0.06] p=0.46 | +0.03 [-0.22, +0.25] p=0.83 |
| e4b_iq4xs_imatrix_v120 | +1.26 [+0.49, +2.00] p=0.005 | +0.01 [+0.00, +0.01] p=0.048 | +0.12 [-0.06, +0.28] p=0.36 | +0.08 [-0.11, +0.25] p=0.43 |
| e4b_iq4xs_v120 | +0.19 [-0.60, +0.93] p=0.77 | +0.01 [+0.00, +0.01] p=0.06 | +0.11 [-0.08, +0.26] p=0.77 | +0.10 [-0.12, +0.28] p=0.77 |
| e4b_q4km_imatrix_v120 | +1.55 [+0.73, +2.48] p=0.005 | +0.01 [+0.00, +0.01] p=0.012 | +0.13 [+0.02, +0.23] p=0.044 | +0.07 [-0.07, +0.18] p=0.3 |
| e4b_q4km_spike_v120 | -1.62 [-2.51, -0.81] p=0.005 | +0.01 [+0.00, +0.02] p=0.064 | +0.39 [+0.23, +0.53] p=0.005 | +0.50 [+0.33, +0.65] p=0.005 |
| e4b_q4km_v11_v120 | -5.28 [-6.83, -3.90] p=0.005 | -0.01 [-0.02, -0.00] p=0.005 | -0.21 [-0.44, -0.01] p=0.084 | -0.04 [-0.31, +0.19] p=0.7 |
| e4b_q4km_v120 | +0.36 [+0.08, +0.64] p=0.03 | +0.00 [-0.00, +0.00] p=0.87 | +0.01 [-0.06, +0.07] p=0.87 | -0.04 [-0.11, +0.02] p=0.56 |
| e4b_q4km_v1_v120 | -4.96 [-6.06, -3.84] p=0.005 | -0.01 [-0.02, +0.00] p=0.25 | -0.16 [-0.51, +0.10] p=0.51 | -0.03 [-0.30, +0.19] p=0.81 |
| e4b_q4km_v2cpo_v120 | -5.14 [-6.59, -3.52] p=0.005 | -0.01 [-0.02, -0.00] p=0.005 | -0.30 [-0.52, -0.12] p=0.005 | -0.13 [-0.38, +0.07] p=0.24 |
| e4b_qat_v120 | +0.67 [+0.09, +1.34] p=0.099 | +0.01 [+0.00, +0.01] p=0.005 | +0.10 [-0.03, +0.23] p=0.25 | +0.09 [-0.14, +0.26] p=0.4 |
| g12b_qat_v120 | +4.50 [+3.22, +5.70] p=0.005 | +0.02 [+0.02, +0.03] p=0.005 | +0.62 [+0.47, +0.77] p=0.005 | +0.43 [+0.26, +0.60] p=0.005 |
| marian_ct2_cuda | -1.45 [-4.04, +1.01] p=0.29 | -0.01 [-0.02, -0.00] p=0.018 | -0.69 [-1.02, -0.39] p=0.005 | -0.67 [-0.92, -0.45] p=0.005 |

### mt_scripture

| arm | chrF++ | COMET-22 | MetricX ref (lower better) | MetricX QE (lower better) |
|---|---|---|---|---|
| control_e4b_q4km_b9022 (control) | 57.12 [55.24, 58.98] | 0.79 [0.77, 0.81] | 3.56 [3.07, 4.16] | 3.54 [3.08, 4.05] |
| e2b_iq4xs_imatrix_v120 | 53.37 [51.88, 54.99] | 0.78 [0.76, 0.80] | 3.83 [3.29, 4.43] | 3.63 [3.13, 4.19] |
| e2b_iq4xs_v120 | 53.42 [51.82, 55.25] | 0.77 [0.75, 0.79] | 3.90 [3.38, 4.47] | 3.67 [3.20, 4.19] |
| e2b_q4km_imatrix_v120 | 54.05 [52.51, 55.74] | 0.78 [0.76, 0.80] | 3.78 [3.30, 4.32] | 3.56 [3.14, 4.00] |
| e2b_q4km_v120 | 54.07 [52.60, 55.66] | 0.78 [0.76, 0.80] | 3.81 [3.26, 4.42] | 3.60 [3.14, 4.09] |
| e2b_qat_v120 | 52.82 [51.30, 54.58] | 0.78 [0.76, 0.80] | 3.91 [3.34, 4.51] | 3.57 [3.11, 4.05] |
| e4b_iq4xs_imatrix_v120 | 56.99 [55.26, 58.68] | 0.79 [0.77, 0.81] | 3.33 [2.89, 3.78] | 3.34 [2.93, 3.77] |
| e4b_iq4xs_v120 | 56.65 [54.98, 58.42] | 0.79 [0.77, 0.81] | 3.49 [3.01, 3.99] | 3.46 [3.04, 3.89] |
| e4b_q4km_imatrix_v120 | 56.76 [54.88, 58.66] | 0.79 [0.77, 0.81] | 3.33 [2.91, 3.81] | 3.36 [2.96, 3.78] |
| e4b_q4km_spike_v120 | 55.88 [54.05, 57.76] | 0.79 [0.77, 0.81] | 3.58 [3.07, 4.11] | 3.48 [3.00, 3.96] |
| e4b_q4km_v11_v120 | 56.97 [55.05, 58.78] | 0.78 [0.76, 0.80] | 4.14 [3.56, 4.77] | 4.07 [3.55, 4.61] |
| e4b_q4km_v120 | 57.23 [55.37, 59.09] | 0.79 [0.77, 0.81] | 3.56 [3.05, 4.13] | 3.54 [3.09, 4.03] |
| e4b_q4km_v1_v120 | 54.92 [52.68, 56.93] | 0.77 [0.75, 0.79] | 4.50 [4.01, 5.05] | 4.26 [3.84, 4.71] |
| e4b_q4km_v2cpo_v120 | 56.89 [54.79, 58.85] | 0.79 [0.77, 0.81] | 3.94 [3.33, 4.61] | 3.87 [3.28, 4.47] |
| e4b_qat_v120 | 55.80 [54.19, 57.43] | 0.79 [0.77, 0.81] | 3.52 [3.06, 4.01] | 3.48 [3.05, 3.92] |
| g12b_qat_v120 | 58.07 [56.16, 60.09] | 0.80 [0.78, 0.82] | 3.14 [2.70, 3.61] | 3.14 [2.79, 3.50] |
| marian_ct2_cuda | 63.57 [61.37, 65.63] | 0.80 [0.78, 0.82] | 3.57 [3.16, 3.98] | 3.88 [3.50, 4.27] |

Delta against the control `control_e4b_q4km_b9022` (positive = better than control), 95% CI, Holm p.

| arm | chrF++ | COMET-22 | MetricX ref | MetricX QE |
|---|---|---|---|---|
| e2b_iq4xs_imatrix_v120 | -3.75 [-4.71, -2.80] p=0.005 | -0.01 [-0.02, -0.01] p=0.005 | -0.27 [-0.52, -0.02] p=0.074 | -0.09 [-0.38, +0.16] p=0.51 |
| e2b_iq4xs_v120 | -3.70 [-4.62, -2.74] p=0.005 | -0.02 [-0.02, -0.01] p=0.005 | -0.34 [-0.59, -0.08] p=0.028 | -0.13 [-0.40, +0.14] p=0.32 |
| e2b_q4km_imatrix_v120 | -3.07 [-4.12, -2.09] p=0.005 | -0.01 [-0.02, -0.00] p=0.006 | -0.22 [-0.46, +0.05] p=0.23 | -0.02 [-0.26, +0.24] p=0.84 |
| e2b_q4km_v120 | -3.06 [-3.92, -2.21] p=0.005 | -0.01 [-0.02, -0.00] p=0.005 | -0.25 [-0.53, +0.00] p=0.11 | -0.06 [-0.30, +0.17] p=0.64 |
| e2b_qat_v120 | -4.30 [-5.52, -3.01] p=0.005 | -0.01 [-0.02, -0.01] p=0.005 | -0.35 [-0.67, -0.07] p=0.018 | -0.03 [-0.25, +0.20] p=0.81 |
| e4b_iq4xs_imatrix_v120 | -0.14 [-0.85, +0.54] p=1 | +0.00 [-0.01, +0.01] p=1 | +0.23 [+0.04, +0.45] p=0.12 | +0.19 [+0.01, +0.42] p=0.19 |
| e4b_iq4xs_v120 | -0.47 [-1.12, +0.15] p=0.65 | +0.00 [-0.00, +0.01] p=1 | +0.07 [-0.19, +0.35] p=1 | +0.07 [-0.16, +0.35] p=1 |
| e4b_q4km_imatrix_v120 | -0.36 [-1.23, +0.40] p=0.78 | +0.00 [-0.00, +0.01] p=0.61 | +0.23 [+0.07, +0.43] p=0.02 | +0.17 [-0.02, +0.40] p=0.34 |
| e4b_q4km_spike_v120 | -1.24 [-2.55, +0.08] p=0.31 | +0.00 [-0.00, +0.01] p=1 | -0.02 [-0.24, +0.21] p=1 | +0.06 [-0.18, +0.28] p=1 |
| e4b_q4km_v11_v120 | -0.15 [-1.20, +1.00] p=1 | -0.01 [-0.02, -0.00] p=0.13 | -0.58 [-0.89, -0.29] p=0.005 | -0.53 [-0.86, -0.24] p=0.005 |
| e4b_q4km_v120 | +0.10 [-0.09, +0.34] p=1 | +0.00 [-0.00, +0.00] p=1 | +0.00 [-0.09, +0.10] p=1 | +0.00 [-0.10, +0.09] p=1 |
| e4b_q4km_v1_v120 | -2.20 [-3.63, -0.82] p=0.005 | -0.02 [-0.03, -0.01] p=0.005 | -0.94 [-1.28, -0.63] p=0.005 | -0.72 [-1.02, -0.46] p=0.005 |
| e4b_q4km_v2cpo_v120 | -0.23 [-1.56, +1.07] p=1 | -0.00 [-0.01, +0.00] p=0.9 | -0.38 [-0.67, -0.12] p=0.02 | -0.33 [-0.62, -0.06] p=0.06 |
| e4b_qat_v120 | -1.32 [-2.18, -0.55] p=0.005 | -0.00 [-0.01, +0.00] p=1 | +0.04 [-0.16, +0.24] p=1 | +0.05 [-0.22, +0.34] p=1 |
| g12b_qat_v120 | +0.95 [-0.25, +2.04] p=0.22 | +0.01 [+0.00, +0.02] p=0.006 | +0.42 [+0.23, +0.63] p=0.005 | +0.40 [+0.19, +0.68] p=0.005 |
| marian_ct2_cuda | +6.45 [+4.89, +8.13] p=0.005 | +0.01 [-0.00, +0.03] p=0.15 | -0.01 [-0.32, +0.34] p=0.92 | -0.34 [-0.60, -0.06] p=0.069 |

### mt_sermon_es_en (diagnostic only)

| arm | chrF++ | COMET-22 | MetricX ref (lower better) | MetricX QE (lower better) |
|---|---|---|---|---|
| control_e4b_q4km_b9022 (control) | 65.64 [62.07, 70.23] | 0.86 [0.84, 0.87] | 2.79 [2.60, 2.99] | 2.89 [2.62, 3.20] |
| e2b_iq4xs_imatrix_v120 | 64.36 [60.95, 68.74] | 0.85 [0.84, 0.86] | 3.00 [2.75, 3.27] | 2.98 [2.66, 3.34] |
| e2b_iq4xs_v120 | 64.17 [60.80, 68.61] | 0.85 [0.84, 0.86] | 3.01 [2.75, 3.29] | 3.00 [2.68, 3.39] |
| e2b_q4km_imatrix_v120 | 63.92 [60.51, 68.46] | 0.85 [0.84, 0.87] | 3.00 [2.75, 3.27] | 2.98 [2.66, 3.34] |
| e2b_q4km_v120 | 63.90 [60.37, 68.73] | 0.85 [0.84, 0.86] | 3.12 [2.87, 3.39] | 3.06 [2.78, 3.38] |
| e2b_qat_v120 | 64.18 [61.00, 68.51] | 0.85 [0.83, 0.87] | 2.97 [2.67, 3.30] | 2.96 [2.63, 3.35] |
| e4b_iq4xs_imatrix_v120 | 65.96 [62.53, 70.57] | 0.86 [0.84, 0.87] | 2.84 [2.62, 3.07] | 2.95 [2.62, 3.32] |
| e4b_iq4xs_v120 | 65.92 [62.24, 70.65] | 0.86 [0.85, 0.87] | 2.84 [2.63, 3.08] | 2.95 [2.68, 3.29] |
| e4b_q4km_imatrix_v120 | 66.03 [62.60, 70.51] | 0.86 [0.84, 0.87] | 2.79 [2.61, 2.97] | 2.91 [2.63, 3.24] |
| e4b_q4km_spike_v120 | 64.46 [61.69, 68.57] | 0.85 [0.83, 0.87] | 2.96 [2.69, 3.30] | 2.91 [2.62, 3.27] |
| e4b_q4km_v11_v120 | 58.28 [53.91, 64.19] | 0.83 [0.81, 0.85] | 4.13 [3.57, 4.90] | 4.02 [3.45, 4.81] |
| e4b_q4km_v120 | 65.58 [62.10, 70.00] | 0.86 [0.84, 0.87] | 2.78 [2.60, 2.98] | 2.89 [2.62, 3.20] |
| e4b_q4km_v1_v120 | 61.54 [59.39, 65.08] | 0.85 [0.83, 0.86] | 3.44 [3.03, 3.92] | 3.38 [2.96, 3.88] |
| e4b_q4km_v2cpo_v120 | 60.47 [56.47, 66.02] | 0.84 [0.82, 0.86] | 3.70 [3.17, 4.41] | 3.61 [3.12, 4.30] |
| e4b_qat_v120 | 65.76 [62.50, 70.04] | 0.86 [0.84, 0.87] | 2.77 [2.55, 3.00] | 2.87 [2.57, 3.21] |
| g12b_qat_v120 | 66.08 [62.82, 70.28] | 0.86 [0.85, 0.87] | 2.78 [2.53, 3.05] | 2.84 [2.53, 3.14] |

Delta against the control `control_e4b_q4km_b9022` (positive = better than control), 95% CI, Holm p.

| arm | chrF++ | COMET-22 | MetricX ref | MetricX QE |
|---|---|---|---|---|
| e2b_iq4xs_imatrix_v120 | -1.28 [-2.52, -0.29] p=0.04 | -0.00 [-0.01, -0.00] p=0.096 | -0.22 [-0.43, -0.04] p=0.054 | -0.09 [-0.21, +0.00] p=0.096 |
| e2b_iq4xs_v120 | -1.46 [-2.55, -0.68] p=0.005 | -0.00 [-0.01, -0.00] p=0.039 | -0.22 [-0.45, -0.05] p=0.039 | -0.11 [-0.28, +0.00] p=0.064 |
| e2b_q4km_imatrix_v120 | -1.71 [-2.64, -0.91] p=0.005 | -0.00 [-0.01, -0.00] p=0.024 | -0.22 [-0.43, -0.04] p=0.024 | -0.09 [-0.23, +0.01] p=0.089 |
| e2b_q4km_v120 | -1.73 [-2.89, -0.43] p=0.022 | -0.01 [-0.01, -0.00] p=0.015 | -0.34 [-0.51, -0.19] p=0.005 | -0.17 [-0.24, -0.11] p=0.005 |
| e2b_qat_v120 | -1.45 [-2.77, -0.54] p=0.005 | -0.00 [-0.01, -0.00] p=0.018 | -0.19 [-0.42, -0.01] p=0.068 | -0.07 [-0.23, +0.04] p=0.23 |
| e4b_iq4xs_imatrix_v120 | +0.33 [-0.11, +0.90] p=0.4 | +0.00 [+0.00, +0.00] p=0.01 | -0.05 [-0.16, +0.04] p=0.4 | -0.06 [-0.13, -0.00] p=0.16 |
| e4b_iq4xs_v120 | +0.28 [-0.02, +0.74] p=0.24 | +0.00 [+0.00, +0.00] p=0.19 | -0.06 [-0.13, +0.00] p=0.24 | -0.06 [-0.14, +0.01] p=0.24 |
| e4b_q4km_imatrix_v120 | +0.39 [+0.04, +0.70] p=0.17 | +0.00 [-0.00, +0.00] p=0.56 | -0.00 [-0.08, +0.09] p=1 | -0.02 [-0.09, +0.05] p=1 |
| e4b_q4km_spike_v120 | -1.18 [-2.89, +0.11] p=0.23 | -0.00 [-0.01, -0.00] p=0.096 | -0.18 [-0.40, -0.03] p=0.085 | -0.02 [-0.20, +0.09] p=0.82 |
| e4b_q4km_v11_v120 | -7.35 [-9.53, -5.47] p=0.005 | -0.02 [-0.03, -0.02] p=0.005 | -1.35 [-1.99, -0.90] p=0.005 | -1.13 [-1.76, -0.72] p=0.005 |
| e4b_q4km_v120 | -0.06 [-0.25, +0.07] p=1 | -0.00 [-0.00, +0.00] p=1 | +0.00 [-0.01, +0.02] p=1 | -0.00 [-0.01, +0.01] p=1 |
| e4b_q4km_v1_v120 | -4.09 [-6.58, -2.04] p=0.005 | -0.01 [-0.02, -0.01] p=0.005 | -0.65 [-1.06, -0.31] p=0.005 | -0.49 [-0.81, -0.25] p=0.005 |
| e4b_q4km_v2cpo_v120 | -5.17 [-7.54, -3.30] p=0.005 | -0.02 [-0.03, -0.01] p=0.005 | -0.92 [-1.45, -0.53] p=0.005 | -0.72 [-1.24, -0.39] p=0.005 |
| e4b_qat_v120 | +0.13 [-0.36, +0.58] p=1 | +0.00 [-0.00, +0.00] p=0.28 | +0.02 [-0.06, +0.08] p=1 | +0.02 [-0.04, +0.07] p=1 |
| g12b_qat_v120 | +0.44 [-0.38, +1.18] p=0.99 | +0.00 [-0.00, +0.01] p=0.99 | +0.01 [-0.16, +0.16] p=1 | +0.05 [-0.08, +0.14] p=1 |

Pairs on the same build, against `e4b_q4km_v120` (same GGUF as the control, on 1.2.0).
These isolate the quantisation, imatrix and fine-tune effects from the build effect.

`mt_sermon_en_es`:

| arm vs e4b_q4km_v120 | chrF++ | COMET-22 | MetricX ref | MetricX QE |
|---|---|---|---|---|
| e4b_iq4xs_v120 | -0.17 [-0.82, +0.39] p=0.62 | +0.01 [+0.00, +0.01] p=0.072 | +0.10 [-0.09, +0.26] p=0.62 | +0.14 [-0.08, +0.33] p=0.6 |
| e4b_q4km_imatrix_v120 | +1.19 [+0.33, +2.10] p=0.016 | +0.01 [+0.00, +0.01] p=0.066 | +0.12 [-0.00, +0.24] p=0.12 | +0.11 [-0.01, +0.22] p=0.12 |
| e4b_iq4xs_imatrix_v120 | +0.90 [+0.15, +1.70] p=0.056 | +0.01 [+0.00, +0.01] p=0.069 | +0.11 [-0.10, +0.30] p=0.44 | +0.11 [-0.07, +0.29] p=0.44 |
| e4b_qat_v120 | +0.31 [-0.29, +1.01] p=0.67 | +0.00 [+0.00, +0.01] p=0.068 | +0.10 [-0.06, +0.24] p=0.67 | +0.13 [-0.08, +0.32] p=0.67 |
| e4b_q4km_v1_v120 | -5.32 [-6.43, -4.17] p=0.004 | -0.01 [-0.02, +0.00] p=0.21 | -0.17 [-0.51, +0.07] p=0.39 | +0.01 [-0.24, +0.20] p=0.91 |
| e4b_q4km_v11_v120 | -5.64 [-7.21, -4.28] p=0.004 | -0.01 [-0.02, -0.00] p=0.004 | -0.21 [-0.41, -0.03] p=0.04 | -0.00 [-0.25, +0.21] p=0.93 |
| e4b_q4km_v2cpo_v120 | -5.50 [-6.94, -3.86] p=0.004 | -0.01 [-0.02, -0.00] p=0.008 | -0.31 [-0.54, -0.13] p=0.004 | -0.09 [-0.32, +0.11] p=0.4 |
| e4b_q4km_spike_v120 | -1.98 [-2.95, -1.05] p=0.004 | +0.01 [-0.00, +0.02] p=0.056 | +0.39 [+0.23, +0.52] p=0.004 | +0.54 [+0.37, +0.69] p=0.004 |

`mt_scripture`:

| arm vs e4b_q4km_v120 | chrF++ | COMET-22 | MetricX ref | MetricX QE |
|---|---|---|---|---|
| e4b_iq4xs_v120 | -0.58 [-1.24, +0.06] p=0.3 | +0.00 [-0.00, +0.00] p=1 | +0.06 [-0.17, +0.32] p=1 | +0.07 [-0.14, +0.30] p=1 |
| e4b_q4km_imatrix_v120 | -0.46 [-1.40, +0.36] p=0.3 | +0.00 [-0.00, +0.01] p=0.3 | +0.23 [+0.06, +0.41] p=0.008 | +0.17 [+0.00, +0.37] p=0.15 |
| e4b_iq4xs_imatrix_v120 | -0.24 [-0.99, +0.46] p=1 | +0.00 [-0.01, +0.01] p=1 | +0.23 [+0.06, +0.43] p=0.024 | +0.19 [+0.03, +0.39] p=0.054 |
| e4b_qat_v120 | -1.42 [-2.34, -0.69] p=0.004 | -0.00 [-0.01, +0.00] p=1 | +0.04 [-0.16, +0.23] p=1 | +0.05 [-0.20, +0.31] p=1 |
| e4b_q4km_v1_v120 | -2.30 [-3.78, -0.93] p=0.004 | -0.02 [-0.03, -0.01] p=0.004 | -0.95 [-1.31, -0.62] p=0.004 | -0.72 [-1.03, -0.44] p=0.004 |
| e4b_q4km_v11_v120 | -0.26 [-1.38, +0.90] p=0.66 | -0.01 [-0.02, -0.00] p=0.046 | -0.58 [-0.91, -0.29] p=0.004 | -0.53 [-0.86, -0.25] p=0.004 |
| e4b_q4km_v2cpo_v120 | -0.33 [-1.81, +1.02] p=0.64 | -0.00 [-0.01, +0.00] p=0.53 | -0.38 [-0.70, -0.10] p=0.028 | -0.33 [-0.64, -0.05] p=0.054 |
| e4b_q4km_spike_v120 | -1.34 [-2.67, +0.00] p=0.21 | +0.00 [-0.00, +0.00] p=1 | -0.02 [-0.28, +0.23] p=1 | +0.06 [-0.21, +0.30] p=1 |

## Term accuracy (Wilson 95 % CI)

The term items include an ambiguity set (`a-` ids: a word with two valid senses, for example
James as Jacobo or Santiago). Unsure matches were decided by hydrogen. No arm had an unsure item left.

### Smoke subset (129 items, every arm)

| arm | accuracy (Wilson 95 % CI) | en-es only | es-en only | delta vs control (pp) | McNemar p | unsure left |
|---|---|---|---|---|---|---|
| control_e4b_q4km_b9022 | 93.8 % [88.2, 96.8] (121/129) | 94.2 % (65/69) | 93.3 % (56/60) | - | - | 0 |
| e2b_iq4xs_imatrix_v120 | 93.8 % [88.2, 96.8] (121/129) | 95.7 % (66/69) | 91.7 % (55/60) | +0.0 | 1 | 0 |
| e2b_iq4xs_v120 | 91.5 % [85.4, 95.2] (118/129) | 91.3 % (63/69) | 91.7 % (55/60) | -2.3 | 0.38 | 0 |
| e2b_q4km_imatrix_v120 | 92.2 % [86.3, 95.7] (119/129) | 92.8 % (64/69) | 91.7 % (55/60) | -1.6 | 0.62 | 0 |
| e2b_q4km_v120 | 91.5 % [85.4, 95.2] (118/129) | 92.8 % (64/69) | 90.0 % (54/60) | -2.3 | 0.38 | 0 |
| e2b_qat_v120 | 91.5 % [85.4, 95.2] (118/129) | 89.9 % (62/69) | 93.3 % (56/60) | -2.3 | 0.38 | 0 |
| e4b_iq4xs_imatrix_v120 | 94.6 % [89.2, 97.3] (122/129) | 95.7 % (66/69) | 93.3 % (56/60) | +0.8 | 1 | 0 |
| e4b_iq4xs_v120 | 95.3 % [90.2, 97.9] (123/129) | 95.7 % (66/69) | 95.0 % (57/60) | +1.6 | 0.5 | 0 |
| e4b_q4km_imatrix_v120 | 94.6 % [89.2, 97.3] (122/129) | 95.7 % (66/69) | 93.3 % (56/60) | +0.8 | 1 | 0 |
| e4b_q4km_spike_v120 | 97.7 % [93.4, 99.2] (126/129) | 97.1 % (67/69) | 98.3 % (59/60) | +3.9 | 0.18 | 0 |
| e4b_q4km_v11_v120 | 85.3 % [78.1, 90.4] (110/129) | 91.3 % (63/69) | 78.3 % (47/60) | -8.5 | 0.035 | 0 |
| e4b_q4km_v120 | 93.8 % [88.2, 96.8] (121/129) | 94.2 % (65/69) | 93.3 % (56/60) | +0.0 | 1 | 0 |
| e4b_q4km_v1_v120 | 93.0 % [87.3, 96.3] (120/129) | 97.1 % (67/69) | 88.3 % (53/60) | -0.8 | 1 | 0 |
| e4b_q4km_v2cpo_v120 | 91.5 % [85.4, 95.2] (118/129) | 94.2 % (65/69) | 88.3 % (53/60) | -2.3 | 0.63 | 0 |
| e4b_qat_v120 | 93.8 % [88.2, 96.8] (121/129) | 94.2 % (65/69) | 93.3 % (56/60) | +0.0 | 1 | 0 |
| g12b_qat_v120 | 96.1 % [91.2, 98.3] (124/129) | 98.6 % (68/69) | 93.3 % (56/60) | +2.3 | 0.45 | 0 |
| marian_ct2_cuda | 98.6 % [92.2, 99.7] (68/69) | 98.6 % (68/69) | - | +4.3 | 0.38 | 0 |

By class (smoke):

| arm | book | doctrine | name | office | other | place | sacrament |
|---|---|---|---|---|---|---|---|
| control_e4b_q4km_b9022 | 87 % (n=23) | 100 % (n=20) | 100 % (n=17) | 92 % (n=26) | 96 % (n=23) | 100 % (n=9) | 82 % (n=11) |
| e2b_iq4xs_imatrix_v120 | 87 % (n=23) | 95 % (n=20) | 94 % (n=17) | 96 % (n=26) | 96 % (n=23) | 100 % (n=9) | 91 % (n=11) |
| e2b_iq4xs_v120 | 83 % (n=23) | 95 % (n=20) | 94 % (n=17) | 96 % (n=26) | 91 % (n=23) | 100 % (n=9) | 82 % (n=11) |
| e2b_q4km_imatrix_v120 | 83 % (n=23) | 95 % (n=20) | 94 % (n=17) | 96 % (n=26) | 96 % (n=23) | 100 % (n=9) | 82 % (n=11) |
| e2b_q4km_v120 | 87 % (n=23) | 85 % (n=20) | 94 % (n=17) | 96 % (n=26) | 96 % (n=23) | 100 % (n=9) | 82 % (n=11) |
| e2b_qat_v120 | 87 % (n=23) | 100 % (n=20) | 88 % (n=17) | 96 % (n=26) | 87 % (n=23) | 100 % (n=9) | 82 % (n=11) |
| e4b_iq4xs_imatrix_v120 | 87 % (n=23) | 100 % (n=20) | 100 % (n=17) | 96 % (n=26) | 96 % (n=23) | 100 % (n=9) | 82 % (n=11) |
| e4b_iq4xs_v120 | 87 % (n=23) | 100 % (n=20) | 100 % (n=17) | 96 % (n=26) | 100 % (n=23) | 100 % (n=9) | 82 % (n=11) |
| e4b_q4km_imatrix_v120 | 87 % (n=23) | 100 % (n=20) | 100 % (n=17) | 96 % (n=26) | 96 % (n=23) | 100 % (n=9) | 82 % (n=11) |
| e4b_q4km_spike_v120 | 100 % (n=23) | 100 % (n=20) | 88 % (n=17) | 96 % (n=26) | 100 % (n=23) | 100 % (n=9) | 100 % (n=11) |
| e4b_q4km_v11_v120 | 96 % (n=23) | 75 % (n=20) | 76 % (n=17) | 85 % (n=26) | 96 % (n=23) | 89 % (n=9) | 73 % (n=11) |
| e4b_q4km_v120 | 87 % (n=23) | 100 % (n=20) | 100 % (n=17) | 92 % (n=26) | 96 % (n=23) | 100 % (n=9) | 82 % (n=11) |
| e4b_q4km_v1_v120 | 100 % (n=23) | 90 % (n=20) | 94 % (n=17) | 85 % (n=26) | 100 % (n=23) | 100 % (n=9) | 82 % (n=11) |
| e4b_q4km_v2cpo_v120 | 100 % (n=23) | 90 % (n=20) | 76 % (n=17) | 85 % (n=26) | 100 % (n=23) | 100 % (n=9) | 91 % (n=11) |
| e4b_qat_v120 | 87 % (n=23) | 100 % (n=20) | 94 % (n=17) | 96 % (n=26) | 96 % (n=23) | 100 % (n=9) | 82 % (n=11) |
| g12b_qat_v120 | 96 % (n=23) | 95 % (n=20) | 94 % (n=17) | 96 % (n=26) | 96 % (n=23) | 100 % (n=9) | 100 % (n=11) |
| marian_ct2_cuda | 92 % (n=12) | 100 % (n=11) | 100 % (n=9) | 100 % (n=14) | 100 % (n=12) | 100 % (n=5) | 100 % (n=6) |

Term items and ambiguity items (smoke):

| arm | term items | ambiguity items |
|---|---|---|
| control_e4b_q4km_b9022 | 98.7 % [93.2, 99.8] (78/79) | 86.0 % [73.8, 93.0] (43/50) |
| e2b_iq4xs_imatrix_v120 | 98.7 % [93.2, 99.8] (78/79) | 86.0 % [73.8, 93.0] (43/50) |
| e2b_iq4xs_v120 | 97.5 % [91.2, 99.3] (77/79) | 82.0 % [69.2, 90.2] (41/50) |
| e2b_q4km_imatrix_v120 | 98.7 % [93.2, 99.8] (78/79) | 82.0 % [69.2, 90.2] (41/50) |
| e2b_q4km_v120 | 97.5 % [91.2, 99.3] (77/79) | 82.0 % [69.2, 90.2] (41/50) |
| e2b_qat_v120 | 94.9 % [87.7, 98.0] (75/79) | 86.0 % [73.8, 93.0] (43/50) |
| e4b_iq4xs_imatrix_v120 | 98.7 % [93.2, 99.8] (78/79) | 88.0 % [76.2, 94.4] (44/50) |
| e4b_iq4xs_v120 | 100.0 % [95.4, 100.0] (79/79) | 88.0 % [76.2, 94.4] (44/50) |
| e4b_q4km_imatrix_v120 | 98.7 % [93.2, 99.8] (78/79) | 88.0 % [76.2, 94.4] (44/50) |
| e4b_q4km_spike_v120 | 98.7 % [93.2, 99.8] (78/79) | 96.0 % [86.5, 98.9] (48/50) |
| e4b_q4km_v11_v120 | 89.9 % [81.3, 94.8] (71/79) | 78.0 % [64.8, 87.2] (39/50) |
| e4b_q4km_v120 | 98.7 % [93.2, 99.8] (78/79) | 86.0 % [73.8, 93.0] (43/50) |
| e4b_q4km_v1_v120 | 96.2 % [89.4, 98.7] (76/79) | 88.0 % [76.2, 94.4] (44/50) |
| e4b_q4km_v2cpo_v120 | 94.9 % [87.7, 98.0] (75/79) | 86.0 % [73.8, 93.0] (43/50) |
| e4b_qat_v120 | 97.5 % [91.2, 99.3] (77/79) | 88.0 % [76.2, 94.4] (44/50) |
| g12b_qat_v120 | 97.5 % [91.2, 99.3] (77/79) | 94.0 % [83.8, 97.9] (47/50) |
| marian_ct2_cuda | 97.6 % [87.4, 99.6] (40/41) | 100.0 % [87.9, 100.0] (28/28) |

### Full set

| arm | accuracy (Wilson 95 % CI) | en-es only | es-en only | delta vs control (pp) | McNemar p | unsure left |
|---|---|---|---|---|---|---|
| control_e4b_q4km_b9022 | 93.7 % [92.6, 94.7] (2056/2194) | 92.5 % (1021/1104) | 95.0 % (1035/1090) | - | - | 0 |
| e4b_q4km_imatrix_v120 | 94.4 % [93.4, 95.3] (2071/2194) | 93.6 % (1033/1104) | 95.2 % (1038/1090) | +0.7 | 0.011 | 0 |
| e4b_q4km_spike_v120 | 93.4 % [92.3, 94.4] (2050/2194) | 91.2 % (1007/1104) | 95.7 % (1043/1090) | -0.3 | 0.65 | 0 |
| e4b_q4km_v1_v120 | 90.1 % [88.7, 91.2] (1976/2194) | 88.7 % (979/1104) | 91.5 % (997/1090) | -3.6 | 2.7e-09 | 0 |
| g12b_qat_v120 | 94.4 % [93.4, 95.3] (2071/2194) | 94.0 % (1038/1104) | 94.8 % (1033/1090) | +0.7 | 0.1 | 0 |
| marian_ct2_cuda | 91.5 % [89.7, 93.0] (1010/1104) | 91.5 % (1010/1104) | - | -1.0 | 0.23 | 0 |

By class (full):

| arm | book | doctrine | name | office | other | place | sacrament |
|---|---|---|---|---|---|---|---|
| control_e4b_q4km_b9022 | 87 % (n=222) | 99 % (n=464) | 88 % (n=390) | 87 % (n=115) | 97 % (n=745) | 100 % (n=66) | 91 % (n=192) |
| e4b_q4km_imatrix_v120 | 87 % (n=222) | 99 % (n=464) | 89 % (n=390) | 91 % (n=115) | 97 % (n=745) | 100 % (n=66) | 92 % (n=192) |
| e4b_q4km_spike_v120 | 97 % (n=222) | 98 % (n=464) | 81 % (n=390) | 92 % (n=115) | 96 % (n=745) | 100 % (n=66) | 94 % (n=192) |
| e4b_q4km_v1_v120 | 94 % (n=222) | 94 % (n=464) | 84 % (n=390) | 86 % (n=115) | 90 % (n=745) | 100 % (n=66) | 89 % (n=192) |
| g12b_qat_v120 | 91 % (n=222) | 98 % (n=464) | 88 % (n=390) | 88 % (n=115) | 97 % (n=745) | 100 % (n=66) | 95 % (n=192) |
| marian_ct2_cuda | 90 % (n=111) | 100 % (n=235) | 82 % (n=193) | 100 % (n=58) | 88 % (n=376) | 100 % (n=33) | 98 % (n=98) |

Term items and ambiguity items (full):

| arm | term items | ambiguity items |
|---|---|---|
| control_e4b_q4km_b9022 | 97.5 % [95.7, 98.6] (468/480) | 92.6 % [91.3, 93.8] (1588/1714) |
| e4b_q4km_imatrix_v120 | 98.5 % [97.0, 99.3] (473/480) | 93.2 % [91.9, 94.3] (1598/1714) |
| e4b_q4km_spike_v120 | 99.0 % [97.6, 99.6] (475/480) | 91.9 % [90.5, 93.1] (1575/1714) |
| e4b_q4km_v1_v120 | 94.6 % [92.2, 96.3] (454/480) | 88.8 % [87.2, 90.2] (1522/1714) |
| g12b_qat_v120 | 97.3 % [95.4, 98.4] (467/480) | 93.6 % [92.3, 94.6] (1604/1714) |
| marian_ct2_cuda | 97.6 % [94.8, 98.9] (241/247) | 89.7 % [87.5, 91.6] (769/857) |

### Is the term suite too easy?

No. The pilot system scored 150/150, but the real arms do not.

- Smoke: accuracy is 85.3 % to 97.7 % for the LLM arms. **The weakest arm scores 85.3 % (v1.1), far below 98 %.**
  The control scores 93.8 %. Only the best arm (spike, 97.7 %) and Marian on its en-es half (98.6 %) are near 98 %.
- Full set: the weakest tested arm (v1) scores 90.1 %, the control 93.7 %, the best arms 94.4 %.
- The plain term items are nearly saturated (95 to 100 % on the smoke subset, 89.9 % for v1.1; 95 to 99 % in the full set).
  The spread is in the ambiguity items: 78 to 96 % (smoke) and 88.8 to 93.6 % (full).
- In the full set 1850 of 2194 items are passed by all 6 arms, 35 are failed by all 6, and 309 split the arms.
  All 35 all-fail items are ambiguity items: 26 are the class `name` (the word James must become Jacobo) and 9 are class `other`
  (for example the `Lord` ambiguity items). They are the same known Jacobo/Santiago failure as in the old canary.
  The terms that most often fail across the six arms are James (224 arm-failures), Lord (79), gospel (61), Jacobo (60),
  anciano (57), breaking of bread (51) and Santiago (50).
- Classes that discriminate (full set): `name` (81 to 89 %), `book` (87 to 97 %), `office` (86 to 100 %) and `sacrament` (89 to 98 %).
  `doctrine`, `other` and `place` are 94 to 100 % for every arm except v1 (`other` 90 %) and Marian (`other` 88 %).
- The 35 all-fail items give no information between arms. A reviewer should check whether they are item errors or true model failures before the suite gates anything.
- The smoke subset has only 129 items: 12 pp of accuracy are about 15 items. It cannot see a 2 pp class regression. Use the full set for any gate.

## Judges (pairwise, hydrogen and neon-high, 200 segments of `mt_sermon_en_es`)

Win rate of the arm against the control, ties as half. Guardrail: lower bound >= 0.45 (DESIGN.md).

| comparison | judge | win rate (95 % CI) | wins / losses / tied | guardrail |
|---|---|---|---|---|
| a_pin_jump | hydrogen | 0.496 [0.470, 0.522] | 16 / 17 / 167 | pass |
| a_pin_jump | neon-high | 0.502 [0.465, 0.542] | 17 / 16 / 167 | pass |
| b_best_e4b | hydrogen | 0.526 [0.490, 0.571] | 83 / 70 / 47 | pass |
| b_best_e4b | neon-high | 0.559 [0.510, 0.621] | 89 / 64 / 47 | pass |
| c_12b_qat | hydrogen | 0.714 [0.657, 0.768] | 120 / 33 / 47 | pass |
| c_12b_qat | neon-high | 0.733 [0.679, 0.784] | 128 / 34 / 38 | pass |
| d_v2cpo | hydrogen | 0.365 [0.312, 0.418] | 46 / 104 / 50 | FAIL |
| d_v2cpo | neon-high | 0.396 [0.327, 0.466] | 56 / 98 / 46 | FAIL |

- a: the same model on 1.2.0 against 9022. 167 of 200 segments were tied for both judges (215 of 269 outputs are string-identical). Both judges: no preference.
- b: the best E4B-class arm by MetricX (`e4b_q4km_spike_v120`). Both judges prefer it a little (0.526 and 0.559). Neon-high crosses the promotion line (> 0.5); hydrogen does not.
- c: 12B QAT is preferred by both judges (0.714 and 0.733).
- d: v2-cpo is **worse** than the control for both judges (0.365 and 0.396) and fails the guardrail for both.

## Pilot statistics and set size

SD of the per-segment MetricX-XL ref delta (arm minus control) and the smallest effect that the current sets detect
(alpha 0.05, power 0.8; `evals.stats.min_detectable_effect`). "Clustered" uses the width of the sermon-cluster bootstrap CI.

| arm | set | n | sermons | SD of MetricX delta | MDE (iid) | MDE (clustered) | design effect |
|---|---|---|---|---|---|---|---|
| mean of 16 arms | sermon_en_es | 269 | 12 | 1.58 | 0.27 | 0.27 | 1.0 |
| mean of 16 arms | scripture | 200 | 21 | 1.75 | 0.35 | 0.35 | 1.0 |
| mean of 15 arms | sermon_es_en | 200 | 13 | 1.29 | 0.26 | 0.29 | 1.2 |

- The SD depends on the arm pair: 0.59 to 2.25 (sermon en-es), 0.87 to 2.58 (scripture), 0.09 to 3.29 (es-en). The table shows the mean.
- Mean MDE is 0.27 MetricX points (sermon en-es) and 0.35 (scripture). The DESIGN.md non-inferiority margin is +0.3. So the sermon set
  can only just resolve the margin, and the scripture set cannot. For arms with a larger SD the MDE is up to 0.45 (sermon) and 0.47 (scripture).
- The design effect is about 1.0: the paired deltas are not correlated inside a sermon. The cluster count (12, 21, 13) is the limit, not the segment count.
- **The sets need to grow.** To resolve 0.15 MetricX points (half the margin), MDE scales with 1/sqrt(n): the sermon set needs about 3 times more segments (about 870)
  and the scripture set about 5 times more (about 1100). To resolve the 0.3 margin itself, the scripture set needs about 270 segments or more.
  The sermon set also needs at least 25 sermons (DESIGN.md target) to make the cluster bootstrap reliable.
  Segment growth without new sermons does not fix the 12-cluster limit.

## Quality against latency

| arm | p50 (ms) | MetricX ref (sermon en-es) | VRAM (GB) | on the frontier |
|---|---|---|---|---|
| marian_ct2_cuda | 65 | 4.10 | 0.23 | yes |
| e2b_qat_v120 | 303 | 3.54 | 1.53 | yes |
| e2b_iq4xs_v120 | 317 | 3.63 | 1.49 |  |
| e2b_q4km_v120 | 328 | 3.74 | 1.60 |  |
| e2b_iq4xs_imatrix_v120 | 329 | 3.66 | 1.49 |  |
| e2b_q4km_imatrix_v120 | 334 | 3.70 | 1.60 |  |
| e4b_iq4xs_imatrix_v120 | 531 | 3.29 | 2.83 | yes |
| e4b_qat_v120 | 547 | 3.30 | 2.91 |  |
| e4b_q4km_v1_v120 | 566 | 3.57 | 3.08 |  |
| e4b_q4km_v11_v120 | 567 | 3.61 | 3.08 |  |
| e4b_iq4xs_v120 | 567 | 3.30 | 2.85 |  |
| e4b_q4km_spike_v120 | 580 | 3.01 | 3.07 | yes |
| e4b_q4km_imatrix_v120 | 584 | 3.27 | 3.08 |  |
| e4b_q4km_v2cpo_v120 | 585 | 3.71 | 3.07 |  |
| e4b_q4km_v120 | 587 | 3.40 | 3.07 |  |
| control_e4b_q4km_b9022 | 612 | 3.41 | 3.51 |  |
| g12b_qat_v120 | 1180 | 2.78 | 6.84 | yes |

Plot: `rebaseline_20261216_pareto.png` (MetricX ref against p50 latency, dot size = VRAM).

- By point estimate the frontier is Marian CT2, E2B QAT, E4B IQ4_XS imatrix, spike and 12B QAT. The control and E4B Q4_K_M on 1.2.0 are not on it.
- The frontier points are not separated by their CIs inside the E4B class: IQ4_XS imatrix, QAT, IQ4_XS, Q4_K_M and Q4_K_M imatrix
  are all within 0.15 MetricX points of each other (CI width about 0.8).
- Marian is the fastest (p50 65 ms) and the smallest (0.23 GB), and it is 0.69 MetricX points worse than the control (CI -1.02 to -0.39).
  It is the preview engine; this row is a reference, not a finals option.
- 12B QAT costs 1.93 times the control p50 (1180 against 612 ms) and 6.8 GB VRAM for 0.62 MetricX points (CI +0.47 to +0.77) and a 0.71 to 0.73 judge win rate.

## What the old canary said and what Eval v2 says

Old evidence is quoted from `docs/cuda_latency_proposal.md` (row "IQ4_XS / imatrix GGUF"), `docs/backlog.md` (v2-cpo)
and `docs/evaluation/push_20261216/runtime_pin_20261216.md`. Only numbers are given; the decisions stay as they are.

| Decision | Old canary (8 sentences, substring) | Eval v2 (this report) |
| --- | --- | --- |
| IQ4_XS rejected, "stay Q4_K_M" | Canary 7/8 fell to 5/8 | Same build, E4B IQ4_XS against Q4_K_M: sermon MetricX ref +0.10 [-0.09, +0.26], chrF -0.17 [-0.82, +0.39], COMET +0.01 [+0.00, +0.01]; scripture MetricX +0.06 [-0.17, +0.32]. No metric differs significantly. Terms (smoke) 95.3 % against 93.8 %, not significant. Latency p50 567 against 587 ms, VRAM 2.85 against 3.07 GB. |
| imatrix did not rescue it | Canary 6/8 | E4B Q4_K_M imatrix against plain Q4_K_M: sermon chrF +1.19 [+0.33, +2.10] (p 0.016), MetricX ref +0.12 [-0.00, +0.24]; scripture MetricX ref +0.23 [+0.06, +0.41] (p 0.008). Terms (full) 94.4 % against 93.7 % for the control (McNemar p 0.011). Latency unchanged (584 against 587 ms). |
| v2-cpo "parity with stock E4B on COMET-22", Jacobo canary still failing | Canary misses Jacobo; COMET-22 parity | COMET-22 -0.01 [-0.02, -0.00] (p 0.008 against the same-build E4B). MetricX ref -0.31 [-0.54, -0.13] (sermon) and -0.38 [-0.70, -0.10] (scripture). chrF -5.5 on sermons. Both judges prefer the control (0.365, 0.396); guardrail fails. The Jacobo item fails for all 6 arms with full terms, stock model included. |
| Pin jump 9022 to 1.2.0 (runtime pin note: 113/125 identical) | Canary 7/8 on both | 215 of 269 sermon outputs identical. chrF +0.36 [+0.08, +0.64] (p 0.024); MetricX, COMET, QE no difference. Judges: 0.496 and 0.502, 167 of 200 tied. Latency p50 587 against 612 ms (-4 %), p95 1225 against 1294 ms, VRAM -0.44 GB. |
| QAT arms (runtime pin note: canary 6/8 for E4B, E2B, 12B) | 6/8 | E4B QAT is not different from Q4_K_M on MetricX (+0.04 [-0.16, +0.23] scripture, +0.10 [-0.06, +0.24] sermon) and COMET is +0.01 (p 0.068); chrF is -1.4 on scripture. 12B QAT is the best LLM arm on all four metrics on both sets (see the judge section). |
| v1, v1.1 (older SFT) | Parity with stock reported | v1 and v1.1 are significantly worse: MetricX ref -0.95 [-1.31, -0.62] (v1) and -0.58 [-0.89, -0.29] (v1.1) on scripture; chrF about -5 on sermons; term accuracy 90.1 % (v1, full) and 85.3 % (v1.1, smoke, p 0.035). |
| spike (SFT smoke test; failed canary parity 6/8) | 6/8, failed | Best E4B-class arm by MetricX: ref +0.39 [+0.23, +0.52], QE +0.54 [+0.37, +0.69] on sermons; no difference on scripture (-0.02). chrF -1.98 [-2.95, -1.05] on sermons. Judges 0.526 and 0.559. Terms 97.7 % (smoke) and 93.4 % (full, -0.3 pp). The metrics disagree (chrF down, MetricX up), so this is not a win by DESIGN rule 5. |

What the numbers show:

- The 8-sentence canary ranks the arms differently from Eval v2 for IQ4_XS, imatrix, spike and the QAT arms.
- Several old rejections (IQ4_XS, imatrix) rest on a 1 to 2 sentence canary change. Eval v2 finds no significant quality loss
  for IQ4_XS and a small gain for imatrix. This report does not change a default. A default change needs the full gate (XCOMET-XL and CometKiwi are missing) and the `release` tier.
- The old "parity" of v2-cpo does not hold on MetricX or on the judges.
- Spike was dropped on one canary sentence but is the best E4B-class arm on MetricX and the judges. Its decontamination against the dev sermons was not re-checked here.

## Assumptions and open items

- The control is the 9022 production build. The same model on 1.2.0 is an arm; the pin jump is judged as comparison a.
- Marian was scored on the en-es sets only, with the production CT2 int8_float16 setting on CUDA.
- Term items of the `test` split were never generated or scored.
- Full-set terms were generated for 5 LLM arms and Marian, not for all arms.
- XCOMET-XL and CometKiwi-XL: gated. Needs a Hugging Face token (see the metric self-test).
- The VRAM column is from the first run of each arm; the baseline is the idle GPU use before the server starts.
