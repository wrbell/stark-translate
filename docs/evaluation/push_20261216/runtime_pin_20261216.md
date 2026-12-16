# Runtime pin, flash attention and Gemma 4 QAT: first pass (2026-12-16)

State: latency and identity data only. No quality claim. The quality
verdict comes from the Eval v2 screen, after the eval sets exist.

## Setup

- GPU: NVIDIA RTX 2000 Ada Generation, 16 GB, driver 596.71 (WSL2).
- Old build: `~/llama.cpp`, version 9022 (`d8794eecd`). The result files
  call it `b9016`; that label is wrong. The binary reports 9022.
- New build: `/mnt/e/build/llama.cpp-v1.2.0`, version 1.2.0-dev (build
  13368, `7b923e60a`), `CMAKE_CUDA_ARCHITECTURES="75;89"`.
- Harness: `scripts/benchmarks/bench_translate_t1_t4.py --config t3`
  through `start_server.sh` on port 8090, one server at a time.
  Tier A = 125 sermon segments; tier B = the 8-sentence canary.
- Raw files: `/mnt/e/data/bench_20261216/<arm>.json`,
  `<arm>_sermon.jsonl`, `<arm>.server.log`, and `pin_check.log`.
  Driver script: `/mnt/e/tmp/gpu_pin_check.sh`.

## Results

| Arm | Build | FA | VRAM peak (GB) | Tier A p50 (ms) | Tier A p95 (ms) | tok/s | Canary |
| --- | --- | --- | --- | --- | --- | --- | --- |
| E4B Q4_K_M | 9022 | off | 4.56 | 470.7 | 641.5 | 40.0 | 7/8 |
| E4B Q4_K_M | 1.2.0 | off | 4.12 | 407.7 | 566.0 | 46.4 | 7/8 |
| E4B Q4_K_M | 1.2.0 | on | 4.12 | 408.7 | 568.4 | 45.9 | 7/8 |
| E4B QAT Q4_0 | 1.2.0 | off | 3.95 | 391.4 | 530.4 | 49.7 | 6/8 |
| E2B Q4_K_M | 1.2.0 | off | 2.65 | 227.1 | 313.9 | 80.7 | 6/8 |
| E2B QAT Q4_0 | 1.2.0 | off | 2.57 | 203.9 | 284.0 | 88.6 | 6/8 |
| 12B QAT Q4_0 | 1.2.0 | off | 7.88 | 806.2 | 1137.6 | 23.8 | 6/8 |

QAT files are the official Google GGUFs (`google/gemma-4-*-it-qat-q4_0-gguf`),
not re-quantized.

## Output identity (tier A, `es_hyp`, exact string match)

- 1.2.0 against 9022, same E4B Q4_K_M file: 113/125 identical. The
  12 differences are word choices (for example "actos" → "hechos",
  "No sé" → "No sabemos"). The pin jump is **not** output-identical, so
  it must pass the Eval v2 screen, not a paired identity screen.
- 1.2.0 FA on against FA off: 125/125 identical, with no latency change.
  The Gemma 4 FA crash did not occur; FA gives no gain at this length.
- E4B QAT against E4B Q4_K_M: 41/125 identical. QAT is a different model
  for evaluation purposes.
- No arm gave empty content (`enable_thinking:false` works on 1.2.0).

## What this does and does not show

- The 1.2.0 build cuts E4B median latency by 13 % (470.7 → 407.7 ms) and
  peak VRAM by 0.44 GB on the same model file.
- The canary column is not evidence. One sentence moves it 12.5 points
  (see `docs/evaluation/eval_v2/DESIGN.md`).
- Next: run all seven arms through the Eval v2 screen (MetricX-24,
  XCOMET-XL, the term suite, hydrogen and neon pairwise) when the sets
  from lanes E2, E3 and E6 are merged.
